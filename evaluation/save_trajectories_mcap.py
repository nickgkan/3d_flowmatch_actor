# save_trajectories_mcap.py: Save predicted vs GT trajectories as MCAP with ROS2 messages.
# save_trajectories_mcap.py: Uses nav_msgs/Path + geometry_msgs/PoseStamped for Foxglove.

"""
Save inference results as MCAP with standard ROS2 message types.
Foxglove Studio renders nav_msgs/Path as 3D trajectory lines natively.

Topics:
    /gt/path          - nav_msgs/Path (GT trajectory, grows over time)
    /pred/path        - nav_msgs/Path (predicted trajectory, grows over time)
    /gt/pose          - geometry_msgs/PoseStamped (current GT pose)
    /pred/pose        - geometry_msgs/PoseStamped (current predicted pose)

Usage:
    python3 -m evaluation.save_trajectories_mcap \
        --config configs/training.yaml \
        --checkpoint train_logs/XArm/.../best.pth \
        --output evaluation/results/trajectories.mcap
"""

import argparse
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from rosbags.rosbag2 import Writer as Ros2Writer
from rosbags.serde import serialize_cdr
from rosbags.typesys import Stores, get_typestore

from datasets import fetch_dataset_class
from modeling.policy import fetch_model_class
from modeling.encoder.text import fetch_tokenizers
from utils.config import load_yaml_config, flatten_config
from utils.data_preprocessors import fetch_data_preprocessor
from utils.depth2cloud import fetch_depth2cloud


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--output', type=str, default='evaluation/results/trajectories')
    parser.add_argument('--hz', type=float, default=10.0)
    parser.add_argument('--split', type=str, default='val')
    return parser.parse_args()


def load_config_as_namespace(config_path):
    config = load_yaml_config(config_path)
    flat = flatten_config(config)
    for k, v in {'custom_img_size': None, 'base_log_dir': 'train_logs',
                  'interm_ckpt_freq': 1000000, 'lv2_batch_size': 1}.items():
        if k not in flat:
            flat[k] = v
    return argparse.Namespace(**flat)


def load_model(args, checkpoint_path, device):
    model_cls = fetch_model_class(args.model_type)
    model = model_cls(
        backbone=args.backbone, finetune_backbone=False, finetune_text_encoder=False,
        num_vis_instr_attn_layers=args.num_vis_instr_attn_layers,
        fps_subsampling_factor=args.fps_subsampling_factor,
        embedding_dim=args.embedding_dim, num_attn_heads=args.num_attn_heads,
        nhist=args.num_history, nhand=2 if args.bimanual else 1,
        num_shared_attn_layers=args.num_shared_attn_layers,
        relative=args.relative_action, rotation_format=args.rotation_format,
        denoise_timesteps=args.denoise_timesteps, denoise_model=args.denoise_model,
        lv2_batch_size=1,
    )
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    cleaned = {k.replace('module.', ''): v for k, v in ckpt['weight'].items()}
    model.load_state_dict(cleaned, strict=False)
    model = model.to(device)
    model.eval()
    return model


def collate_fn(batch):
    _dict = {}
    list_keys = ["task", "instr"]
    for key in list_keys:
        if key not in batch[0]:
            continue
        _dict[key] = []
        for item in batch:
            _dict[key].extend(item[key])
    _dict.update({
        k: (torch.cat([item[k] for item in batch])
            if batch[0][k] is not None else None)
        for k in batch[0] if k not in list_keys
    })
    return _dict


def run_inference(model, loader, preprocessor, tokenizer):
    all_preds, all_gts = [], []
    model.eval()
    for sample in tqdm(loader, desc="Inference"):
        sample["action"] = preprocessor.process_actions(sample["action"])
        proprio = preprocessor.process_proprio(sample["proprioception"])
        rgbs, pcds = preprocessor.process_obs(
            sample["rgb"], sample.get("rgb2d"),
            sample["depth"], sample["extrinsics"], sample["intrinsics"], augment=False
        )
        action_mask = torch.zeros(sample["action"].shape[:-1], dtype=bool, device='cuda')
        instr = tokenizer(sample["instr"]).cuda(non_blocking=True)
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            pred = model(None, action_mask, rgbs, None, pcds, instr, proprio,
                         run_inference=True)
        all_preds.append(pred.cpu())
        all_gts.append(sample["action"].cpu())
    return (torch.cat(all_preds).numpy()[:, 0, 0],
            torch.cat(all_gts).numpy()[:, 0, 0])


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train_args = load_config_as_namespace(args.config)
    model = load_model(train_args, args.checkpoint, device)

    dataset_cls = fetch_dataset_class(train_args.dataset)
    data_dir = train_args.eval_data_dir if args.split == 'val' else train_args.train_data_dir
    instr_path = train_args.val_instructions if args.split == 'val' else train_args.train_instructions
    dataset = dataset_cls(
        root=data_dir, instructions=instr_path, copies=1,
        relative_action=train_args.relative_action,
        mem_limit=0.1, chunk_size=train_args.chunk_size
    )
    loader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=4,
                        collate_fn=collate_fn, pin_memory=True)

    depth2cloud = fetch_depth2cloud(train_args.dataset)
    preprocessor_cls = fetch_data_preprocessor(train_args.dataset)
    preprocessor = preprocessor_cls(
        keypose_only=train_args.keypose_only, num_history=train_args.num_history,
        custom_imsize=train_args.custom_img_size, depth2cloud=depth2cloud
    )
    tokenizer = fetch_tokenizers(train_args.backbone)

    pred_all, gt_all = run_inference(model, loader, preprocessor, tokenizer)
    N = len(pred_all)
    dt = 1.0 / args.hz

    print(f"\nWriting {N} timesteps as ROS2 bag to {args.output}/")

    typestore = get_typestore(Stores.ROS2_HUMBLE)
    Header = typestore.types['std_msgs/msg/Header']
    Time = typestore.types['builtin_interfaces/msg/Time']
    Point = typestore.types['geometry_msgs/msg/Point']
    Quaternion = typestore.types['geometry_msgs/msg/Quaternion']
    Pose = typestore.types['geometry_msgs/msg/Pose']
    PoseStamped = typestore.types['geometry_msgs/msg/PoseStamped']
    Path = typestore.types['nav_msgs/msg/Path']

    # Clean output directory
    import shutil
    if os.path.exists(args.output):
        shutil.rmtree(args.output)

    with Ros2Writer(args.output) as writer:
        gt_pose_conn = writer.add_connection(
            '/gt/pose', 'geometry_msgs/msg/PoseStamped',
            typestore=typestore
        )
        pred_pose_conn = writer.add_connection(
            '/pred/pose', 'geometry_msgs/msg/PoseStamped',
            typestore=typestore
        )
        gt_path_conn = writer.add_connection(
            '/gt/path', 'nav_msgs/msg/Path',
            typestore=typestore
        )
        pred_path_conn = writer.add_connection(
            '/pred/path', 'nav_msgs/msg/Path',
            typestore=typestore
        )

        gt_path_poses = []
        pred_path_poses = []

        for i in tqdm(range(N), desc="Writing bag"):
            t = i * dt
            t_ns = int(t * 1e9)
            stamp = Time(sec=int(t), nanosec=int((t - int(t)) * 1e9))
            header = Header(stamp=stamp, frame_id='base_link')

            gt_pos = gt_all[i, :3]
            gt_quat = gt_all[i, 3:7]
            pred_pos = pred_all[i, :3]
            pred_quat = pred_all[i, 3:7]

            # Current poses
            gt_pose_msg = PoseStamped(
                header=header,
                pose=Pose(
                    position=Point(x=float(gt_pos[0]), y=float(gt_pos[1]), z=float(gt_pos[2])),
                    orientation=Quaternion(x=float(gt_quat[0]), y=float(gt_quat[1]),
                                           z=float(gt_quat[2]), w=float(gt_quat[3]))
                )
            )
            pred_pose_msg = PoseStamped(
                header=header,
                pose=Pose(
                    position=Point(x=float(pred_pos[0]), y=float(pred_pos[1]), z=float(pred_pos[2])),
                    orientation=Quaternion(x=float(pred_quat[0]), y=float(pred_quat[1]),
                                           z=float(pred_quat[2]), w=float(pred_quat[3]))
                )
            )

            writer.write(gt_pose_conn, t_ns, serialize_cdr(gt_pose_msg, gt_pose_msg.__msgtype__))
            writer.write(pred_pose_conn, t_ns, serialize_cdr(pred_pose_msg, pred_pose_msg.__msgtype__))

            # Accumulate path
            gt_path_poses.append(PoseStamped(
                header=Header(stamp=stamp, frame_id='base_link'),
                pose=gt_pose_msg.pose
            ))
            pred_path_poses.append(PoseStamped(
                header=Header(stamp=stamp, frame_id='base_link'),
                pose=pred_pose_msg.pose
            ))

            # Publish accumulated paths every 10 steps (avoid huge messages)
            if i % 10 == 0 or i == N - 1:
                gt_path_msg = Path(header=header, poses=gt_path_poses[:])
                pred_path_msg = Path(header=header, poses=pred_path_poses[:])
                writer.write(gt_path_conn, t_ns, serialize_cdr(gt_path_msg, gt_path_msg.__msgtype__))
                writer.write(pred_path_conn, t_ns, serialize_cdr(pred_path_msg, pred_path_msg.__msgtype__))

    print(f"\nSaved ROS2 bag to {args.output}/")
    print(f"Open in Foxglove Studio and add a 3D panel.")
    print(f"Topics: /gt/path (green), /pred/path (red), /gt/pose, /pred/pose")


if __name__ == '__main__':
    main()

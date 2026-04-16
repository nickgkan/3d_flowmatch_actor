# plot_trajectories.py: Plot predicted vs GT trajectories in 3D and 2D projections.
# plot_trajectories.py: Reconstructs per-episode trajectories from sequential val samples.

"""
Plot full predicted vs ground truth EEF trajectories in 3D.

Usage:
    python3 -m evaluation.plot_trajectories \
        --config configs/training.yaml \
        --checkpoint train_logs/XArm/.../best.pth \
        --output_dir evaluation/results
"""

import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.collections import LineCollection
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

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
    parser.add_argument('--output_dir', type=str, default='evaluation/results')
    parser.add_argument('--split', type=str, default='val', choices=['train', 'val'])
    parser.add_argument('--max_samples', type=int, default=None)
    return parser.parse_args()


def load_config_as_namespace(config_path):
    config = load_yaml_config(config_path)
    flat = flatten_config(config)
    defaults = {
        'custom_img_size': None,
        'base_log_dir': 'train_logs',
        'interm_ckpt_freq': 1000000,
        'lv2_batch_size': 1,
    }
    for k, v in defaults.items():
        if k not in flat:
            flat[k] = v
    return argparse.Namespace(**flat)


def load_model(args, checkpoint_path, device):
    model_cls = fetch_model_class(args.model_type)
    model = model_cls(
        backbone=args.backbone,
        finetune_backbone=False,
        finetune_text_encoder=False,
        num_vis_instr_attn_layers=args.num_vis_instr_attn_layers,
        fps_subsampling_factor=args.fps_subsampling_factor,
        embedding_dim=args.embedding_dim,
        num_attn_heads=args.num_attn_heads,
        nhist=args.num_history,
        nhand=2 if args.bimanual else 1,
        num_shared_attn_layers=args.num_shared_attn_layers,
        relative=args.relative_action,
        rotation_format=args.rotation_format,
        denoise_timesteps=args.denoise_timesteps,
        denoise_model=args.denoise_model,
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


def split_into_episodes(positions, threshold=0.05):
    """Split sequential positions into episodes based on position jumps."""
    if len(positions) == 0:
        return [positions]
    diffs = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    jumps = np.where(diffs > threshold)[0] + 1
    episodes = np.split(np.arange(len(positions)), jumps)
    return [idx for idx in episodes if len(idx) > 1]


def color_line_by_time(ax, points, cmap_name='viridis', linewidth=2.5,
                       alpha=0.9, label=None, is_3d=True):
    """Draw a line colored by time progression."""
    n = len(points)
    if n < 2:
        return
    colors = cm.get_cmap(cmap_name)(np.linspace(0, 1, n - 1))

    if is_3d:
        segments = [[points[i], points[i + 1]] for i in range(n - 1)]
        lc = Line3DCollection(segments, colors=colors, linewidths=linewidth, alpha=alpha)
        ax.add_collection3d(lc)
    else:
        segments = [np.column_stack([points[i:i+2, 0], points[i:i+2, 1]])
                    for i in range(n - 1)]
        lc = LineCollection(segments, colors=colors, linewidths=linewidth, alpha=alpha)
        ax.add_collection(lc)

    # Start and end markers
    ax.scatter(*points[0], color=colors[0], s=80, marker='o', zorder=5,
               edgecolors='black', linewidths=1)
    ax.scatter(*points[-1], color=colors[-1], s=80, marker='D', zorder=5,
               edgecolors='black', linewidths=1)


def plot_3d_trajectories(pred_pos, gt_pos, episode_indices, output_dir):
    """Plot predicted vs GT trajectories in 3D for each episode."""

    for ep_idx, indices in enumerate(episode_indices):
        gt_ep = gt_pos[indices]
        pred_ep = pred_pos[indices]

        fig = plt.figure(figsize=(14, 10))
        ax = fig.add_subplot(111, projection='3d')

        # GT trajectory — green colormap
        color_line_by_time(ax, gt_ep, cmap_name='Greens', linewidth=3,
                           alpha=0.9, label='Ground Truth', is_3d=True)

        # Predicted trajectory — red/orange colormap
        color_line_by_time(ax, pred_ep, cmap_name='Reds', linewidth=3,
                           alpha=0.9, label='Predicted', is_3d=True)

        # Error lines connecting corresponding points (every Nth)
        step = max(1, len(indices) // 20)
        for i in range(0, len(indices), step):
            ax.plot([gt_ep[i, 0], pred_ep[i, 0]],
                    [gt_ep[i, 1], pred_ep[i, 1]],
                    [gt_ep[i, 2], pred_ep[i, 2]],
                    ':', color='gray', alpha=0.4, linewidth=0.8)

        # Axis labels and formatting
        ax.set_xlabel('X (m)', fontsize=12, labelpad=10)
        ax.set_ylabel('Y (m)', fontsize=12, labelpad=10)
        ax.set_zlabel('Z (m)', fontsize=12, labelpad=10)

        # Compute per-episode error
        errors = np.linalg.norm(pred_ep - gt_ep, axis=1)
        mean_err = errors.mean() * 100
        max_err = errors.max() * 100

        ax.set_title(f'Episode {ep_idx} | Trajectory ({len(indices)} steps)\n'
                      f'Mean error: {mean_err:.1f}cm | Max error: {max_err:.1f}cm',
                      fontsize=14, fontweight='bold', pad=20)

        # Custom legend
        from matplotlib.lines import Line2D
        legend_elements = [
            Line2D([0], [0], color='#2ecc71', linewidth=3, label='Ground Truth'),
            Line2D([0], [0], color='#e74c3c', linewidth=3, label='Predicted'),
            Line2D([0], [0], marker='o', color='gray', label='Start',
                   markerfacecolor='gray', markersize=8, linestyle='None'),
            Line2D([0], [0], marker='D', color='gray', label='End',
                   markerfacecolor='gray', markersize=8, linestyle='None'),
        ]
        ax.legend(handles=legend_elements, fontsize=11, loc='upper left')

        ax.view_init(elev=25, azim=-60)
        plt.tight_layout()
        save_path = os.path.join(output_dir, f'trajectory_3d_ep{ep_idx}.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"  Saved {save_path}")


def plot_2d_projections(pred_pos, gt_pos, episode_indices, output_dir):
    """Plot XY, XZ, YZ projections of trajectories for each episode."""

    projections = [
        ('XY', 0, 1, 'X (m)', 'Y (m)'),
        ('XZ', 0, 2, 'X (m)', 'Z (m)'),
        ('YZ', 1, 2, 'Y (m)', 'Z (m)'),
    ]

    for ep_idx, indices in enumerate(episode_indices):
        gt_ep = gt_pos[indices]
        pred_ep = pred_pos[indices]

        fig, axes = plt.subplots(1, 3, figsize=(20, 6))

        for ax, (name, i, j, xlabel, ylabel) in zip(axes, projections):
            n = len(gt_ep)
            t = np.linspace(0, 1, n)

            # GT trajectory
            ax.scatter(gt_ep[:, i], gt_ep[:, j], c=t, cmap='Greens', s=12,
                       alpha=0.7, edgecolors='none', zorder=3)
            ax.plot(gt_ep[:, i], gt_ep[:, j], '-', color='#2ecc71',
                    alpha=0.5, linewidth=1.5, label='Ground Truth')

            # Predicted trajectory
            ax.scatter(pred_ep[:, i], pred_ep[:, j], c=t, cmap='Reds', s=12,
                       alpha=0.7, edgecolors='none', zorder=3)
            ax.plot(pred_ep[:, i], pred_ep[:, j], '-', color='#e74c3c',
                    alpha=0.5, linewidth=1.5, label='Predicted')

            # Start/end markers
            ax.plot(gt_ep[0, i], gt_ep[0, j], 'o', color='#2ecc71',
                    markersize=10, markeredgecolor='black', markeredgewidth=1.5, zorder=5)
            ax.plot(gt_ep[-1, i], gt_ep[-1, j], 'D', color='#2ecc71',
                    markersize=10, markeredgecolor='black', markeredgewidth=1.5, zorder=5)
            ax.plot(pred_ep[0, i], pred_ep[0, j], 'o', color='#e74c3c',
                    markersize=10, markeredgecolor='black', markeredgewidth=1.5, zorder=5)
            ax.plot(pred_ep[-1, i], pred_ep[-1, j], 'D', color='#e74c3c',
                    markersize=10, markeredgecolor='black', markeredgewidth=1.5, zorder=5)

            ax.set_xlabel(xlabel, fontsize=12)
            ax.set_ylabel(ylabel, fontsize=12)
            ax.set_title(f'{name} Projection', fontsize=13, fontweight='bold')
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3)
            ax.set_aspect('equal')

        errors = np.linalg.norm(pred_ep - gt_ep, axis=1)
        fig.suptitle(f'Episode {ep_idx} | 2D Projections | '
                     f'Mean error: {errors.mean()*100:.1f}cm',
                     fontsize=14, fontweight='bold')
        plt.tight_layout()
        save_path = os.path.join(output_dir, f'trajectory_2d_ep{ep_idx}.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"  Saved {save_path}")


def plot_error_over_time(pred_pos, gt_pos, episode_indices, output_dir):
    """Plot position error over time for each episode."""

    for ep_idx, indices in enumerate(episode_indices):
        gt_ep = gt_pos[indices]
        pred_ep = pred_pos[indices]

        errors = np.linalg.norm(pred_ep - gt_ep, axis=1) * 100  # cm
        errors_xyz = np.abs(pred_ep - gt_ep) * 100

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

        # Total error
        t = np.arange(len(errors))
        ax1.fill_between(t, 0, errors, alpha=0.3, color='#3498db')
        ax1.plot(t, errors, '-', color='#3498db', linewidth=2)
        ax1.axhline(y=errors.mean(), color='#e74c3c', linestyle='--',
                     linewidth=1.5, label=f'Mean: {errors.mean():.2f}cm')
        ax1.axhline(y=1.0, color='gray', linestyle=':', alpha=0.5,
                     label='1cm threshold')
        ax1.set_ylabel('Position Error (cm)', fontsize=12)
        ax1.set_title(f'Episode {ep_idx} | Error Over Time ({len(indices)} steps)',
                       fontsize=14, fontweight='bold')
        ax1.legend(fontsize=11)
        ax1.grid(True, alpha=0.3)

        # Per-axis error
        colors = ['#3498db', '#2ecc71', '#e67e22']
        labels = ['X', 'Y', 'Z']
        for i, (color, label) in enumerate(zip(colors, labels)):
            ax2.plot(t, errors_xyz[:, i], '-', color=color, linewidth=1.5,
                     alpha=0.8, label=f'{label}: mean {errors_xyz[:, i].mean():.2f}cm')
        ax2.set_xlabel('Timestep', fontsize=12)
        ax2.set_ylabel('Per-Axis Error (cm)', fontsize=12)
        ax2.legend(fontsize=11)
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        save_path = os.path.join(output_dir, f'trajectory_error_ep{ep_idx}.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"  Saved {save_path}")


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.output_dir, exist_ok=True)

    train_args = load_config_as_namespace(args.config)
    model = load_model(train_args, args.checkpoint, device)

    # Load dataset
    dataset_cls = fetch_dataset_class(train_args.dataset)
    data_dir = train_args.eval_data_dir if args.split == 'val' else train_args.train_data_dir
    instr_path = train_args.val_instructions if args.split == 'val' else train_args.train_instructions
    dataset = dataset_cls(
        root=data_dir, instructions=instr_path,
        copies=1, relative_action=train_args.relative_action,
        mem_limit=0.1, chunk_size=train_args.chunk_size
    )
    loader = DataLoader(
        dataset, batch_size=16, shuffle=False,
        num_workers=4, collate_fn=collate_fn, pin_memory=True
    )

    # Setup preprocessor
    depth2cloud = fetch_depth2cloud(train_args.dataset)
    preprocessor_cls = fetch_data_preprocessor(train_args.dataset)
    preprocessor = preprocessor_cls(
        keypose_only=train_args.keypose_only,
        num_history=train_args.num_history,
        custom_imsize=train_args.custom_img_size,
        depth2cloud=depth2cloud
    )
    tokenizer = fetch_tokenizers(train_args.backbone)

    # Run inference
    all_preds = []
    all_gts = []
    model.eval()

    for i, sample in tqdm(enumerate(loader), desc="Inference"):
        if args.max_samples and i * 16 >= args.max_samples:
            break

        sample["action"] = preprocessor.process_actions(sample["action"])
        proprio = preprocessor.process_proprio(sample["proprioception"])
        rgbs, pcds = preprocessor.process_obs(
            sample["rgb"], sample.get("rgb2d"),
            sample["depth"], sample["extrinsics"], sample["intrinsics"],
            augment=False
        )
        action_mask = torch.zeros(
            sample["action"].shape[:-1], dtype=bool, device='cuda'
        )
        instr = tokenizer(sample["instr"]).cuda(non_blocking=True)

        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            pred = model(None, action_mask, rgbs, None, pcds, instr, proprio,
                         run_inference=True)

        all_preds.append(pred.cpu())
        all_gts.append(sample["action"].cpu())

    pred_all = torch.cat(all_preds).numpy()  # (N, 1, 1, 8)
    gt_all = torch.cat(all_gts).numpy()

    pred_pos = pred_all[:, 0, 0, :3]  # (N, 3)
    gt_pos = gt_all[:, 0, 0, :3]

    # Split into episodes
    episode_indices = split_into_episodes(gt_pos, threshold=0.05)
    print(f"\nFound {len(episode_indices)} episodes, "
          f"sizes: {[len(e) for e in episode_indices]}")

    # Generate trajectory plots
    print("\nGenerating 3D trajectory plots...")
    plot_3d_trajectories(pred_pos, gt_pos, episode_indices, args.output_dir)

    print("\nGenerating 2D projection plots...")
    plot_2d_projections(pred_pos, gt_pos, episode_indices, args.output_dir)

    print("\nGenerating error-over-time plots...")
    plot_error_over_time(pred_pos, gt_pos, episode_indices, args.output_dir)

    print(f"\nAll trajectory plots saved to {args.output_dir}")


if __name__ == '__main__':
    main()

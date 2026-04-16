# evaluate_and_visualize.py: Run inference on val set, report metrics, generate visualizations.
# evaluate_and_visualize.py: 2D RGB overlays and 3D point cloud trajectory plots.

"""
Evaluate a trained 3DFA model on the validation set and generate visualizations.

Usage:
    python -m evaluation.evaluate_and_visualize \
        --config configs/training.yaml \
        --checkpoint train_logs/XArm/.../best.pth \
        --output_dir evaluation/results \
        --num_vis 8
"""

import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d import proj3d
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets import fetch_dataset_class
from modeling.policy import fetch_model_class
from modeling.encoder.text import fetch_tokenizers
from utils.common_utils import str2bool, str_none
from utils.config import load_yaml_config, flatten_config
from utils.data_preprocessors import fetch_data_preprocessor
from utils.depth2cloud import fetch_depth2cloud
from utils.trainers.utils import compute_metrics


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='evaluation/results')
    parser.add_argument('--num_vis', type=int, default=8,
                        help='Number of samples to visualize')
    parser.add_argument('--batch_size', type=int, default=16)
    return parser.parse_args()


def load_config_as_namespace(config_path):
    """Load YAML config into a namespace with all training args."""
    config = load_yaml_config(config_path)
    flat = flatten_config(config)
    # Add defaults for missing keys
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
    """Load trained model from checkpoint."""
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
    weights = ckpt['weight']
    # Handle DDP module. prefix
    cleaned = {k.replace('module.', ''): v for k, v in weights.items()}
    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    if missing:
        print(f"Missing keys: {len(missing)}")
    if unexpected:
        print(f"Unexpected keys: {len(unexpected)}")

    model = model.to(device)
    model.eval()
    print(f"Model loaded from {checkpoint_path} (step {ckpt.get('iter', '?')})")
    return model


def collate_fn(batch):
    """Same collation as training."""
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


class Evaluator:
    """Runs inference and collects predictions + ground truth."""

    def __init__(self, model, args, device):
        self.model = model
        self.args = args
        self.device = device

        # Setup preprocessor and depth2cloud (same as training)
        depth2cloud = fetch_depth2cloud(args.dataset)
        preprocessor_cls = fetch_data_preprocessor(args.dataset)
        self.preprocessor = preprocessor_cls(
            keypose_only=args.keypose_only,
            num_history=args.num_history,
            custom_imsize=args.custom_img_size,
            depth2cloud=depth2cloud
        )
        self.tokenizer = fetch_tokenizers(args.backbone)

    def prepare_batch(self, sample):
        """Same as RLBenchTrainTester.prepare_batch but no augmentation."""
        sample["action"] = self.preprocessor.process_actions(sample["action"])
        proprio = self.preprocessor.process_proprio(sample["proprioception"])
        rgbs, pcds = self.preprocessor.process_obs(
            sample["rgb"], sample.get("rgb2d"),
            sample["depth"], sample["extrinsics"], sample["intrinsics"],
            augment=False
        )
        return (
            sample["action"],
            torch.zeros(sample["action"].shape[:-1], dtype=bool, device='cuda'),
            rgbs, None, pcds, sample["instr"], proprio
        )

    @torch.inference_mode()
    def run_inference(self, dataloader, max_batches=None):
        """Run inference on all batches, return predictions and ground truth."""
        all_preds = []
        all_gts = []
        all_rgb = []
        all_depth = []
        all_pcd = []
        all_tasks = []
        all_instrs = []

        self.model.eval()
        for i, sample in tqdm(enumerate(dataloader), desc="Inference"):
            if max_batches and i >= max_batches:
                break

            action, action_mask, rgbs, rgb2d, pcds, instr, prop = self.prepare_batch(sample)
            tokenized = self.tokenizer(instr).cuda(non_blocking=True)

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                pred = self.model(
                    None, action_mask, rgbs, rgb2d, pcds, tokenized, prop,
                    run_inference=True
                )

            all_preds.append(pred.cpu())
            all_gts.append(action.cpu())
            # Store first camera RGB for visualization (denormalized)
            all_rgb.append((rgbs[:, 0].cpu().float() * 255).clamp(0, 255).byte())
            all_depth.append(sample["depth"][:, 0].cpu().float())
            all_pcd.append(pcds[:, 0].cpu().float())
            all_tasks.extend(sample["task"])
            all_instrs.extend(sample["instr"])

        return {
            'pred': torch.cat(all_preds),
            'gt': torch.cat(all_gts),
            'rgb': torch.cat(all_rgb),
            'depth': torch.cat(all_depth),
            'pcd': torch.cat(all_pcd),
            'tasks': all_tasks,
            'instrs': all_instrs,
        }


def compute_full_metrics(results):
    """Compute and print comprehensive metrics."""
    pred = results['pred']
    gt = results['gt']

    metrics, metrics_B = compute_metrics(pred, gt)

    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"  Samples evaluated: {len(pred)}")
    print(f"  Position L2 (m):       {metrics['traj_pos_l2']:.4f}")
    print(f"  Position Acc <1cm:     {metrics['traj_pos_acc_001']:.1%}")
    print(f"  Rotation L1 (quat):    {metrics['traj_rot_l1']:.4f}")
    print(f"  Rotation Acc <0.025:   {metrics['traj_rot_acc_0025']:.1%}")
    print(f"  Gripper Accuracy:      {metrics['traj_gripper']:.1%}")
    print("=" * 60)

    # Per-component position error
    pos_err = (pred[..., :3] - gt[..., :3]).abs()
    print(f"\n  Position error breakdown (m):")
    print(f"    X: {pos_err[..., 0].mean():.4f} +/- {pos_err[..., 0].std():.4f}")
    print(f"    Y: {pos_err[..., 1].mean():.4f} +/- {pos_err[..., 1].std():.4f}")
    print(f"    Z: {pos_err[..., 2].mean():.4f} +/- {pos_err[..., 2].std():.4f}")

    return {k: v.item() for k, v in metrics.items()}


def plot_2d_overlay(rgb, pred_pos, gt_pos, intrinsics, extrinsics,
                    title="", save_path=None):
    """
    Overlay predicted and GT EEF positions on the RGB image.
    Projects 3D positions to 2D using camera parameters.
    """
    H, W = rgb.shape[1], rgb.shape[2]

    def project_3d_to_2d(pos_3d, K, E):
        """Project world 3D point to 2D pixel coords."""
        # World to camera: p_cam = E_inv @ p_world
        E_inv = np.linalg.inv(E)
        p_world = np.append(pos_3d, 1.0)
        p_cam = E_inv @ p_world
        # Camera to pixel
        p_px = K @ p_cam[:3]
        if abs(p_px[2]) < 1e-6:
            return None
        u, v = p_px[0] / p_px[2], p_px[1] / p_px[2]
        return u, v

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # Show on both front and wrist if available
    rgb_np = rgb.permute(1, 2, 0).numpy()

    for ax_idx, ax in enumerate(axes):
        ax.imshow(rgb_np)
        ax.set_title(f"Camera {ax_idx}" if ax_idx == 0 else "Overlay", fontsize=12)

        if ax_idx == 1:
            # Project GT and predicted positions
            K = intrinsics.numpy()
            E = extrinsics.numpy()

            gt_2d = project_3d_to_2d(gt_pos[:3], K, E)
            pred_2d = project_3d_to_2d(pred_pos[:3], K, E)

            if gt_2d and 0 <= gt_2d[0] < W and 0 <= gt_2d[1] < H:
                ax.plot(gt_2d[0], gt_2d[1], 'o', color='#2ecc71', markersize=14,
                        markeredgecolor='white', markeredgewidth=2, label='Ground Truth')
            if pred_2d and 0 <= pred_2d[0] < W and 0 <= pred_2d[1] < H:
                ax.plot(pred_2d[0], pred_2d[1], 's', color='#e74c3c', markersize=14,
                        markeredgecolor='white', markeredgewidth=2, label='Predicted')
            ax.legend(fontsize=11, loc='upper right',
                      framealpha=0.8, edgecolor='gray')

        ax.axis('off')

    fig.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()


def plot_3d_trajectory(pcd, pred_pos, gt_pos, title="", save_path=None):
    """
    3D scatter of point cloud with predicted vs GT EEF pose.
    """
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')

    # Subsample point cloud for visualization
    pcd_np = pcd.permute(1, 2, 0).reshape(-1, 3).numpy()
    # Filter out zero/invalid points
    valid = np.linalg.norm(pcd_np, axis=1) > 0.01
    pcd_np = pcd_np[valid]
    if len(pcd_np) > 5000:
        idx = np.random.choice(len(pcd_np), 5000, replace=False)
        pcd_np = pcd_np[idx]

    # Color by height (Z)
    z_vals = pcd_np[:, 2]
    z_norm = (z_vals - z_vals.min()) / (z_vals.max() - z_vals.min() + 1e-8)

    ax.scatter(pcd_np[:, 0], pcd_np[:, 1], pcd_np[:, 2],
               c=z_norm, cmap='viridis', s=1, alpha=0.3)

    # GT pose
    ax.scatter(*gt_pos[:3], color='#2ecc71', s=200, marker='o',
               edgecolors='black', linewidths=1.5, label='Ground Truth', zorder=5)

    # Predicted pose
    ax.scatter(*pred_pos[:3], color='#e74c3c', s=200, marker='s',
               edgecolors='black', linewidths=1.5, label='Predicted', zorder=5)

    # Line connecting pred to GT
    ax.plot([gt_pos[0], pred_pos[0]],
            [gt_pos[1], pred_pos[1]],
            [gt_pos[2], pred_pos[2]],
            '--', color='#e67e22', linewidth=2, alpha=0.8)

    # Error annotation
    err = np.linalg.norm(pred_pos[:3] - gt_pos[:3])
    mid = (pred_pos[:3] + gt_pos[:3]) / 2
    ax.text(mid[0], mid[1], mid[2] + 0.02,
            f'{err*100:.1f}cm', fontsize=10, color='#e67e22',
            fontweight='bold', ha='center')

    ax.set_xlabel('X (m)', fontsize=11)
    ax.set_ylabel('Y (m)', fontsize=11)
    ax.set_zlabel('Z (m)', fontsize=11)
    ax.legend(fontsize=12, loc='upper left')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)

    # Better viewing angle
    ax.view_init(elev=25, azim=-60)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()


def plot_error_distribution(results, save_path=None):
    """Plot distribution of position and rotation errors."""
    pred = results['pred']
    gt = results['gt']

    pos_err = ((pred[..., :3] - gt[..., :3]) ** 2).sum(-1).sqrt().flatten().numpy()
    # Symmetric quat distance
    quat_l1 = (pred[..., 3:-1] - gt[..., 3:-1]).abs().sum(-1)
    quat_l1_ = (pred[..., 3:-1] + gt[..., 3:-1]).abs().sum(-1)
    rot_err = torch.min(quat_l1, quat_l1_).flatten().numpy()

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Position error histogram
    ax = axes[0]
    ax.hist(pos_err * 100, bins=50, color='#3498db', alpha=0.8, edgecolor='white')
    ax.axvline(np.median(pos_err) * 100, color='#e74c3c', linestyle='--',
               linewidth=2, label=f'Median: {np.median(pos_err)*100:.1f}cm')
    ax.set_xlabel('Position Error (cm)', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title('Position Error Distribution', fontsize=13, fontweight='bold')
    ax.legend(fontsize=11)

    # Rotation error histogram
    ax = axes[1]
    ax.hist(rot_err, bins=50, color='#9b59b6', alpha=0.8, edgecolor='white')
    ax.axvline(np.median(rot_err), color='#e74c3c', linestyle='--',
               linewidth=2, label=f'Median: {np.median(rot_err):.3f}')
    ax.set_xlabel('Rotation Error (quat L1)', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title('Rotation Error Distribution', fontsize=13, fontweight='bold')
    ax.legend(fontsize=11)

    # XYZ error breakdown boxplot
    ax = axes[2]
    xyz_err = (pred[..., :3] - gt[..., :3]).abs().reshape(-1, 3).numpy() * 100
    bp = ax.boxplot([xyz_err[:, 0], xyz_err[:, 1], xyz_err[:, 2]],
                    labels=['X', 'Y', 'Z'], patch_artist=True,
                    boxprops=dict(facecolor='#ecf0f1'),
                    medianprops=dict(color='#e74c3c', linewidth=2))
    colors = ['#3498db', '#2ecc71', '#e67e22']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax.set_ylabel('Error (cm)', fontsize=12)
    ax.set_title('Per-Axis Position Error', fontsize=13, fontweight='bold')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()


def plot_prediction_scatter(results, save_path=None):
    """Scatter plot of predicted vs GT positions for each axis."""
    pred = results['pred'][..., :3].reshape(-1, 3).numpy()
    gt = results['gt'][..., :3].reshape(-1, 3).numpy()

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    labels = ['X (m)', 'Y (m)', 'Z (m)']
    colors = ['#3498db', '#2ecc71', '#e67e22']

    for i, (ax, label, color) in enumerate(zip(axes, labels, colors)):
        ax.scatter(gt[:, i], pred[:, i], alpha=0.4, s=15, color=color, edgecolors='none')
        lims = [min(gt[:, i].min(), pred[:, i].min()) - 0.01,
                max(gt[:, i].max(), pred[:, i].max()) + 0.01]
        ax.plot(lims, lims, '--', color='gray', linewidth=1.5, label='Perfect')
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_xlabel(f'GT {label}', fontsize=12)
        ax.set_ylabel(f'Predicted {label}', fontsize=12)
        ax.set_title(f'{label} Prediction vs GT', fontsize=13, fontweight='bold')
        ax.legend(fontsize=11)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.output_dir, exist_ok=True)

    # Load config
    train_args = load_config_as_namespace(args.config)

    # Load model
    model = load_model(train_args, args.checkpoint, device)

    # Load val dataset
    dataset_cls = fetch_dataset_class(train_args.dataset)
    val_dataset = dataset_cls(
        root=train_args.eval_data_dir,
        instructions=train_args.val_instructions,
        copies=1,
        relative_action=train_args.relative_action,
        mem_limit=0.1,
        chunk_size=train_args.chunk_size
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=False
    )

    # Run inference
    evaluator = Evaluator(model, train_args, device)
    results = evaluator.run_inference(val_loader)

    # Compute and print metrics
    metrics = compute_full_metrics(results)

    # Save metrics to JSON
    metrics_path = os.path.join(args.output_dir, 'metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"\nMetrics saved to {metrics_path}")

    # Generate visualizations
    print("\nGenerating visualizations...")

    # 1. Error distribution plots
    plot_error_distribution(results,
                           os.path.join(args.output_dir, 'error_distribution.png'))
    print("  Saved error_distribution.png")

    # 2. Prediction scatter plots
    plot_prediction_scatter(results,
                            os.path.join(args.output_dir, 'prediction_scatter.png'))
    print("  Saved prediction_scatter.png")

    # 3. Per-sample 2D and 3D visualizations
    num_vis = min(args.num_vis, len(results['pred']))
    vis_indices = np.linspace(0, len(results['pred']) - 1, num_vis, dtype=int)

    for idx in vis_indices:
        pred_np = results['pred'][idx, 0, 0].numpy()  # (8,)
        gt_np = results['gt'][idx, 0, 0].numpy()      # (8,)
        rgb = results['rgb'][idx]                       # (3, H, W)
        pcd = results['pcd'][idx]                       # (3, H, W)
        task = results['tasks'][idx]
        err_cm = np.linalg.norm(pred_np[:3] - gt_np[:3]) * 100

        title = f"{task} | Error: {err_cm:.1f}cm"

        # 2D overlay
        plot_2d_overlay(
            rgb, pred_np, gt_np,
            intrinsics=torch.eye(3),  # simplified — just show side by side
            extrinsics=torch.eye(4),
            title=title,
            save_path=os.path.join(args.output_dir, f'vis2d_{idx:04d}.png')
        )

        # 3D trajectory
        plot_3d_trajectory(
            pcd, pred_np, gt_np,
            title=title,
            save_path=os.path.join(args.output_dir, f'vis3d_{idx:04d}.png')
        )

    print(f"  Saved {num_vis} 2D/3D visualization pairs")
    print(f"\nAll results in: {args.output_dir}")


if __name__ == '__main__':
    main()

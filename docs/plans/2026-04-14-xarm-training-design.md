# 3DFA Training for xArm 7DOF — Design Document

## Scope

Train a 3D FlowMatch Actor VLA policy for 5 real-world tasks on a UFactory xArm 7DOF with front (Azure Kinect) + wrist (RealSense D435i) cameras. All tooling YAML-configured.

## Tasks

- `place_object_in_toolbox`
- `pull_open_toolbox`
- `drop_object_in_bag`
- `insert_into_cable`
- `press_buttons`

## Hardware

- **Robot:** xArm 7DOF, single arm (`bimanual=false`), via `xarm_ros2`
- **Front camera:** Azure Kinect (RGB-D, ToF depth)
- **Wrist camera:** RealSense D435i (RGB-D, stereo depth)
- **Training GPU:** Single RTX 5090

## Data Pipeline

```
Record (ROS2 bag) → Snippet (manual) → Extract (bag_to_episodes) → Zarr → Train → Inference
```

### Step 1: Record

Record full ROS2 bags during demonstration sessions using kinesthetic teaching or teleoperation.

### Step 2: Snippet

Manually trim/select relevant segments from recorded bags.

### Step 3: Extract — `data_generation/bag_to_episodes.py` (new)

- Input: snippeted ROS2 bags (.mcap/.db3)
- Output: episode directories matching `real_arm_to_zarr.py` expected structure
- YAML config for: camera topics (per-camera, mixed Kinect + D435i), EEF topic, gripper topic, TF frames, target Hz, image size
- Temporal sync across topics via `message_filters` or nearest-timestamp

### Step 4: Zarr — `data_processing/real_arm_to_zarr.py` (modify from commit d8a1039)

- Already functional, add YAML config wrapper
- Keyframe detection from gripper changes + velocity threshold
- Produces `train.zarr/` + `val.zarr/`

### Step 5: Train — `main.py` (modify)

- YAML config loader feeding into existing argparse
- Config: `denoise3d`, `rectified_flow`, `batch_size=16`, `100k iters`, `keypose_only=true`, `num_history=3`
- CLIP backbone frozen, `lr=1e-4`, `backbone_lr=1e-6`

### Step 6: Inference ROS2 node (new)

- Subscribes to both cameras + EEF state
- Runs model forward pass, publishes target EEF pose
- YAML config for checkpoint path, camera topics, workspace bounds

## Data Format

### Episode directory structure

```
demos/
├── <task_name>/
│   ├── episode_N/
│   │   ├── rgb/
│   │   │   ├── front_0000.png          # 256x256 uint8
│   │   │   ├── wrist_0000.png
│   │   │   └── ...
│   │   ├── depth/
│   │   │   ├── front_0000.png          # 16-bit PNG, millimeters
│   │   │   ├── wrist_0000.png
│   │   │   └── ...
│   │   ├── eef_states.npy              # (T, 8) float32 [x,y,z, qx,qy,qz,qw, gripper_open]
│   │   ├── camera_extrinsics.npy       # (2, 4, 4) float32 cam-to-world
│   │   └── camera_intrinsics.npy       # (2, 3, 3) float32
│   └── instructions.json               # {"0": ["place the object in the toolbox"]}
```

### Zarr schema

```
train.zarr/
├── rgb              # (N, 2, 3, 256, 256) uint8
├── depth            # (N, 2, 256, 256) float16
├── proprioception   # (N, 3, 1, 8) float32
├── action           # (N, 1, 1, 8) float32
├── extrinsics       # (N, 2, 4, 4) float16
├── intrinsics       # (N, 2, 3, 3) float16
├── task_id          # (N,) uint8
└── variation        # (N,) uint8
```

### Model I/O

**Input:**
- RGB: `(B, 2, 3, 256, 256)` normalized [0, 1]
- Point clouds: `(B, 2, 3, 256, 256)` world coordinates (from depth + intrinsics + extrinsics)
- Instruction: tokenized text string
- Proprioception: `(B, 3, 1, 8)` — 3 history steps of EEF state

**Output:**
- `(B, 1, 1, 8)` — next EEF keypose `[x, y, z, qx, qy, qz, qw, gripper_open]`

## YAML Config Structure

All scripts load from `configs/` directory:

- `configs/recording.yaml` — ROS2 topics, camera names, frames
- `configs/extraction.yaml` — bag processing params, target Hz, sync settings
- `configs/zarr.yaml` — zarr conversion params, keyframe detection, val split
- `configs/training.yaml` — model, optimizer, data, logging config
- `configs/inference.yaml` — checkpoint, camera topics, workspace bounds

## Training Config

```yaml
dataset:
  name: RealArm
  train_data_dir: /data/zarr/train.zarr
  eval_data_dir: /data/zarr/val.zarr
  instructions: instructions/real_arm/instructions.json
  cameras: [front, wrist]
  num_workers: 4
  batch_size: 16
  chunk_size: 1
  memory_limit: 8

model:
  type: denoise3d
  backbone: clip
  embedding_dim: 120
  num_attn_heads: 8
  num_vis_instr_attn_layers: 2
  num_history: 3
  num_shared_attn_layers: 4
  denoise_timesteps: 5
  denoise_model: rectified_flow
  bimanual: false
  keypose_only: true
  rotation_format: quat_xyzw
  fps_subsampling_factor: 4

training:
  lr: 1.0e-4
  backbone_lr: 1.0e-6
  lr_scheduler: constant
  weight_decay: 1.0e-10
  train_iters: 100000
  val_freq: 2000
  use_ema: false
  use_compile: false
  finetune_backbone: false
  finetune_text_encoder: false
```

## Target Demo Count

~50-100 demonstrations per task (250-500 total across 5 tasks).

## Components to Build

| # | Component | Location | Status |
|---|-----------|----------|--------|
| 1 | YAML config loader | `utils/config.py` | New |
| 2 | Bag-to-episodes extractor | `data_generation/bag_to_episodes.py` | New |
| 3 | Zarr converter YAML wrapper | `data_processing/real_arm_to_zarr.py` | Modify (from d8a1039) |
| 4 | Training YAML integration | `main.py` | Modify |
| 5 | RealArm dataset class | `datasets/real_arm.py` | Exists (from d8a1039) |
| 6 | Inference ROS2 node | `inference/inference_node.py` | New |
| 7 | Training script | `scripts/real_arm/train_real_arm.sh` | Modify (from d8a1039) |

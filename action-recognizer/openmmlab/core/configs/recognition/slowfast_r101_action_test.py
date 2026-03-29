# slowfast_r101_action_test.py — Smoke-test config for action_test dummy dataset
#
# Backbone: SlowFast R101 (slow+fast pathways, depth=101)
#           resample_rate=4, speed_ratio=4, channel_ratio=8
# Dataset:  action_test — 3 dummy videos, 3 classes
# Schedule: 1 epoch (smoke test only)
#
# Pretrained checkpoint (Kinetics400, 400 classes):
#   checkpoints/slowfast_r101_8xb8-8x8x1-256e_kinetics400-rgb_20220818-9c0e09bd.pth
#
# The backbone weights load from the checkpoint.
# The cls_head is re-initialised (400→3 class mismatch triggers a shape warning,
# not an error — mmengine uses strict=False for load_from).
#
# Usage (inside container):
#   python /workspace/core/mmaction2/tools/train.py \
#       /workspace/core/mmaction2/configs/recognition/slowfast_r101_action_test.py \
#       --cfg-options load_from="/workspace/checkpoints/slowfast_r101_8xb8-8x8x1-256e_kinetics400-rgb_20220818-9c0e09bd.pth"
#
# Usage (local, with mmaction2 installed):
#   python core/tools/train.py \
#       core/configs/recognition/slowfast_r101_action_test.py \
#       --cfg-options load_from="checkpoints/slowfast_r101_8xb8-8x8x1-256e_kinetics400-rgb_20220818-9c0e09bd.pth"

_base_ = ['slowfast/slowfast_r101_8xb8-8x8x1-256e_kinetics400-rgb.py']

# --- Override cls_head: 400 classes (Kinetics400) → 3 classes (action_test) ---
model = dict(
    cls_head=dict(num_classes=3)
)

# --- Data paths (container paths; adjust for local runs) ---
_data_root = '/workspace/data/training/action_test/videos'
_ann_train  = '/workspace/data/training/action_test/annotations/train.txt'
_ann_val    = '/workspace/data/training/action_test/annotations/val.txt'

# Note on frame requirements:
#   SampleFrames(clip_len=32, frame_interval=2) needs (32-1)*2+1 = 63 frames minimum.
#   Our dummy videos have 64 frames — just enough.

# --- Override dataloaders: minimal for smoke test ---
train_dataloader = dict(
    batch_size=1,
    num_workers=0,
    persistent_workers=False,
    dataset=dict(
        ann_file=_ann_train,
        data_prefix=dict(video=_data_root),
    ),
)
val_dataloader = dict(
    batch_size=1,
    num_workers=0,
    persistent_workers=False,
    dataset=dict(
        ann_file=_ann_val,
        data_prefix=dict(video=_data_root),
    ),
)
test_dataloader = dict(
    batch_size=1,
    num_workers=0,
    persistent_workers=False,
    dataset=dict(
        ann_file=_ann_val,
        data_prefix=dict(video=_data_root),
    ),
)

# --- 1 epoch, validate after every epoch, log every step ---
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=1, val_begin=1, val_interval=1)
default_hooks = dict(
    checkpoint=dict(interval=1, max_keep_ckpts=1),
    logger=dict(interval=1),
)

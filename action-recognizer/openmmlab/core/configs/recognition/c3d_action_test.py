# c3d_action_test.py — Smoke-test config using action_test dummy data
#
# Inherits C3D (Sports1M pretrained → UCF101 fine-tuned, 101 classes).
# Overrides data paths and schedule to run 1 epoch on 3 dummy videos.
#
# Usage (inside container):
#   python /workspace/core/mmaction2/tools/train.py \
#       /workspace/core/mmaction2/configs/recognition/c3d_action_test.py \
#       --cfg-options load_from="/workspace/checkpoints/c3d_sports1m-pretrained_8xb30-16x1x1-45e_ucf101-rgb_20220811-31723200.pth"
#
# Usage (local):
#   python core/tools/train.py \
#       core/configs/recognition/c3d_action_test.py \
#       --cfg-options load_from="checkpoints/c3d_sports1m-pretrained_8xb30-16x1x1-45e_ucf101-rgb_20220811-31723200.pth"

_base_ = ['c3d/c3d_sports1m-pretrained_8xb30-16x1x1-45e_ucf101-rgb.py']

# --- Data paths (container paths; adjust for local runs) ---
_data_root      = '/workspace/data/training/action_test/videos'
_ann_train      = '/workspace/data/training/action_test/annotations/train.txt'
_ann_val        = '/workspace/data/training/action_test/annotations/val.txt'

# --- Override dataloaders ---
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

# --- 1 epoch only (smoke test) ---
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=1, val_begin=1, val_interval=1)

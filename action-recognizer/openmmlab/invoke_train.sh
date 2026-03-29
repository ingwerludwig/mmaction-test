#!/bin/bash
# invoke_train.sh — Run MMAction2 action recognizer training with positional dataset argument (pos1–pos5)

set -euo pipefail

# --- Constants ---
CONFIG_DIR="/workspace/core/mmaction2/configs/recognition"
CHECKPOINT_PATH="/workspace/checkpoints/mmaction_recognizer_pretrained.pth"

# --- Parse Argument ---
if [ $# -ne 1 ]; then
    echo "Usage: $0 --pos[1-5]"
    exit 1
fi

# Extract numeric part (1–5)
POS_NUM=$(echo "$1" | sed -E 's/^--pos([1-5])$/\1/')

# Validate
if [[ ! "$POS_NUM" =~ ^[1-5]$ ]]; then
    echo "Not a valid pos argument."
    echo "Please use one of: --pos1, --pos2, --pos3, --pos4, or --pos5"
    exit 1
fi

# --- Build Config Path ---
CONFIG_FILE="${CONFIG_DIR}/mmaction_recognizer_pos${POS_NUM}.py"

if [ ! -f "$CONFIG_FILE" ]; then
    echo "Config file not found: $CONFIG_FILE"
    exit 1
fi

# --- Run Training ---
echo "Starting MMAction2 training for POS${POS_NUM}..."
echo "Config: $CONFIG_FILE"
echo "Checkpoint: $CHECKPOINT_PATH"

python /workspace/core/mmaction2/tools/train.py \
    "$CONFIG_FILE" \
    --cfg-options load_from="$CHECKPOINT_PATH"

echo "Training completed for POS${POS_NUM}"

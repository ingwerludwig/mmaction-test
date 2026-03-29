#!/bin/bash
# test_recognize.sh — Smoke-test recognize.py with action_test dummy data
#
# Runs recognize.py on one of the 3 dummy videos using the C3D pretrained
# checkpoint. Verifies the full inference pipeline end-to-end.
#
# Usage (inside container):
#   bash /workspace/test_recognize.sh
#
# Usage (local, with mmaction2 installed):
#   bash test_recognize.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"

CONFIG="${CONFIG:-/workspace/core/mmaction2/configs/recognition/slowfast/slowfast_r101_8xb8-8x8x1-256e_kinetics400-rgb.py}"
CHECKPOINT="${CHECKPOINT:-/workspace/checkpoints/slowfast_r101_8xb8-8x8x1-256e_kinetics400-rgb_20220818-9c0e09bd.pth}"
VIDEO="${VIDEO:-/workspace/data/training/action_test/videos/action_a_001.mp4}"
OUTPUT="${OUTPUT:-/tmp/action_test_output/recognitions.jsonl}"
SCRIPT="${SCRIPT:-/workspace/recognize.py}"

# Local fallback paths (when running outside the container)
if [ ! -f "$CONFIG" ]; then
    CONFIG="${REPO_ROOT}/action-recognizer/openmmlab/core/configs/recognition/slowfast/slowfast_r101_8xb8-8x8x1-256e_kinetics400-rgb.py"
fi
if [ ! -f "$CHECKPOINT" ]; then
    CHECKPOINT="${REPO_ROOT}/action-recognizer/openmmlab/checkpoints/slowfast_r101_8xb8-8x8x1-256e_kinetics400-rgb_20220818-9c0e09bd.pth"
fi
if [ ! -f "$VIDEO" ]; then
    VIDEO="${REPO_ROOT}/data/training/action_test/videos/action_a_001.mp4"
fi
if [ ! -f "$SCRIPT" ]; then
    SCRIPT="${REPO_ROOT}/action-recognizer/openmmlab/recognize.py"
fi

echo "========================================"
echo "recognize.py smoke test"
echo "========================================"
echo "config:     $CONFIG"
echo "checkpoint: $CHECKPOINT"
echo "video:      $VIDEO"
echo "output:     $OUTPUT"
echo "========================================"

mkdir -p "$(dirname "$OUTPUT")"

python "$SCRIPT" \
    --config      "$CONFIG" \
    --checkpoint  "$CHECKPOINT" \
    --video       "$VIDEO" \
    --output      "$OUTPUT" \
    --score-thr   0.0 \
    --window-size 16 \
    --stride      16

echo ""
echo "--- Output (first 5 records) ---"
head -n 5 "$OUTPUT"
echo ""
echo "--- Total clips written ---"
wc -l < "$OUTPUT"
echo "========================================"
echo "✓ recognize.py smoke test PASSED"
echo "========================================"

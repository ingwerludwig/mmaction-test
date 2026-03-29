#!/bin/bash
# train_with_mlflow.sh — Entry point for MMAction2 training with MLflow integration
#
# This script:
# 1. Runs MMAction2 training (using existing invoke_train.sh)
# 2. Runs post-training processing (registers model to MLflow, uploads to MinIO)
# 3. Handles errors and writes _FAILED marker if needed
#
# Environment Variables:
#   RUN_ID              - Run identifier from Airflow (timestamp, e.g., "20260216_143022")
#   MLFLOW_TRACKING_URI - MLflow server URL (e.g., "http://mlflow-server:5000")
#   MINIO_ENDPOINT      - MinIO endpoint (e.g., "http://minio:9000")
#   MINIO_ACCESS_KEY    - MinIO access key
#   MINIO_SECRET_KEY    - MinIO secret key
#   EXPERIMENT_BUCKET   - MinIO bucket for experiments (default: "experiment-runs")

set -e  # Exit on error

# --- Parse Arguments ---
if [ $# -ne 1 ]; then
    echo "Usage: $0 --pos[1-5]"
    exit 1
fi

POSITION_ARG=$1        # e.g., --pos1
POSITION=${POSITION_ARG#--}  # e.g., pos1

# --- Environment Variables ---
RUN_ID=${RUN_ID:-$(date +%Y%m%d_%H%M%S)}
EXPERIMENT_NAME="mmaction-${POSITION}"           # e.g., mmaction-pos1
MODEL_NAME="mmaction-recognizer-${POSITION}"     # e.g., mmaction-recognizer-pos1
# MMAction2 saves checkpoints to work_dirs/{config_name}/
CONFIG_NAME="mmaction_recognizer_${POSITION}"
RESULTS_DIR="/workspace/work_dirs/${CONFIG_NAME}"  # e.g., /workspace/work_dirs/mmaction_recognizer_pos1

export POSITION=${POSITION}

echo "========================================="
echo "Starting MMAction2 Training with MLflow"
echo "========================================="
echo "Position:    $POSITION"
echo "Run ID:      $RUN_ID"
echo "Experiment:  $EXPERIMENT_NAME"
echo "Model:       $MODEL_NAME"
echo "Results Dir: $RESULTS_DIR"
echo "MLflow URI:  ${MLFLOW_TRACKING_URI:-http://mlflow-server:5000}"
echo "========================================="

# --- Step 1: Run MMAction2 Training ---
echo ""
echo "[1/2] Running MMAction2 training..."
echo "--------------------------------------"

if ! /workspace/invoke_train.sh "$POSITION_ARG"; then
    echo "✗ Training failed"

    # Write _FAILED marker
    python3 -c "
from minio import Minio
from io import BytesIO
import os

endpoint = os.getenv('MINIO_ENDPOINT', 'minio:9000')
secure = False
if endpoint.startswith('https://'):
    endpoint = endpoint[8:]
    secure = True
elif endpoint.startswith('http://'):
    endpoint = endpoint[7:]

client = Minio(
    endpoint,
    access_key=os.getenv('MINIO_ACCESS_KEY', 'minioadmin'),
    secret_key=os.getenv('MINIO_SECRET_KEY', 'minioadmin'),
    secure=secure
)

bucket = os.getenv('EXPERIMENT_BUCKET', 'experiment-runs')
failed_key = '${RUN_PATH}/_FAILED'
error_msg = 'Training failed during MMAction2 training phase'
client.put_object(bucket, failed_key, BytesIO(error_msg.encode()), len(error_msg))
print(f'Wrote failure marker: {bucket}/{failed_key}')
"
    exit 1
fi

echo "✓ Training completed successfully"

# --- Step 2: Post-Training Processing ---
echo ""
echo "[2/2] Running post-training MLflow processing..."
echo "--------------------------------------"

if ! python3 /workspace/scripts/post_training_mlflow.py \
    --position "$POSITION" \
    --results-dir "$RESULTS_DIR" \
    --experiment-name "$EXPERIMENT_NAME" \
    --model-name "$MODEL_NAME" \
    --run-name "$RUN_ID"; then
    echo "✗ Post-training processing failed"
    exit 1
fi

echo ""
echo "========================================="
echo "✓ MMACTION2 TRAINING WITH MLFLOW COMPLETED"
echo "========================================="
echo "Results:"
echo "  - MLflow Experiment: $EXPERIMENT_NAME"
echo "  - MLflow Run:        $RUN_ID"
echo "  - Model:             $MODEL_NAME (registered in Staging)"
echo "  - Artifacts:         MinIO ${EXPERIMENT_BUCKET:-experiment-runs}/${POSITION}/${RUN_ID}/"
echo "========================================="

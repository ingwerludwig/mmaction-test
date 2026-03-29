#!/usr/bin/env python3
"""
Post-training MLflow processing for MMAction2.

Since MMAction2 now uses built-in MLflowVisBackend for logging,
this script only handles:
1. Model registration to MLflow Model Registry
2. Checkpoint upload to MinIO
3. Success/failure marker writing

MLflowVisBackend already handles:
- Experiment creation
- Run creation (with run_name = RUN_ID)
- Metrics logging (top1_acc, top5_acc, mean_class_accuracy, etc.)
- Params logging (model config, hyperparameters)
- Artifact logging (config files, logs)
"""

import os
import sys
import argparse
import traceback
from pathlib import Path
from io import BytesIO
import mlflow
from mlflow.tracking import MlflowClient


def find_best_checkpoint(results_dir: str) -> str:
    """Find the best checkpoint from training results"""
    results_path = Path(results_dir)

    # MMAction2 saves checkpoints in work_dir
    checkpoint_files = list(results_path.glob("*.pth"))

    if not checkpoint_files:
        raise ValueError(f"No checkpoints found in {results_dir}")

    # Find best_*.pth first (saved by mmengine when key_indicator = 'top1_acc')
    best_ckpts = [f for f in checkpoint_files if 'best' in f.name.lower()]
    if best_ckpts:
        return str(best_ckpts[0])

    # Otherwise, get latest epoch checkpoint by modification time
    return str(max(checkpoint_files, key=lambda p: p.stat().st_mtime))


def register_model_to_registry(
    tracking_uri: str,
    experiment_name: str,
    run_name: str,
    model_name: str,
    checkpoint_path: str,
    position: str
):
    """
    Register trained model to MLflow Model Registry.

    Note: MLflowVisBackend already logged everything during training.
    We just need to find the run and register the model.
    """
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    # Find the run by experiment name and run name
    experiment = client.get_experiment_by_name(experiment_name)
    if not experiment:
        raise ValueError(f"Experiment not found: {experiment_name}")

    # Search for the run with matching run_name
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=f"tags.mlflow.runName = '{run_name}'"
    )

    if not runs:
        raise ValueError(f"Run not found: {run_name} in experiment {experiment_name}")

    run = runs[0]
    run_id = run.info.run_id

    print(f"Found MLflow run: {run_id}")
    print(f"Run name: {run_name}")

    # Log the checkpoint as an artifact (if not already logged)
    with mlflow.start_run(run_id=run_id):
        mlflow.log_artifact(checkpoint_path, artifact_path="model")

        # MMAction2 AccMetric logs top1_acc as the primary metric
        metrics = run.data.metrics
        top1_acc = metrics.get('top1_acc')

        if top1_acc is not None:
            print(f"Final top1_acc: {top1_acc:.4f}")
        else:
            print("Final top1_acc: not found in metrics")

    # Register model
    model_uri = f"runs:/{run_id}/model"

    try:
        result = mlflow.register_model(
            model_uri=model_uri,
            name=model_name,
            tags={
                'position':      position,
                'framework':     'mmaction',
                'best_top1_acc': str(top1_acc),
                'checkpoint':    Path(checkpoint_path).name,
            }
        )

        version = result.version
        print(f"✓ Model registered: {model_name} v{version}")

        # Transition to Staging
        client.transition_model_version_stage(
            name=model_name,
            version=version,
            stage="Staging"
        )
        print(f"✓ Model transitioned to Staging")

        return version

    except Exception as e:
        print(f"Model registration failed: {e}")
        raise


def _get_minio_client():
    """Create MinIO client, stripping http:// prefix if present."""
    from minio import Minio

    endpoint = os.getenv("MINIO_ENDPOINT", "minio:9000")
    secure = False
    if endpoint.startswith("https://"):
        endpoint = endpoint[8:]
        secure = True
    elif endpoint.startswith("http://"):
        endpoint = endpoint[7:]

    return Minio(
        endpoint,
        access_key=os.getenv("MINIO_ACCESS_KEY", "minioadmin"),
        secret_key=os.getenv("MINIO_SECRET_KEY", "minioadmin"),
        secure=secure
    )


def find_config(results_dir: str) -> str:
    """Find the mmaction2 config saved by mmengine during training.

    mmengine copies the resolved config to the work_dir root as {config_name}.py.
    Pick the most recently modified .py file there (excluding __init__.py etc.).
    """
    results_path = Path(results_dir)
    config_files = sorted(
        [p for p in results_path.glob("*.py") if not p.name.startswith("_")],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not config_files:
        raise ValueError(f"No config .py found in {results_dir}/")
    return str(config_files[0])


def upload_to_minio(checkpoint_path: str, run_path: str, bucket: str):
    """Upload checkpoint to MinIO experiment-runs bucket"""
    client = _get_minio_client()

    checkpoint_key = f"{run_path}/checkpoints/{Path(checkpoint_path).name}"
    client.fput_object(bucket, checkpoint_key, checkpoint_path)
    print(f"✓ Uploaded checkpoint to MinIO: {bucket}/{checkpoint_key}")


def upload_config_to_minio(config_path: str, run_path: str, bucket: str):
    """Upload mmaction2 config to MinIO so downstream steps can use it without the bind mount."""
    client = _get_minio_client()

    config_key = f"{run_path}/config.py"
    client.fput_object(bucket, config_key, config_path)
    print(f"✓ Uploaded config to MinIO: {bucket}/{config_key}")


def write_success_marker(run_path: str, bucket: str):
    """Write _SUCCESS marker to MinIO for Airflow sensor"""
    client = _get_minio_client()

    success_key = f"{run_path}/_SUCCESS"
    client.put_object(bucket, success_key, BytesIO(b""), 0)
    print(f"✓ Wrote success marker: {bucket}/{success_key}")


def write_failed_marker(run_path: str, bucket: str, error_msg: str):
    """Write _FAILED marker to MinIO for Airflow sensor"""
    client = _get_minio_client()

    failed_key = f"{run_path}/_FAILED"
    error_bytes = error_msg.encode('utf-8')
    client.put_object(bucket, failed_key, BytesIO(error_bytes), len(error_bytes))
    print(f"✗ Wrote failed marker: {bucket}/{failed_key}")


def main():
    parser = argparse.ArgumentParser(
        description="Post-training MLflow processing for MMAction2 (model registration only)"
    )
    parser.add_argument("--position",        required=True, help="pos1, pos2, etc.")
    parser.add_argument("--results-dir",     required=True, help="Path to mmaction2 work_dir")
    parser.add_argument("--experiment-name", required=True, help="MLflow experiment name")
    parser.add_argument("--model-name",      required=True, help="Model name for registry")
    parser.add_argument("--run-name",        required=True, help="Run name (from Airflow RUN_ID)")
    args = parser.parse_args()

    mlflow_uri       = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow-server:5000")
    experiment_bucket = os.getenv("EXPERIMENT_BUCKET", "experiment-runs")
    run_path         = os.getenv("RUN_PATH") or f"{args.position}/{args.run_name}"

    print("=" * 60)
    print("Post-Training Processing (Model Registration)")
    print("=" * 60)
    print(f"Position:    {args.position}")
    print(f"Run Path:    {run_path}")
    print(f"Results Dir: {args.results_dir}")
    print(f"Experiment:  {args.experiment_name}")
    print(f"Model:       {args.model_name}")
    print(f"Run Name:    {args.run_name}")
    print(f"MLflow URI:  {mlflow_uri}")
    print("=" * 60)
    print("")
    print("NOTE: Metrics/params already logged by MLflowVisBackend during training")
    print("      This script only handles model registration")
    print("")

    try:
        # Find best checkpoint
        print("[1/5] Finding best checkpoint...")
        checkpoint_path = find_best_checkpoint(args.results_dir)
        print(f"✓ Found checkpoint: {checkpoint_path}")

        # Register model to MLflow Model Registry
        print(f"\n[2/5] Registering model to MLflow...")
        version = register_model_to_registry(
            tracking_uri=mlflow_uri,
            experiment_name=args.experiment_name,
            run_name=args.run_name,
            model_name=args.model_name,
            checkpoint_path=checkpoint_path,
            position=args.position
        )

        # Upload checkpoint to MinIO
        print(f"\n[3/5] Uploading checkpoint to MinIO...")
        upload_to_minio(checkpoint_path, run_path, experiment_bucket)

        # Upload config to MinIO
        print(f"\n[4/5] Uploading mmaction2 config to MinIO...")
        config_path = find_config(args.results_dir)
        print(f"✓ Found config: {config_path}")
        upload_config_to_minio(config_path, run_path, experiment_bucket)

        # Write success marker
        print(f"\n[5/5] Writing success marker...")
        write_success_marker(run_path, experiment_bucket)

        print("\n" + "=" * 60)
        print("✓ POST-TRAINING PROCESSING COMPLETED")
        print("=" * 60)
        print(f"Model:   {args.model_name} v{version} (Staging)")
        print(f"MinIO:   {experiment_bucket}/{run_path}/checkpoints/ + config.py")
        print(f"MLflow:  {args.experiment_name} / {args.run_name}")
        print("=" * 60)

    except Exception as e:
        error_msg = f"Error: {str(e)}\n\n{traceback.format_exc()}"
        print(f"\n✗ POST-TRAINING PROCESSING FAILED:\n{error_msg}")

        try:
            write_failed_marker(run_path, experiment_bucket, error_msg)
        except Exception as marker_error:
            print(f"Failed to write failure marker: {marker_error}")

        sys.exit(1)


if __name__ == "__main__":
    main()

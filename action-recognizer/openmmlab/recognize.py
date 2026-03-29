"""
recognize.py — MMAction2 inference entrypoint
Video → recognitions.jsonl

Contract (recognitions.jsonl):
  {"schema_version":"1.0","clip_id":0,"start_frame":0,"end_frame":31,"recognitions":[{"label":0,"score":0.95}]}

  One record per sliding-window clip. `recognitions` contains all classes
  whose score meets --score-thr, sorted by score descending.

Usage:
  python recognize.py \
    --config      /workspace/work_dirs/<run>/model.py \
    --checkpoint  /workspace/work_dirs/<run>/epoch_15.pth \
    --video       /input/video.mp4 \
    --output      /output/recognitions.jsonl \
    --score-thr   0.4 \
    --window-size 32 \
    --stride      16

Environment variables (override CLI args if set):
  RECOGNIZE_CONFIG       Path to mmaction config
  RECOGNIZE_CHECKPOINT   Path to checkpoint
  RECOGNIZE_SCORE_THR    Score threshold (float)
  RECOGNIZE_VIDEO        Input video path
  RECOGNIZE_OUTPUT       Output JSONL path
  RECOGNIZE_WINDOW_SIZE  Clip window size in frames (default: 32)
  RECOGNIZE_STRIDE       Sliding window stride in frames (default: 16)
"""
import argparse
import json
import os

SCHEMA_VERSION = "1.0"


def parse_args():
    p = argparse.ArgumentParser(description="MMAction2 video → recognitions.jsonl")
    p.add_argument("--config",       default=os.getenv("RECOGNIZE_CONFIG"),      required=not os.getenv("RECOGNIZE_CONFIG"))
    p.add_argument("--checkpoint",   default=os.getenv("RECOGNIZE_CHECKPOINT"),  required=not os.getenv("RECOGNIZE_CHECKPOINT"))
    p.add_argument("--video",        default=os.getenv("RECOGNIZE_VIDEO"),       required=not os.getenv("RECOGNIZE_VIDEO"))
    p.add_argument("--output",       default=os.getenv("RECOGNIZE_OUTPUT"),      required=not os.getenv("RECOGNIZE_OUTPUT"))
    p.add_argument("--score-thr",    type=float, default=float(os.getenv("RECOGNIZE_SCORE_THR",   "0.3")))
    p.add_argument("--window-size",  type=int,   default=int(os.getenv("RECOGNIZE_WINDOW_SIZE",   "32")))
    p.add_argument("--stride",       type=int,   default=int(os.getenv("RECOGNIZE_STRIDE",        "16")))
    p.add_argument("--device",       default=os.getenv("RECOGNIZE_DEVICE", "cuda:0"))
    return p.parse_args()


def run(args):
    # Lazy imports so the module is importable even without mmaction installed
    import cv2
    import numpy as np
    from mmaction.apis import init_recognizer, inference_recognizer

    print(f"[recognize] config:      {args.config}",      flush=True)
    print(f"[recognize] checkpoint:  {args.checkpoint}",  flush=True)
    print(f"[recognize] video:       {args.video}",       flush=True)
    print(f"[recognize] output:      {args.output}",      flush=True)
    print(f"[recognize] score_thr:   {args.score_thr}",   flush=True)
    print(f"[recognize] window_size: {args.window_size}", flush=True)
    print(f"[recognize] stride:      {args.stride}",      flush=True)

    model = init_recognizer(args.config, args.checkpoint, device=args.device)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {args.video}")

    # Read all frames upfront — required for sliding-window construction
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()

    total_frames = len(frames)
    print(f"[recognize] total frames: {total_frames}", flush=True)

    if total_frames < args.window_size:
        raise RuntimeError(
            f"Video has {total_frames} frames but window_size={args.window_size}. "
            f"Use a smaller --window-size."
        )

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    clip_id = 0
    with open(args.output, "w") as f:
        for start in range(0, total_frames - args.window_size + 1, args.stride):
            end = start + args.window_size - 1  # inclusive
            clip_frames = frames[start : start + args.window_size]

            # Pass pre-loaded frames via dict — uses mmaction2 raw-frame pipeline
            data = dict(
                imgs=clip_frames,          # list of np.ndarray [H, W, C] BGR
                label=-1,
                start_index=0,
                modality="RGB",
                total_frames=len(clip_frames),
            )
            result = inference_recognizer(model, data)

            # result is ActionDataSample (mmaction2 v1.x)
            # pred_score: Tensor [num_classes] — scores for all classes
            # pred_label: Tensor scalar — argmax class index
            scores = result.pred_score.cpu().tolist()

            recognitions = []
            for label, score in enumerate(scores):
                if score >= args.score_thr:
                    recognitions.append({
                        "label": label,
                        "score": round(float(score), 4),
                    })

            # Sort by score descending
            recognitions.sort(key=lambda x: x["score"], reverse=True)

            record = {
                "schema_version": SCHEMA_VERSION,
                "clip_id":        clip_id,
                "start_frame":    start,
                "end_frame":      end,
                "recognitions":   recognitions,
            }
            f.write(json.dumps(record) + "\n")
            clip_id += 1

    print(f"[recognize] wrote {clip_id} clips → {args.output}", flush=True)


if __name__ == "__main__":
    args = parse_args()
    run(args)

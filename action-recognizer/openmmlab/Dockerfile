# ==============================================================
#  MMAction2 Action Recognizer Image
#  Image: mmaction2-openmmlab:v0.1.0
#  Base: CUDA 12.8, Ubuntu 22.04
#
#  Baked into image:
#    - Python venv at /workspace/.venv (fully pinned dependencies)
#    - MMAction2 source at /workspace/core/mmaction2/
#    - Pretrained checkpoints at /workspace/checkpoints/
#    - Training scripts at /workspace/scripts/ and /workspace/invoke_train.sh
#    - recognize.py entrypoint: reads video → outputs recognitions.jsonl
#
#  Mount from host at runtime:
#    - /workspace/data/training/                        ← training data (includes action_test/)
#    - /workspace/core/mmaction2/configs/recognition/   ← custom position configs
#    - /workspace/work_dirs/                            ← training outputs + inference checkpoints
#
#  Smoke test (after docker run):
#    bash /workspace/test_recognize.sh
# ==============================================================

# === BUILDER STAGE ===
FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV MAX_JOBS=8
ENV FORCE_CUDA=1
ENV MMCV_WITH_OPS=1
ENV TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0+PTX"

# Venv in builder
ENV VIRTUAL_ENV=/opt/venv
ENV PATH="$VIRTUAL_ENV/bin:$PATH"

# Install build dependencies
RUN apt-get update && apt-get install -y \
    python3 python3-pip python3-venv python3-dev \
    git build-essential ninja-build \
 && rm -rf /var/lib/apt/lists/* \
 && ln -sf /usr/bin/python3 /usr/bin/python

# Create and setup venv
RUN python3 -m venv /opt/venv
RUN pip install --upgrade pip "setuptools<80" wheel

# Install PyTorch (CUDA 12.8)
RUN pip install --no-cache-dir \
    torch==2.8.0+cu128 \
    torchvision==0.23.0+cu128 \
    torchaudio==2.8.0+cu128 \
    --index-url https://download.pytorch.org/whl/cu128

# Install MMCV (exact commit)
RUN pip install --no-cache-dir --no-build-isolation \
    "mmcv @ git+https://github.com/open-mmlab/mmcv.git@57c4e25e06e2d4f8a9357c84bcd24089a284dc88"

# Install pycocotools build deps and package
RUN pip install --no-cache-dir numpy==2.1.2 Cython==3.1.5
RUN pip install --no-cache-dir --no-build-isolation pycocotools

# Install all other pinned dependencies
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Copy mmaction source only (no ByteTrack) and install
COPY core/ /opt/core/
RUN pip install --no-cache-dir --no-deps --no-build-isolation /opt/core

# === FINAL STAGE ===
FROM nvidia/cuda:12.8.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV VIRTUAL_ENV=/workspace/.venv
ENV PATH="$VIRTUAL_ENV/bin:$PATH"

# Install only runtime system dependencies (no build tools)
RUN apt-get update && apt-get install -y \
    python3 python3-pip python3-venv \
    git wget curl \
    libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/* \
 && apt-get clean \
 && ln -sf /usr/bin/python3 /usr/bin/python

# Copy the entire venv from builder
COPY --from=builder /opt/venv /workspace/.venv

# Copy source code and artifacts (mmaction already installed in venv via builder)
COPY core/ /workspace/core/mmaction2/
COPY scripts/ /workspace/scripts/
COPY invoke_train.sh /workspace/invoke_train.sh
COPY recognize.py /workspace/recognize.py
COPY test_recognize.sh /workspace/test_recognize.sh
COPY checkpoints/ /workspace/checkpoints/
RUN chmod +x \
    /workspace/scripts/train_with_mlflow.sh \
    /workspace/invoke_train.sh \
    /workspace/test_recognize.sh

# Create mount-point placeholders
RUN mkdir -p \
    /workspace/work_dirs \
    /workspace/mlflow_logs \
    /workspace/core/mmaction2/configs/recognition \
 && for p in pos1 pos2 pos3 pos4 pos5; do \
        mkdir -p /workspace/data/training/$p; \
    done

# Clean up any pip cache in the final image
RUN pip cache purge

CMD ["/bin/bash"]

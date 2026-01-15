# ============================================================================
# GalaxyGAN Training Container
# Multi-stage build for optimized production images
# ============================================================================
ARG CUDA_VERSION=12.1.1
ARG CUDNN_VERSION=8
ARG UBUNTU_VERSION=22.04

# -----------------------------------------------------------------------------
# Stage 1: Base CUDA image with system dependencies
# -----------------------------------------------------------------------------
FROM nvidia/cuda:${CUDA_VERSION}-cudnn${CUDNN_VERSION}-devel-ubuntu${UBUNTU_VERSION} AS base

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    ca-certificates \
    git \
    ninja-build \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libffi-dev \
    libjpeg-dev \
    libpng-dev \
    python3.11 \
    python3.11-dev \
    python3.11-venv \
    python3-pip \
    && rm -rf /var/lib/apt/lists/*

# Set Python 3.11 as default
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.11 1 \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1

# Upgrade pip
RUN python -m pip install --upgrade pip setuptools wheel

# -----------------------------------------------------------------------------
# Stage 2: Python dependencies
# -----------------------------------------------------------------------------
FROM base AS dependencies

WORKDIR /app

# Install PyTorch with CUDA support
RUN pip install --no-cache-dir \
    torch==2.2.0 \
    torchvision==0.17.0 \
    --index-url https://download.pytorch.org/whl/cu121

# Copy and install project dependencies
COPY pyproject.toml README.md ./
COPY src/ ./src/

RUN pip install --no-cache-dir -e ".[dev]"

# -----------------------------------------------------------------------------
# Stage 3: Training image
# -----------------------------------------------------------------------------
FROM dependencies AS training

WORKDIR /app

# Copy full project
COPY . .

# Create directories
RUN mkdir -p /data /outputs /checkpoints

# Set environment variables
ENV DATA_DIR=/data
ENV OUTPUT_DIR=/outputs
ENV CHECKPOINT_DIR=/checkpoints
ENV CUDA_VISIBLE_DEVICES=0

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import torch; assert torch.cuda.is_available()"

# Default command: training
ENTRYPOINT ["python", "-m", "galaxygan.training.train"]
CMD ["--config", "configs/stylegan3_256.yaml"]

# -----------------------------------------------------------------------------
# Stage 4: Inference/Serving image (lighter weight)
# -----------------------------------------------------------------------------
FROM nvidia/cuda:${CUDA_VERSION}-cudnn${CUDNN_VERSION}-runtime-ubuntu${UBUNTU_VERSION} AS inference

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# Minimal system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3-pip \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.11 1

WORKDIR /app

# Install runtime dependencies only
RUN pip install --no-cache-dir \
    torch==2.2.0 \
    torchvision==0.17.0 \
    --index-url https://download.pytorch.org/whl/cu121

RUN pip install --no-cache-dir \
    fastapi>=0.109.0 \
    uvicorn[standard]>=0.27.0 \
    gradio>=4.15.0 \
    pydantic>=2.5.0 \
    pydantic-settings>=2.1.0 \
    Pillow>=10.0.0 \
    numpy>=1.26.0

# Copy application code
COPY src/ ./src/
COPY configs/ ./configs/

# Create model directory
RUN mkdir -p /models

ENV MODEL_PATH=/models/generator.pt
ENV PORT=8000

# Expose ports
EXPOSE 8000 7860

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Run API server
ENTRYPOINT ["python", "-m", "galaxygan.serving.api"]
CMD ["--host", "0.0.0.0", "--port", "8000"]

# GalaxyGAN Generator

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![CUDA](https://img.shields.io/badge/CUDA-12.x-brightgreen.svg)

**Production-ready GAN system for generating photorealistic synthetic galaxy images using StyleGAN3**

[Features](#features) • [Installation](#installation) • [Quick Start](#quick-start) • [Training](#training) • [Results](#results) • [API](#api)

</div>

---

## Overview

GalaxyGAN is a state-of-the-art deep learning system that generates high-quality synthetic galaxy images using StyleGAN3 architecture. Trained on the Galaxy Zoo 2 dataset (37,000+ real galaxy images), it can produce photorealistic spiral, elliptical, and irregular galaxy images at 256x256 resolution.

## Features

- **StyleGAN3-T Architecture** - Alias-free generation with translation equivariance
- **37,000+ Galaxy Images** - Trained on Galaxy Zoo 2 citizen science dataset  
- **Mixed Precision Training** - FP16/FP32 for 2x faster training
- **Adaptive Augmentation** - ADA for stable training with limited data
- **Experiment Tracking** - MLflow & Weights & Biases integration
- **Production Serving** - FastAPI + Triton Inference Server
- **Docker Ready** - Full containerization with Docker Compose
- **Kubernetes Deploy** - Helm charts for cloud deployment

## Project Structure

```
GalaxyGAN/
├── configs/                 # Training configurations
│   └── stylegan3_256.yaml   # Main config (resolution, batch size, etc.)
├── data/
│   └── raw/galaxy_zoo/      # Galaxy Zoo 2 dataset
├── notebooks/
│   └── GalaxyGAN_Colab.ipynb # Google Colab training notebook
├── src/galaxygan/
│   ├── config/              # Pydantic configuration schemas
│   ├── data/                # Dataset & data loading
│   ├── models/              # StyleGAN3 Generator & Discriminator
│   ├── training/            # Training loop & trainer
│   ├── serving/             # FastAPI inference server
│   └── agent/               # AI agent integration
├── docker/                  # Docker configurations
├── k8s/                     # Kubernetes manifests
└── outputs/                 # Checkpoints & generated samples
```

## Installation

### Prerequisites
- Python 3.10+
- CUDA 12.x with cuDNN 8.9+
- 8GB+ VRAM GPU (RTX 2070 or better)

### Local Setup

```bash
# Clone repository
git clone https://github.com/achrafS133/GalaxyGAN.git
cd GalaxyGAN

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # Linux/Mac

# Install package
pip install -e .
```

### Download Dataset

```bash
# Install Kaggle CLI
pip install kaggle

# Download Galaxy Zoo 2 (~3GB)
kaggle datasets download -d jaimetrickz/galaxy-zoo-2-images
unzip galaxy-zoo-2-images.zip -d data/raw/galaxy_zoo/
```

## Quick Start

### Generate Galaxies (Inference)

```python
import torch
from galaxygan.models import Generator

# Load trained model
G = Generator(z_dim=512, w_dim=512, img_resolution=256)
G.load_state_dict(torch.load('outputs/checkpoints/latest.pt')['G_ema'])
G.eval().cuda()

# Generate random galaxies
z = torch.randn(16, 512).cuda()
images = G(z)  # Shape: [16, 3, 256, 256]
```

### Start API Server

```bash
python -m galaxygan.serving.api
# Server running at http://localhost:8000
# Docs at http://localhost:8000/docs
```

## Training

### Local Training

```bash
# Basic training (100 kimg)
python -m galaxygan.training.train train \
    --config configs/stylegan3_256.yaml \
    --data-dir data/raw/galaxy_zoo/images_gz2/images

# Resume from checkpoint
python -m galaxygan.training.train train \
    --config configs/stylegan3_256.yaml \
    --data-dir data/raw/galaxy_zoo/images_gz2/images \
    --resume outputs/checkpoints/latest.pt
```

### Google Colab (Recommended for Speed)

For faster training on free T4/V100 GPUs:

1. Open `notebooks/GalaxyGAN_Colab.ipynb` in [Google Colab](https://colab.research.google.com)
2. Select GPU runtime (Runtime > Change runtime type > T4 GPU)
3. Run all cells

**Training times:**
| Platform | GPU | 100 kimg | 500 kimg |
|----------|-----|----------|----------|
| Local | RTX 2070 (8GB) | ~28 hrs | ~140 hrs |
| Colab | T4 (16GB) | ~8 hrs | ~40 hrs |
| Cloud | V100 (32GB) | ~4 hrs | ~20 hrs |

### Configuration

Edit `configs/stylegan3_256.yaml`:

```yaml
model:
  architecture: stylegan3-t
  z_dim: 512
  w_dim: 512
  img_resolution: 256

training:
  batch_size: 4        # Adjust based on VRAM
  total_kimg: 100      # Total training images (x1000)
  g_lr: 0.0025
  d_lr: 0.002

data:
  resolution: 256
```

## Results

### Training Metrics

| Metric | Value |
|--------|-------|
| Generator Loss | ~0.70 |
| Discriminator Loss | ~1.39 (equilibrium) |
| Generator Params | 27.4M |
| Discriminator Params | 24.0M |

### Generated Samples

After 100 kimg of training, the model generates realistic galaxy morphologies:

- Spiral arms with proper structure
- Elliptical galaxy shapes
- Central bulge features
- Realistic color gradients

## API Reference

### REST Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/generate` | POST | Generate galaxy images |
| `/interpolate` | POST | Interpolate between two galaxies |
| `/health` | GET | Health check |

### Generate Request

```bash
curl -X POST http://localhost:8000/generate \
    -H "Content-Type: application/json" \
    -d '{"num_images": 4, "seed": 42}'
```

### Response

```json
{
    "images": ["base64_encoded_image_1", "base64_encoded_image_2", ...],
    "seeds": [42, 43, 44, 45],
    "generation_time_ms": 150
}
```

## Docker

```bash
# Build image
docker build -t galaxygan:latest -f docker/Dockerfile .

# Run training
docker run --gpus all -v $(pwd)/data:/app/data galaxygan:latest train

# Run API server
docker run --gpus all -p 8000:8000 galaxygan:latest serve
```

## Model Weights

Pre-trained checkpoints:

| Model | Resolution | kimg | Download |
|-------|------------|------|----------|
| GalaxyGAN-100k | 256x256 | 100 | [Coming Soon] |
| GalaxyGAN-500k | 256x256 | 500 | [Coming Soon] |

## Contributing

Contributions are welcome! Please read our [Contributing Guide](CONTRIBUTING.md) for details.

```bash
# Run tests
pytest tests/

# Format code
black src/
isort src/
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- [Galaxy Zoo](https://www.galaxyzoo.org/) for the citizen science dataset
- [NVIDIA StyleGAN3](https://github.com/NVlabs/stylegan3) for the architecture
- [PyTorch](https://pytorch.org/) team for the deep learning framework

## Author

**Achraf ER-RAHOUTI**

- GitHub: [@achrafS133](https://github.com/achrafS133)

## Citation

```bibtex
@software{galaxygan2026,
  author = {Achraf ER-RAHOUTI},
  title = {GalaxyGAN: Synthetic Galaxy Image Generation with StyleGAN3},
  year = {2026},
  url = {https://github.com/achrafS133/GalaxyGAN}
}
```

---

<div align="center">
Made for astronomy and deep learning research
</div>

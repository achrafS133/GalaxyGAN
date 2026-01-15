"""FastAPI inference server for GalaxyGAN.

Production-ready API with:
- Model loading and caching
- Batched generation
- Prometheus metrics
- Health/readiness checks
- Request validation
"""

import io
import time
import base64
import asyncio
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from PIL import Image
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings


# =============================================================================
# Configuration
# =============================================================================

class ServerSettings(BaseSettings):
    """Server configuration from environment."""
    
    model_path: str = Field(default="models/generator.pt")
    device: str = Field(default="cuda")
    max_batch_size: int = Field(default=8)
    default_truncation: float = Field(default=0.7)
    enable_gradio: bool = Field(default=True)
    
    # Model parameters
    latent_dim: int = Field(default=512)
    resolution: int = Field(default=256)
    
    class Config:
        env_prefix = "GALAXYGAN_"


settings = ServerSettings()


# =============================================================================
# Global State
# =============================================================================

class ModelState:
    """Global model state container."""
    
    def __init__(self):
        self.generator = None
        self.device = None
        self.loaded_at = None
        self.generation_count = 0
        self.total_latency_ms = 0


model_state = ModelState()


# =============================================================================
# Model Loading
# =============================================================================

def load_generator(model_path: str, device: str = "cuda") -> torch.nn.Module:
    """Load generator model from checkpoint.
    
    Args:
        model_path: Path to model checkpoint
        device: Device to load model on
        
    Returns:
        Loaded generator model
    """
    from galaxygan.models.generator import Generator
    
    if not Path(model_path).exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    
    # Initialize generator
    # Try to get config from checkpoint, otherwise use defaults
    config = checkpoint.get("config", {})
    generator = Generator(
        z_dim=config.get("latent_dim", settings.latent_dim),
        w_dim=config.get("w_dim", 512),
        img_resolution=config.get("resolution", settings.resolution),
        img_channels=3,
    )
    
    # Load weights
    if "g_ema" in checkpoint:
        generator.load_state_dict(checkpoint["g_ema"])
    elif "generator" in checkpoint:
        generator.load_state_dict(checkpoint["generator"])
    else:
        generator.load_state_dict(checkpoint)
    
    generator = generator.to(device)
    generator.eval()
    
    return generator


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler for startup/shutdown."""
    # Startup
    try:
        model_state.device = torch.device(settings.device if torch.cuda.is_available() else "cpu")
        model_state.generator = load_generator(settings.model_path, str(model_state.device))
        model_state.loaded_at = datetime.now()
        print(f"✓ Generator loaded on {model_state.device}")
    except Exception as e:
        print(f"⚠ Failed to load model: {e}")
        print("  API will start but /generate will fail until model is loaded")
    
    yield
    
    # Shutdown
    if model_state.generator is not None:
        del model_state.generator
        torch.cuda.empty_cache()


# =============================================================================
# FastAPI App
# =============================================================================

def create_app() -> FastAPI:
    """Create FastAPI application."""
    
    app = FastAPI(
        title="GalaxyGAN API",
        description="Generate synthetic galaxy images using StyleGAN3",
        version="1.0.0",
        lifespan=lifespan,
    )
    
    # CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    return app


app = create_app()


# =============================================================================
# Request/Response Models
# =============================================================================

class GenerateRequest(BaseModel):
    """Request model for image generation."""
    
    num_images: int = Field(default=1, ge=1, le=16, description="Number of images to generate")
    truncation_psi: float = Field(default=0.7, ge=0.0, le=1.0, description="Truncation parameter (0-1)")
    seed: Optional[int] = Field(default=None, description="Random seed for reproducibility")
    return_format: str = Field(default="base64", description="Return format: base64, url, or bytes")


class GenerateResponse(BaseModel):
    """Response model for image generation."""
    
    images: List[str] = Field(description="Generated images in base64 or URLs")
    seed: int = Field(description="Random seed used")
    latency_ms: float = Field(description="Generation time in milliseconds")
    model_version: str = Field(default="1.0.0", description="Model version")


class HealthResponse(BaseModel):
    """Health check response."""
    
    status: str
    model_loaded: bool
    device: str
    uptime_seconds: float
    generation_count: int


class MetricsResponse(BaseModel):
    """Prometheus-style metrics response."""
    
    generation_count: int
    average_latency_ms: float
    gpu_memory_used_mb: float
    gpu_memory_total_mb: float


# =============================================================================
# API Endpoints
# =============================================================================

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint for Kubernetes probes."""
    uptime = 0.0
    if model_state.loaded_at:
        uptime = (datetime.now() - model_state.loaded_at).total_seconds()
    
    return HealthResponse(
        status="healthy" if model_state.generator is not None else "degraded",
        model_loaded=model_state.generator is not None,
        device=str(model_state.device) if model_state.device else "none",
        uptime_seconds=uptime,
        generation_count=model_state.generation_count,
    )


@app.get("/ready")
async def readiness_check():
    """Readiness probe - only ready when model is loaded."""
    if model_state.generator is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "ready"}


@app.get("/metrics")
async def get_metrics():
    """Prometheus metrics endpoint."""
    gpu_mem_used = 0.0
    gpu_mem_total = 0.0
    
    if torch.cuda.is_available():
        gpu_mem_used = torch.cuda.memory_allocated() / 1024 / 1024
        gpu_mem_total = torch.cuda.get_device_properties(0).total_memory / 1024 / 1024
    
    avg_latency = 0.0
    if model_state.generation_count > 0:
        avg_latency = model_state.total_latency_ms / model_state.generation_count
    
    return MetricsResponse(
        generation_count=model_state.generation_count,
        average_latency_ms=avg_latency,
        gpu_memory_used_mb=gpu_mem_used,
        gpu_memory_total_mb=gpu_mem_total,
    )


@app.post("/v1/generate", response_model=GenerateResponse)
async def generate_images(request: GenerateRequest):
    """Generate galaxy images.
    
    Args:
        request: Generation parameters
        
    Returns:
        Generated images in requested format
    """
    if model_state.generator is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    # Set seed
    seed = request.seed if request.seed is not None else np.random.randint(0, 2**31)
    torch.manual_seed(seed)
    
    # Clamp batch size
    num_images = min(request.num_images, settings.max_batch_size)
    
    start_time = time.perf_counter()
    
    try:
        with torch.no_grad():
            # Generate latent vectors
            z = torch.randn(num_images, settings.latent_dim, device=model_state.device)
            
            # Generate images
            images = model_state.generator(z, truncation_psi=request.truncation_psi)
            
            # Convert to PIL images
            images = (images.clamp(-1, 1) + 1) / 2 * 255
            images = images.permute(0, 2, 3, 1).cpu().numpy().astype(np.uint8)
        
        latency_ms = (time.perf_counter() - start_time) * 1000
        
        # Update metrics
        model_state.generation_count += num_images
        model_state.total_latency_ms += latency_ms
        
        # Convert to base64
        image_data = []
        for img_array in images:
            pil_img = Image.fromarray(img_array)
            buffer = io.BytesIO()
            pil_img.save(buffer, format="PNG")
            img_b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
            image_data.append(f"data:image/png;base64,{img_b64}")
        
        return GenerateResponse(
            images=image_data,
            seed=seed,
            latency_ms=latency_ms,
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")


@app.get("/v1/generate/single")
async def generate_single_image(
    truncation: float = 0.7,
    seed: Optional[int] = None,
):
    """Generate a single image and return as PNG.
    
    Args:
        truncation: Truncation parameter
        seed: Random seed
        
    Returns:
        PNG image response
    """
    if model_state.generator is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    seed = seed if seed is not None else np.random.randint(0, 2**31)
    torch.manual_seed(seed)
    
    with torch.no_grad():
        z = torch.randn(1, settings.latent_dim, device=model_state.device)
        image = model_state.generator(z, truncation_psi=truncation)
        
        image = (image.clamp(-1, 1) + 1) / 2 * 255
        image = image[0].permute(1, 2, 0).cpu().numpy().astype(np.uint8)
    
    pil_img = Image.fromarray(image)
    buffer = io.BytesIO()
    pil_img.save(buffer, format="PNG")
    buffer.seek(0)
    
    return StreamingResponse(
        buffer,
        media_type="image/png",
        headers={"X-Seed": str(seed)},
    )


@app.post("/v1/interpolate")
async def interpolate_latents(
    seed1: int,
    seed2: int,
    steps: int = 10,
    truncation: float = 0.7,
):
    """Generate interpolation between two latent vectors.
    
    Args:
        seed1: First seed
        seed2: Second seed
        steps: Number of interpolation steps
        truncation: Truncation parameter
        
    Returns:
        List of interpolated images
    """
    if model_state.generator is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    steps = min(steps, 30)  # Limit steps
    
    with torch.no_grad():
        # Generate end points
        torch.manual_seed(seed1)
        z1 = torch.randn(1, settings.latent_dim, device=model_state.device)
        
        torch.manual_seed(seed2)
        z2 = torch.randn(1, settings.latent_dim, device=model_state.device)
        
        # Interpolate
        images = []
        for i in range(steps):
            alpha = i / (steps - 1)
            z = torch.lerp(z1, z2, alpha)
            img = model_state.generator(z, truncation_psi=truncation)
            
            img = (img.clamp(-1, 1) + 1) / 2 * 255
            img = img[0].permute(1, 2, 0).cpu().numpy().astype(np.uint8)
            
            pil_img = Image.fromarray(img)
            buffer = io.BytesIO()
            pil_img.save(buffer, format="PNG")
            images.append(base64.b64encode(buffer.getvalue()).decode("utf-8"))
    
    return {
        "images": images,
        "seed1": seed1,
        "seed2": seed2,
        "steps": steps,
    }


# =============================================================================
# Entry Point
# =============================================================================

if __name__ == "__main__":
    import uvicorn
    import typer
    
    cli = typer.Typer()
    
    @cli.command()
    def serve(
        host: str = "0.0.0.0",
        port: int = 8000,
        workers: int = 1,
        reload: bool = False,
    ):
        """Start the inference server."""
        uvicorn.run(
            "galaxygan.serving.api:app",
            host=host,
            port=port,
            workers=workers,
            reload=reload,
        )
    
    cli()

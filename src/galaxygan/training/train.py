"""CLI entry point for training."""

import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

app = typer.Typer(help="GalaxyGAN Training CLI")
console = Console()


@app.command()
def train(
    config: Path = typer.Option(
        "configs/stylegan3_256.yaml",
        "--config", "-c",
        help="Path to training config file",
    ),
    output_dir: Path = typer.Option(
        "outputs",
        "--output-dir", "-o",
        help="Output directory",
    ),
    data_dir: Optional[Path] = typer.Option(
        None,
        "--data-dir", "-d",
        help="Override data directory path",
    ),
    resume: Optional[Path] = typer.Option(
        None,
        "--resume", "-r",
        help="Resume from checkpoint",
    ),
    wandb: bool = typer.Option(
        False,
        "--wandb",
        help="Enable W&B logging",
    ),
    device: str = typer.Option(
        "cuda",
        "--device",
        help="Training device",
    ),
) -> None:
    """Train GalaxyGAN model."""
    import torch
    from galaxygan.config import Config
    from galaxygan.training import Trainer
    
    console.print("[bold cyan]GalaxyGAN Training[/bold cyan]")
    console.print(f"Config: {config}")
    console.print(f"Output: {output_dir}")
    console.print(f"Device: {device}")
    
    # Check CUDA
    if device == "cuda" and not torch.cuda.is_available():
        console.print("[yellow]CUDA not available, falling back to CPU[/yellow]")
        device = "cpu"
    
    # Load config
    if config.exists():
        cfg = Config.from_yaml(config)
    else:
        console.print(f"[yellow]Config not found, using defaults[/yellow]")
        cfg = Config()
    
    # Override data directory if specified
    if data_dir:
        cfg.data.processed_dir = data_dir.parent
        # Store the actual data path for trainer to use
        cfg.data._data_path_override = data_dir
    
    # Enable W&B if requested
    if wandb:
        import os
        # W&B will be initialized in trainer
    
    # Create trainer
    trainer = Trainer(
        config=cfg,
        output_dir=output_dir,
        device=device,
        data_dir=data_dir,
    )
    
    # Resume if checkpoint provided
    if resume and resume.exists():
        trainer.load_checkpoint(resume)
    
    # Train
    try:
        trainer.train()
    except KeyboardInterrupt:
        console.print("\n[yellow]Training interrupted[/yellow]")
        trainer._save_checkpoint()


@app.command()
def evaluate(
    checkpoint: Path = typer.Argument(..., help="Path to model checkpoint"),
    data_dir: Path = typer.Option(
        "data/processed/train",
        "--data-dir", "-d",
        help="Path to real data",
    ),
    num_samples: int = typer.Option(
        10000,
        "--num-samples", "-n",
        help="Number of samples for evaluation",
    ),
    device: str = typer.Option(
        "cuda",
        "--device",
        help="Computation device",
    ),
) -> None:
    """Evaluate trained model."""
    import torch
    from galaxygan.models import Generator
    from galaxygan.training.metrics import evaluate_generator
    
    console.print("[bold cyan]GalaxyGAN Evaluation[/bold cyan]")
    
    # Load checkpoint
    ckpt = torch.load(checkpoint, map_location=device)
    
    # Create generator from config
    from galaxygan.config import ModelConfig
    model_cfg = ModelConfig(**ckpt.get("config", {}).get("model", {}))
    
    generator = Generator(
        z_dim=model_cfg.z_dim,
        w_dim=model_cfg.w_dim,
        img_resolution=model_cfg.resolution,
    )
    generator.load_state_dict(ckpt["G_ema"])
    generator.to(device)
    
    # Evaluate
    console.print(f"Evaluating on {num_samples} samples...")
    
    metrics = evaluate_generator(
        generator, data_dir, num_samples, device=device
    )
    
    console.print("\n[bold green]Results:[/bold green]")
    console.print(f"  FID: {metrics['fid']:.2f}")
    console.print(f"  KID: {metrics['kid_mean']:.4f} ± {metrics['kid_std']:.4f}")


if __name__ == "__main__":
    app()

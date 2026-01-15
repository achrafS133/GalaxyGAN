"""StyleGAN3 Trainer with MLflow and W&B integration.

Production-ready training loop with:
- Distributed training support
- Mixed precision (AMP)
- Experiment tracking
- Checkpointing
- Adaptive augmentation
"""

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeRemainingColumn
from rich.console import Console

from galaxygan.config import Config, TrainingConfig
from galaxygan.models import Generator, Discriminator, GANLoss
from galaxygan.data import GalaxyDataset, InfiniteDataLoader
from galaxygan.data.transforms import AdaptiveAugmentation


console = Console()


@dataclass
class TrainingState:
    """Mutable training state for checkpointing."""
    
    cur_kimg: float = 0.0
    cur_tick: int = 0
    best_fid: float = float("inf")
    
    g_loss_avg: float = 0.0
    d_loss_avg: float = 0.0
    
    # EMA
    g_ema_kimg: float = 0.0
    
    # Augmentation
    augment_p: float = 0.0
    
    # Metrics history
    metrics_history: Dict[str, list] = field(default_factory=dict)


class Trainer:
    """Main trainer class for GalaxyGAN.
    
    Handles the complete training loop including:
    - Model initialization
    - Data loading
    - Training iterations
    - Evaluation and checkpointing
    - Experiment tracking
    
    Args:
        config: Training configuration
        output_dir: Directory for outputs
        device: Training device
        rank: Process rank for distributed training
        world_size: Total number of processes
    """
    
    def __init__(
        self,
        config: Config,
        output_dir: str | Path = "outputs",
        device: str = "cuda",
        rank: int = 0,
        world_size: int = 1,
        data_dir: Path | None = None,
    ) -> None:
        self.config = config
        self.output_dir = Path(output_dir)
        self.device = torch.device(device)
        self.rank = rank
        self.world_size = world_size
        self.is_main = rank == 0
        self.data_dir = Path(data_dir) if data_dir else None
        
        # Create output directories
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "checkpoints").mkdir(exist_ok=True)
        (self.output_dir / "samples").mkdir(exist_ok=True)
        
        # Initialize state
        self.state = TrainingState()
        
        # Build models
        self._build_models()
        
        # Build optimizers
        self._build_optimizers()
        
        # Build data loader
        self._build_dataloader()
        
        # Loss functions
        self.loss_fn = GANLoss(
            loss_type="logistic",
            r1_gamma=config.training.r1_gamma,
        ).to(device)
        
        # Augmentation
        self.augment = AdaptiveAugmentation(
            initial_p=config.training.augment_p,
            target=config.training.ada_target,
            resolution=config.model.resolution,
        )
        
        # Mixed precision
        self.use_amp = config.training.use_amp and self.device.type == "cuda"
        self.scaler_g = GradScaler('cuda', enabled=self.use_amp)
        self.scaler_d = GradScaler('cuda', enabled=self.use_amp)
        
        # Experiment tracking
        self._setup_tracking()
    
    def _build_models(self) -> None:
        """Initialize generator and discriminator."""
        cfg = self.config.model
        
        self.G = Generator(
            z_dim=cfg.z_dim,
            w_dim=cfg.w_dim,
            img_resolution=cfg.resolution,
            img_channels=3,
            mapping_layers=cfg.mapping_layers,
            c_dim=cfg.c_dim,
        ).to(self.device)
        
        self.D = Discriminator(
            img_resolution=cfg.resolution,
            img_channels=3,
            c_dim=cfg.c_dim,
        ).to(self.device)
        
        # EMA of generator
        self.G_ema = Generator(
            z_dim=cfg.z_dim,
            w_dim=cfg.w_dim,
            img_resolution=cfg.resolution,
            img_channels=3,
            mapping_layers=cfg.mapping_layers,
            c_dim=cfg.c_dim,
        ).to(self.device)
        self.G_ema.load_state_dict(self.G.state_dict())
        self.G_ema.eval()
        
        # Distributed training
        if self.world_size > 1:
            self.G = DDP(self.G, device_ids=[self.rank])
            self.D = DDP(self.D, device_ids=[self.rank])
        
        if self.is_main:
            g_params = sum(p.numel() for p in self.G.parameters())
            d_params = sum(p.numel() for p in self.D.parameters())
            console.print(f"[green]Generator params: {g_params:,}[/green]")
            console.print(f"[green]Discriminator params: {d_params:,}[/green]")
    
    def _build_optimizers(self) -> None:
        """Initialize optimizers."""
        cfg = self.config.training
        
        self.opt_G = torch.optim.Adam(
            self.G.parameters(),
            lr=cfg.g_lr,
            betas=(cfg.g_beta1, cfg.g_beta2),
        )
        
        self.opt_D = torch.optim.Adam(
            self.D.parameters(),
            lr=cfg.d_lr,
            betas=(cfg.d_beta1, cfg.d_beta2),
        )
    
    def _build_dataloader(self) -> None:
        """Initialize data loader."""
        cfg = self.config.data
        
        # Use custom data directory if provided, otherwise use config
        data_path = self.data_dir if self.data_dir else cfg.processed_dir / "train"
        
        dataset = GalaxyDataset(
            root=data_path,
            resolution=cfg.resolution,
        )
        
        self.dataloader = InfiniteDataLoader(
            dataset,
            batch_size=self.config.training.batch_size,
            num_workers=0,  # Set to 0 on Windows to avoid multiprocessing issues
        )
        
        if self.is_main:
            console.print(f"[green]Dataset size: {len(dataset):,} images[/green]")
    
    def _setup_tracking(self) -> None:
        """Initialize experiment tracking."""
        if not self.is_main:
            return
        
        cfg = self.config.experiment
        
        # MLflow - disabled to avoid blocking
        self.mlflow_run = None
        console.print("[yellow]MLflow tracking disabled[/yellow]")
        
        # Weights & Biases
        if cfg.wandb_api_key:
            try:
                import wandb
                wandb.init(
                    project=cfg.wandb_project,
                    entity=cfg.wandb_entity,
                    name=cfg.run_name,
                    config={
                        "model": self.config.model.model_dump(),
                        "training": self.config.training.model_dump(),
                    },
                )
                self.wandb_run = wandb.run
                console.print("[green]W&B tracking enabled[/green]")
            except Exception as e:
                console.print(f"[yellow]W&B init failed: {e}[/yellow]")
                self.wandb_run = None
        else:
            self.wandb_run = None
    
    def train(self) -> None:
        """Main training loop."""
        cfg = self.config.training
        total_kimg = cfg.total_kimg
        batch_size = cfg.batch_size * self.world_size
        
        if self.is_main:
            console.print(f"\n[bold cyan]Starting training for {total_kimg} kimg[/bold cyan]\n")
        
        tick_start_kimg = self.state.cur_kimg
        tick_start_time = time.time()
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TimeRemainingColumn(),
            disable=not self.is_main,
        ) as progress:
            task = progress.add_task("Training", total=total_kimg)
            progress.update(task, completed=self.state.cur_kimg)
            
            while self.state.cur_kimg < total_kimg:
                # Get batch
                batch = next(self.dataloader)
                real_images = batch["image"].to(self.device)
                
                # Training step
                metrics = self._training_step(real_images)
                
                # Update state
                self.state.cur_kimg += batch_size / 1000
                progress.update(task, completed=self.state.cur_kimg)
                
                # Log metrics
                if self.state.cur_kimg - tick_start_kimg >= 1.0:  # Every 1 kimg
                    elapsed = time.time() - tick_start_time
                    kimg_per_sec = (self.state.cur_kimg - tick_start_kimg) / elapsed
                    
                    self._log_metrics({
                        **metrics,
                        "kimg_per_sec": kimg_per_sec,
                        "augment_p": self.state.augment_p,
                    })
                    
                    tick_start_kimg = self.state.cur_kimg
                    tick_start_time = time.time()
                    self.state.cur_tick += 1
                
                # Checkpoint
                if self.state.cur_kimg >= (self.state.cur_tick + 1) * cfg.checkpoint_interval / 1000:
                    self._save_checkpoint()
                
                # Evaluate
                if self.state.cur_kimg >= (self.state.cur_tick + 1) * cfg.eval_interval / 1000:
                    self._evaluate()
        
        # Final save
        self._save_checkpoint(final=True)
        
        if self.is_main:
            console.print("\n[bold green]Training complete![/bold green]")
    
    def _training_step(self, real_images: torch.Tensor) -> Dict[str, float]:
        """Single training step for G and D."""
        batch_size = real_images.size(0)
        device = self.device
        
        # Apply augmentation
        real_images = self.augment(real_images)
        
        # ========== Train Discriminator ==========
        self.D.train()
        self.opt_D.zero_grad()
        
        with autocast('cuda', enabled=self.use_amp):
            # Generate fakes
            z = torch.randn(batch_size, self.config.model.z_dim, device=device)
            with torch.no_grad():
                fake_images = self.G(z)
            fake_images = self.augment(fake_images)
            
            # Discriminator forward
            real_images.requires_grad_(True)
            real_logits = self.D(real_images)
            fake_logits = self.D(fake_images)
            
            # Loss
            d_loss, d_metrics = self.loss_fn.d_loss(real_logits, fake_logits)
            
            # R1 regularization (every 16 steps)
            if self.state.cur_tick % 16 == 0:
                r1_penalty = self.loss_fn.r1_penalty(real_images, real_logits)
                d_loss = d_loss + r1_penalty
                d_metrics["r1_penalty"] = r1_penalty.item()
        
        self.scaler_d.scale(d_loss).backward()
        self.scaler_d.step(self.opt_D)
        self.scaler_d.update()
        
        # Clear CUDA cache to free memory before generator update
        torch.cuda.empty_cache()
        
        # Update augmentation probability
        self.state.augment_p = self.augment.update(real_logits.detach())
        
        # ========== Train Generator ==========
        self.G.train()
        self.opt_G.zero_grad()
        
        with autocast('cuda', enabled=self.use_amp):
            # Generate fakes
            z = torch.randn(batch_size, self.config.model.z_dim, device=device)
            fake_images = self.G(z)
            fake_images = self.augment(fake_images)
            
            # Generator loss
            fake_logits = self.D(fake_images)
            g_loss = self.loss_fn.g_loss(fake_logits)
        
        self.scaler_g.scale(g_loss).backward()
        self.scaler_g.step(self.opt_G)
        self.scaler_g.update()
        
        # Update EMA
        self._update_ema()
        
        # Collect metrics
        metrics = {
            "g_loss": g_loss.item(),
            **d_metrics,
        }
        
        return metrics
    
    def _update_ema(self) -> None:
        """Update exponential moving average of generator."""
        cfg = self.config.training
        
        # Calculate EMA decay
        ema_nimg = cfg.ema_kimg * 1000
        if cfg.ema_rampup is not None:
            ema_nimg = min(ema_nimg, self.state.cur_kimg * 1000 * cfg.ema_rampup)
        ema_beta = 0.5 ** (self.config.training.batch_size / max(ema_nimg, 1e-8))
        
        # Update EMA weights
        with torch.no_grad():
            g_module = self.G.module if hasattr(self.G, "module") else self.G
            for p_ema, p in zip(self.G_ema.parameters(), g_module.parameters()):
                p_ema.copy_(p_ema * ema_beta + p * (1 - ema_beta))
    
    def _log_metrics(self, metrics: Dict[str, float]) -> None:
        """Log metrics to tracking systems."""
        if not self.is_main:
            return
        
        step = int(self.state.cur_kimg * 1000)
        
        # Console
        console.print(
            f"[dim]kimg {self.state.cur_kimg:.1f}[/dim] | "
            f"G: {metrics.get('g_loss', 0):.4f} | "
            f"D: {metrics.get('d_loss', 0):.4f} | "
            f"aug_p: {metrics.get('augment_p', 0):.3f}"
        )
        
        # MLflow
        if self.mlflow_run:
            import mlflow
            mlflow.log_metrics(metrics, step=step)
        
        # W&B
        if self.wandb_run:
            import wandb
            wandb.log(metrics, step=step)
    
    def _save_checkpoint(self, final: bool = False) -> None:
        """Save training checkpoint."""
        if not self.is_main:
            return
        
        g_module = self.G.module if hasattr(self.G, "module") else self.G
        d_module = self.D.module if hasattr(self.D, "module") else self.D
        
        checkpoint = {
            "G": g_module.state_dict(),
            "D": d_module.state_dict(),
            "G_ema": self.G_ema.state_dict(),
            "opt_G": self.opt_G.state_dict(),
            "opt_D": self.opt_D.state_dict(),
            "state": self.state,
            "config": self.config.model_dump(),
        }
        
        # Save checkpoint
        if final:
            path = self.output_dir / "checkpoints" / "final.pt"
        else:
            path = self.output_dir / "checkpoints" / f"checkpoint_{int(self.state.cur_kimg):06d}.pt"
        
        torch.save(checkpoint, path)
        console.print(f"[green]Saved checkpoint: {path}[/green]")
        
        # Save latest
        latest_path = self.output_dir / "checkpoints" / "latest.pt"
        torch.save(checkpoint, latest_path)
    
    def _evaluate(self) -> None:
        """Evaluate generator and save samples."""
        if not self.is_main:
            return
        
        console.print("[cyan]Evaluating...[/cyan]")
        
        # Generate samples
        with torch.no_grad():
            samples = self.G_ema.generate(batch_size=16, device=self.device, truncation_psi=0.7)
        
        # Save sample grid
        from torchvision.utils import save_image
        sample_path = self.output_dir / "samples" / f"samples_{int(self.state.cur_kimg):06d}.png"
        save_image(samples, sample_path, nrow=4, padding=2)
        
        console.print(f"[green]Saved samples: {sample_path}[/green]")
    
    def load_checkpoint(self, path: str | Path) -> None:
        """Load checkpoint and resume training."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        
        g_module = self.G.module if hasattr(self.G, "module") else self.G
        d_module = self.D.module if hasattr(self.D, "module") else self.D
        
        g_module.load_state_dict(checkpoint["G"])
        d_module.load_state_dict(checkpoint["D"])
        self.G_ema.load_state_dict(checkpoint["G_ema"])
        self.opt_G.load_state_dict(checkpoint["opt_G"])
        self.opt_D.load_state_dict(checkpoint["opt_D"])
        self.state = checkpoint["state"]
        
        console.print(f"[green]Loaded checkpoint from kimg {self.state.cur_kimg:.1f}[/green]")

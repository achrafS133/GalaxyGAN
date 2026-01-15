"""GalaxyGAN configuration management using Pydantic Settings."""

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class DataConfig(BaseSettings):
    """Data pipeline configuration."""
    
    model_config = SettingsConfigDict(env_prefix="DATA_")
    
    raw_dir: Path = Field(default=Path("data/raw"), description="Raw data directory")
    processed_dir: Path = Field(default=Path("data/processed"), description="Processed data")
    resolution: int = Field(default=256, description="Target image resolution")
    
    # Galaxy Zoo settings
    galaxy_zoo_url: str = Field(
        default="https://zenodo.org/record/4573248/files/",
        description="Galaxy Zoo DESI base URL"
    )
    min_quality_score: float = Field(default=0.7, description="Minimum quality threshold")
    
    # Augmentation
    random_flip: bool = Field(default=True)
    random_rotation: bool = Field(default=True)
    color_jitter: float = Field(default=0.1)


class ModelConfig(BaseSettings):
    """StyleGAN3 model configuration."""
    
    model_config = SettingsConfigDict(env_prefix="MODEL_")
    
    architecture: Literal["stylegan3-t", "stylegan3-r"] = Field(
        default="stylegan3-t", 
        description="StyleGAN3 variant (t=translation, r=rotation equivariant)"
    )
    resolution: int = Field(default=256, description="Output resolution")
    z_dim: int = Field(default=512, description="Latent vector dimension")
    w_dim: int = Field(default=512, description="Intermediate latent dimension")
    c_dim: int = Field(default=0, description="Conditioning dimension (0=unconditional)")
    mapping_layers: int = Field(default=8, description="Mapping network depth")
    
    # Discriminator
    d_epilogue_mbstd_group_size: int = Field(default=4)


class TrainingConfig(BaseSettings):
    """Training hyperparameters."""
    
    model_config = SettingsConfigDict(env_prefix="TRAIN_")
    
    batch_size: int = Field(default=32, description="Batch size per GPU")
    total_kimg: int = Field(default=25000, description="Total training images (thousands)")
    
    # Optimizer
    g_lr: float = Field(default=0.0025, description="Generator learning rate")
    d_lr: float = Field(default=0.002, description="Discriminator learning rate")
    g_beta1: float = Field(default=0.0)
    g_beta2: float = Field(default=0.99)
    d_beta1: float = Field(default=0.0)
    d_beta2: float = Field(default=0.99)
    
    # Regularization
    r1_gamma: float = Field(default=8.2, description="R1 gradient penalty weight")
    
    # Augmentation
    augment_p: float = Field(default=0.0, description="Initial augment probability")
    ada_target: float = Field(default=0.6, description="ADA target for augment_p")
    
    # Checkpointing
    checkpoint_interval: int = Field(default=5000, description="Save every N kimg")
    eval_interval: int = Field(default=2500, description="Evaluate every N kimg")
    
    # Mixed precision
    use_amp: bool = Field(default=True, description="Use automatic mixed precision")
    
    # EMA
    ema_kimg: float = Field(default=10.0, description="EMA half-life in kimg")
    ema_rampup: float = Field(default=0.05, description="EMA rampup ratio")


class ExperimentConfig(BaseSettings):
    """Experiment tracking configuration."""
    
    model_config = SettingsConfigDict(env_prefix="", env_file=".env", extra="ignore")
    
    # MLflow
    mlflow_tracking_uri: str = Field(default="http://localhost:5000")
    mlflow_experiment_name: str = Field(default="galaxygan-training")
    
    # Weights & Biases
    wandb_api_key: str | None = Field(default=None)
    wandb_project: str = Field(default="galaxygan")
    wandb_entity: str | None = Field(default=None)
    
    # Output
    output_dir: Path = Field(default=Path("outputs"))
    run_name: str | None = Field(default=None, description="Experiment run name")


class ServingConfig(BaseSettings):
    """Model serving configuration."""
    
    model_config = SettingsConfigDict(env_prefix="SERVING_")
    
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000)
    
    model_path: Path | None = Field(default=None, description="Path to model checkpoint")
    max_batch_size: int = Field(default=16)
    
    # Triton
    triton_url: str = Field(default="localhost:8001")
    model_name: str = Field(default="galaxygan_generator")


class Config(BaseSettings):
    """Root configuration aggregating all sub-configs."""
    
    data: DataConfig = Field(default_factory=DataConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    experiment: ExperimentConfig = Field(default_factory=ExperimentConfig)
    serving: ServingConfig = Field(default_factory=ServingConfig)
    
    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        """Load configuration from YAML file."""
        import yaml
        
        with open(path) as f:
            data = yaml.safe_load(f)
        
        return cls(**data)
    
    def to_yaml(self, path: str | Path) -> None:
        """Save configuration to YAML file."""
        import yaml
        
        with open(path, "w") as f:
            yaml.dump(self.model_dump(), f, default_flow_style=False)

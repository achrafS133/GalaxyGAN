"""Dagster resources for data pipeline configuration."""

from pathlib import Path
from typing import Optional

import dagster as dg
from pydantic import Field


class DataPipelineResources(dg.ConfigurableResource):
    """Configuration resource for data pipeline."""
    
    raw_data_dir: str = Field(
        default="data/raw",
        description="Directory for raw downloaded data",
    )
    processed_data_dir: str = Field(
        default="data/processed",
        description="Directory for processed training data",
    )
    target_resolution: int = Field(
        default=256,
        description="Target image resolution for training",
    )
    min_quality_score: float = Field(
        default=0.7,
        description="Minimum morphology confidence score",
    )
    max_download_workers: int = Field(
        default=8,
        description="Maximum parallel download workers",
    )
    galaxy_zoo_base_url: str = Field(
        default="https://data.galaxyzoo.org",
        description="Base URL for Galaxy Zoo data",
    )
    
    def get_raw_path(self, subdir: Optional[str] = None) -> Path:
        """Get path within raw data directory."""
        path = Path(self.raw_data_dir)
        if subdir:
            path = path / subdir
        path.mkdir(parents=True, exist_ok=True)
        return path
    
    def get_processed_path(self, subdir: Optional[str] = None) -> Path:
        """Get path within processed data directory."""
        path = Path(self.processed_data_dir)
        if subdir:
            path = path / subdir
        path.mkdir(parents=True, exist_ok=True)
        return path


class MLflowResource(dg.ConfigurableResource):
    """MLflow tracking resource."""
    
    tracking_uri: str = Field(
        default="http://localhost:5000",
        description="MLflow tracking server URI",
    )
    experiment_name: str = Field(
        default="galaxygan-data-pipeline",
        description="MLflow experiment name",
    )
    
    def log_dataset_info(
        self,
        run_name: str,
        dataset_path: str,
        num_samples: int,
        resolution: int,
    ) -> str:
        """Log dataset information to MLflow."""
        import mlflow
        
        mlflow.set_tracking_uri(self.tracking_uri)
        mlflow.set_experiment(self.experiment_name)
        
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params({
                "dataset_path": dataset_path,
                "num_samples": num_samples,
                "resolution": resolution,
            })
            return run.info.run_id

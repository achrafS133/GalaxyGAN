"""Evaluation metrics for GAN quality assessment.

Implements:
- FID (Fréchet Inception Distance)
- KID (Kernel Inception Distance)
- Precision and Recall
"""

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm


def compute_fid(
    real_features: np.ndarray,
    fake_features: np.ndarray,
) -> float:
    """Compute Fréchet Inception Distance.
    
    FID measures the distance between the real and generated image
    distributions in feature space (typically Inception-v3).
    
    Args:
        real_features: Features from real images (N, D)
        fake_features: Features from generated images (N, D)
        
    Returns:
        FID score (lower is better)
    """
    # Compute statistics
    mu_real = np.mean(real_features, axis=0)
    mu_fake = np.mean(fake_features, axis=0)
    sigma_real = np.cov(real_features, rowvar=False)
    sigma_fake = np.cov(fake_features, rowvar=False)
    
    # Compute FID
    diff = mu_real - mu_fake
    
    # Matrix square root
    from scipy import linalg
    covmean, _ = linalg.sqrtm(sigma_real @ sigma_fake, disp=False)
    
    # Handle numerical issues
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    
    fid = diff @ diff + np.trace(sigma_real + sigma_fake - 2 * covmean)
    
    return float(fid)


def compute_kid(
    real_features: np.ndarray,
    fake_features: np.ndarray,
    num_subsets: int = 100,
    subset_size: int = 1000,
) -> Tuple[float, float]:
    """Compute Kernel Inception Distance.
    
    KID is an unbiased alternative to FID that doesn't require
    Gaussian assumptions.
    
    Args:
        real_features: Features from real images
        fake_features: Features from generated images
        num_subsets: Number of subsets for estimation
        subset_size: Size of each subset
        
    Returns:
        Tuple of (KID mean, KID std)
    """
    n = min(len(real_features), len(fake_features))
    subset_size = min(subset_size, n)
    
    kids = []
    
    for _ in range(num_subsets):
        # Random subsets
        idx_real = np.random.choice(len(real_features), subset_size, replace=False)
        idx_fake = np.random.choice(len(fake_features), subset_size, replace=False)
        
        real_subset = real_features[idx_real]
        fake_subset = fake_features[idx_fake]
        
        # Polynomial kernel k(x, y) = (x·y / d + 1)^3
        d = real_features.shape[1]
        
        def kernel(x, y):
            return ((x @ y.T) / d + 1) ** 3
        
        k_rr = kernel(real_subset, real_subset)
        k_ff = kernel(fake_subset, fake_subset)
        k_rf = kernel(real_subset, fake_subset)
        
        # Unbiased estimator
        m = subset_size
        kid = (
            (k_rr.sum() - np.diag(k_rr).sum()) / (m * (m - 1))
            + (k_ff.sum() - np.diag(k_ff).sum()) / (m * (m - 1))
            - 2 * k_rf.mean()
        )
        
        kids.append(kid)
    
    return float(np.mean(kids)), float(np.std(kids))


class InceptionV3Features(nn.Module):
    """Inception-v3 feature extractor for FID/KID computation."""
    
    def __init__(self, resize: bool = True, normalize: bool = True) -> None:
        super().__init__()
        
        from torchvision.models import inception_v3, Inception_V3_Weights
        
        self.resize = resize
        self.normalize = normalize
        
        # Load pretrained Inception-v3
        inception = inception_v3(weights=Inception_V3_Weights.DEFAULT)
        
        # Extract features before final FC
        self.blocks = nn.Sequential(
            inception.Conv2d_1a_3x3,
            inception.Conv2d_2a_3x3,
            inception.Conv2d_2b_3x3,
            nn.MaxPool2d(3, 2),
            inception.Conv2d_3b_1x1,
            inception.Conv2d_4a_3x3,
            nn.MaxPool2d(3, 2),
            inception.Mixed_5b,
            inception.Mixed_5c,
            inception.Mixed_5d,
            inception.Mixed_6a,
            inception.Mixed_6b,
            inception.Mixed_6c,
            inception.Mixed_6d,
            inception.Mixed_6e,
            inception.Mixed_7a,
            inception.Mixed_7b,
            inception.Mixed_7c,
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features from images.
        
        Args:
            x: Images in [0, 1] range (B, 3, H, W)
            
        Returns:
            Features (B, 2048)
        """
        # Resize to 299x299
        if self.resize:
            x = torch.nn.functional.interpolate(
                x, size=(299, 299), mode="bilinear", align_corners=False
            )
        
        # Normalize to ImageNet stats
        if self.normalize:
            mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
            x = (x - mean) / std
        
        features = self.blocks(x)
        return features.view(features.size(0), -1)


@torch.no_grad()
def extract_features(
    data_loader: DataLoader,
    feature_extractor: nn.Module,
    device: str = "cuda",
    max_samples: Optional[int] = None,
) -> np.ndarray:
    """Extract features from a dataset.
    
    Args:
        data_loader: DataLoader for images
        feature_extractor: Feature extraction model
        device: Computation device
        max_samples: Maximum samples to process
        
    Returns:
        Features array (N, D)
    """
    feature_extractor = feature_extractor.to(device)
    feature_extractor.eval()
    
    all_features = []
    total_samples = 0
    
    for batch in tqdm(data_loader, desc="Extracting features"):
        if isinstance(batch, dict):
            images = batch["image"]
        else:
            images = batch[0]
        
        # Convert from [-1, 1] to [0, 1]
        images = (images + 1) / 2
        images = images.to(device)
        
        features = feature_extractor(images)
        all_features.append(features.cpu().numpy())
        
        total_samples += images.size(0)
        if max_samples and total_samples >= max_samples:
            break
    
    return np.concatenate(all_features, axis=0)[:max_samples]


@torch.no_grad()
def extract_generator_features(
    generator: nn.Module,
    feature_extractor: nn.Module,
    num_samples: int = 50000,
    batch_size: int = 64,
    device: str = "cuda",
    truncation_psi: float = 1.0,
) -> np.ndarray:
    """Extract features from generated images.
    
    Args:
        generator: Generator model
        feature_extractor: Feature extraction model
        num_samples: Number of samples to generate
        batch_size: Generation batch size
        device: Computation device
        truncation_psi: Truncation parameter
        
    Returns:
        Features array (N, D)
    """
    generator = generator.to(device)
    generator.eval()
    feature_extractor = feature_extractor.to(device)
    feature_extractor.eval()
    
    all_features = []
    
    for _ in tqdm(range(0, num_samples, batch_size), desc="Generating samples"):
        current_batch = min(batch_size, num_samples - len(all_features) * batch_size)
        
        # Generate
        z = torch.randn(current_batch, generator.z_dim, device=device)
        images = generator(z, truncation_psi=truncation_psi)
        
        # Convert from [-1, 1] to [0, 1]
        images = (images + 1) / 2
        
        # Extract features
        features = feature_extractor(images)
        all_features.append(features.cpu().numpy())
    
    return np.concatenate(all_features, axis=0)[:num_samples]


def evaluate_generator(
    generator: nn.Module,
    real_data_path: str | Path,
    num_samples: int = 50000,
    batch_size: int = 64,
    device: str = "cuda",
) -> Dict[str, float]:
    """Comprehensive evaluation of generator quality.
    
    Args:
        generator: Trained generator model
        real_data_path: Path to real dataset
        num_samples: Number of samples for evaluation
        batch_size: Batch size
        device: Computation device
        
    Returns:
        Dictionary of metrics
    """
    from galaxygan.data import GalaxyDataset
    
    # Feature extractor
    feature_extractor = InceptionV3Features()
    
    # Real features
    real_dataset = GalaxyDataset(real_data_path)
    real_loader = DataLoader(real_dataset, batch_size=batch_size, num_workers=4)
    real_features = extract_features(
        real_loader, feature_extractor, device, max_samples=num_samples
    )
    
    # Fake features
    fake_features = extract_generator_features(
        generator, feature_extractor, num_samples, batch_size, device
    )
    
    # Compute metrics
    fid = compute_fid(real_features, fake_features)
    kid_mean, kid_std = compute_kid(real_features, fake_features)
    
    return {
        "fid": fid,
        "kid_mean": kid_mean,
        "kid_std": kid_std,
    }

"""GAN loss functions and regularization.

Implements various loss functions for stable GAN training:
- Non-saturating logistic loss
- Wasserstein loss
- R1 gradient penalty
- Path length regularization
"""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import grad


def generator_loss(
    fake_logits: torch.Tensor,
    loss_type: str = "logistic",
) -> torch.Tensor:
    """Compute generator loss.
    
    Args:
        fake_logits: Discriminator outputs for fake images
        loss_type: Loss function type ('logistic', 'wgan', 'hinge')
        
    Returns:
        Scalar loss tensor
    """
    if loss_type == "logistic":
        # Non-saturating logistic loss
        # Equivalent to -log(sigmoid(fake_logits))
        return F.softplus(-fake_logits).mean()
    
    elif loss_type == "wgan":
        # Wasserstein loss
        return -fake_logits.mean()
    
    elif loss_type == "hinge":
        # Hinge loss
        return -fake_logits.mean()
    
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")


def discriminator_loss(
    real_logits: torch.Tensor,
    fake_logits: torch.Tensor,
    loss_type: str = "logistic",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute discriminator loss.
    
    Args:
        real_logits: Discriminator outputs for real images
        fake_logits: Discriminator outputs for fake images
        loss_type: Loss function type
        
    Returns:
        Tuple of (total_loss, real_loss, fake_loss)
    """
    if loss_type == "logistic":
        # Non-saturating logistic loss
        real_loss = F.softplus(-real_logits).mean()
        fake_loss = F.softplus(fake_logits).mean()
    
    elif loss_type == "wgan":
        # Wasserstein loss
        real_loss = -real_logits.mean()
        fake_loss = fake_logits.mean()
    
    elif loss_type == "hinge":
        # Hinge loss
        real_loss = F.relu(1 - real_logits).mean()
        fake_loss = F.relu(1 + fake_logits).mean()
    
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")
    
    total_loss = real_loss + fake_loss
    
    return total_loss, real_loss, fake_loss


def r1_gradient_penalty(
    real_images: torch.Tensor,
    real_logits: torch.Tensor,
    gamma: float = 10.0,
) -> torch.Tensor:
    """R1 gradient penalty for discriminator regularization.
    
    Penalizes the gradient of the discriminator with respect to real images.
    This stabilizes training by preventing the discriminator from becoming
    too confident.
    
    Reference: Mescheder et al., "Which Training Methods for GANs do actually Converge?"
    
    Args:
        real_images: Real images tensor (requires_grad=True)
        real_logits: Discriminator outputs for real images
        gamma: Regularization strength
        
    Returns:
        Gradient penalty loss
    """
    # Compute gradients
    gradients = grad(
        outputs=real_logits.sum(),
        inputs=real_images,
        create_graph=True,
        retain_graph=True,
    )[0]
    
    # Compute gradient norm
    gradients = gradients.view(gradients.size(0), -1)
    gradient_norm = gradients.norm(2, dim=1)
    
    # R1 penalty
    penalty = gradient_norm.pow(2).mean() * (gamma / 2)
    
    return penalty


def path_length_regularization(
    fake_images: torch.Tensor,
    w: torch.Tensor,
    mean_path_length: torch.Tensor,
    decay: float = 0.01,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Path length regularization for generator.
    
    Encourages a fixed-size step in W to result in a fixed-size
    change in the output image.
    
    Reference: Karras et al., "Analyzing and Improving the Image Quality of StyleGAN"
    
    Args:
        fake_images: Generated images
        w: Intermediate latent codes
        mean_path_length: Running mean of path lengths
        decay: EMA decay for mean path length
        
    Returns:
        Tuple of (loss, path_length, updated_mean_path_length)
    """
    # Compute gradients of images w.r.t. w
    noise = torch.randn_like(fake_images) / (fake_images.size(2) * fake_images.size(3)) ** 0.5
    
    gradients = grad(
        outputs=(fake_images * noise).sum(),
        inputs=w,
        create_graph=True,
        retain_graph=True,
    )[0]
    
    # Compute path lengths
    path_lengths = torch.sqrt(gradients.pow(2).sum(dim=2).mean(dim=1))
    
    # Update mean with EMA
    mean_path_length_new = mean_path_length + decay * (path_lengths.mean() - mean_path_length)
    
    # Path length penalty
    path_penalty = (path_lengths - mean_path_length_new).pow(2).mean()
    
    return path_penalty, path_lengths.mean(), mean_path_length_new.detach()


def diversity_loss(
    features: torch.Tensor,
    epsilon: float = 1e-8,
) -> torch.Tensor:
    """Diversity regularization to prevent mode collapse.
    
    Encourages generated samples to be diverse by maximizing
    the distance between feature representations.
    
    Args:
        features: Feature representations (batch, feature_dim)
        epsilon: Small constant for numerical stability
        
    Returns:
        Negative diversity loss (minimize to maximize diversity)
    """
    batch_size = features.size(0)
    
    # Compute pairwise distances
    features_norm = features / (features.norm(dim=1, keepdim=True) + epsilon)
    similarity = torch.mm(features_norm, features_norm.t())
    
    # Exclude diagonal (self-similarity)
    mask = 1 - torch.eye(batch_size, device=features.device)
    similarity = similarity * mask
    
    # Minimize mean similarity (maximize diversity)
    return similarity.sum() / (batch_size * (batch_size - 1))


class GANLoss(nn.Module):
    """Unified GAN loss module.
    
    Provides a clean interface for different GAN loss functions.
    """
    
    def __init__(
        self,
        loss_type: str = "logistic",
        r1_gamma: float = 10.0,
        pl_weight: float = 2.0,
    ) -> None:
        super().__init__()
        
        self.loss_type = loss_type
        self.r1_gamma = r1_gamma
        self.pl_weight = pl_weight
        
        # Register buffer for path length mean
        self.register_buffer("mean_path_length", torch.zeros(1))
    
    def g_loss(self, fake_logits: torch.Tensor) -> torch.Tensor:
        """Generator loss."""
        return generator_loss(fake_logits, self.loss_type)
    
    def d_loss(
        self,
        real_logits: torch.Tensor,
        fake_logits: torch.Tensor,
    ) -> Tuple[torch.Tensor, dict]:
        """Discriminator loss with metrics."""
        total, real, fake = discriminator_loss(real_logits, fake_logits, self.loss_type)
        
        metrics = {
            "d_loss": total.item(),
            "d_loss_real": real.item(),
            "d_loss_fake": fake.item(),
        }
        
        return total, metrics
    
    def r1_penalty(
        self,
        real_images: torch.Tensor,
        real_logits: torch.Tensor,
    ) -> torch.Tensor:
        """R1 gradient penalty."""
        return r1_gradient_penalty(real_images, real_logits, self.r1_gamma)
    
    def pl_penalty(
        self,
        fake_images: torch.Tensor,
        w: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Path length penalty."""
        pl_loss, pl_mean, self.mean_path_length = path_length_regularization(
            fake_images, w, self.mean_path_length
        )
        return pl_loss * self.pl_weight, pl_mean

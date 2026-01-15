"""Image augmentation transforms for galaxy images."""

from typing import Callable, List

import torch
from torchvision import transforms


def get_transforms(
    resolution: int = 256,
    random_flip: bool = True,
    random_rotation: bool = True,
    color_jitter: float = 0.0,
    training: bool = True,
) -> Callable:
    """Get image transforms for training/inference.
    
    Args:
        resolution: Target image size
        random_flip: Enable horizontal/vertical flipping
        random_rotation: Enable random 90-degree rotations
        color_jitter: Color jitter intensity (0 = disabled)
        training: Whether transforms are for training
        
    Returns:
        Composed transform function
    """
    transform_list: List[Callable] = []
    
    # Resize to target resolution
    transform_list.append(transforms.Resize(resolution, antialias=True))
    transform_list.append(transforms.CenterCrop(resolution))
    
    if training:
        # Random horizontal flip (galaxies are often symmetric)
        if random_flip:
            transform_list.append(transforms.RandomHorizontalFlip(p=0.5))
            transform_list.append(transforms.RandomVerticalFlip(p=0.5))
        
        # Random 90-degree rotations
        if random_rotation:
            transform_list.append(RandomRotation90())
        
        # Color jitter (subtle for astronomical images)
        if color_jitter > 0:
            transform_list.append(
                transforms.ColorJitter(
                    brightness=color_jitter,
                    contrast=color_jitter,
                    saturation=color_jitter * 0.5,
                    hue=color_jitter * 0.1,
                )
            )
    
    return transforms.Compose(transform_list)


class RandomRotation90:
    """Random 90-degree rotation augmentation.
    
    Rotates image by 0, 90, 180, or 270 degrees with equal probability.
    Suitable for galaxy images where orientation is arbitrary.
    """
    
    def __call__(self, x):
        """Apply random 90-degree rotation."""
        k = torch.randint(0, 4, (1,)).item()
        if k == 0:
            return x
        elif k == 1:
            return x.transpose(-1, -2).flip(-1)  # 90 degrees
        elif k == 2:
            return x.flip(-1).flip(-2)  # 180 degrees
        else:
            return x.transpose(-1, -2).flip(-2)  # 270 degrees


class AdaptiveAugmentation:
    """Adaptive Discriminator Augmentation (ADA).
    
    Dynamically adjusts augmentation probability based on
    discriminator overfitting heuristic.
    
    Reference: Karras et al., "Training Generative Adversarial Networks 
    with Limited Data" (2020)
    """
    
    def __init__(
        self,
        initial_p: float = 0.0,
        target: float = 0.6,
        speed: float = 0.05,
        resolution: int = 256,
    ) -> None:
        """Initialize ADA.
        
        Args:
            initial_p: Initial augmentation probability
            target: Target discriminator output for real images
            speed: Adjustment speed per 4 minibatches
            resolution: Image resolution for augmentation params
        """
        self.p = initial_p
        self.target = target
        self.speed = speed
        self.resolution = resolution
        
        # Augmentation pipeline (differentiable)
        self._build_augmentations()
    
    def _build_augmentations(self) -> None:
        """Build augmentation layers."""
        # Geometric transforms
        self.xflip = lambda x: torch.where(
            torch.rand(x.size(0), 1, 1, 1, device=x.device) < 0.5,
            x.flip(-1), x
        )
        
        # Color transforms
        self.brightness = lambda x, b: x + b
        self.contrast = lambda x, c: x * c
    
    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        """Apply augmentations with current probability.
        
        Args:
            images: Batch of images (B, C, H, W) in [-1, 1]
            
        Returns:
            Augmented images
        """
        if self.p <= 0:
            return images
        
        batch_size = images.size(0)
        device = images.device
        
        # Determine which samples to augment
        mask = torch.rand(batch_size, 1, 1, 1, device=device) < self.p
        
        # Apply augmentations
        augmented = images.clone()
        
        # Random horizontal flip
        flip_mask = torch.rand(batch_size, 1, 1, 1, device=device) < 0.5
        augmented = torch.where(flip_mask & mask, augmented.flip(-1), augmented)
        
        # Random brightness
        brightness = torch.randn(batch_size, 1, 1, 1, device=device) * 0.2
        augmented = torch.where(mask, augmented + brightness, augmented)
        
        # Random contrast
        contrast = torch.exp(torch.randn(batch_size, 1, 1, 1, device=device) * 0.2)
        augmented = torch.where(mask, augmented * contrast, augmented)
        
        return torch.clamp(augmented, -1, 1)
    
    def update(self, real_logits: torch.Tensor) -> float:
        """Update augmentation probability based on discriminator outputs.
        
        Args:
            real_logits: Discriminator outputs for real images
            
        Returns:
            Updated probability
        """
        # Compute sign of real discriminator outputs
        # If D always says "real" (positive), it's overfitting
        real_signs = torch.sign(real_logits).mean().item()
        
        # Adjust probability
        adjust = (real_signs - self.target) * self.speed
        self.p = max(0.0, min(1.0, self.p + adjust))
        
        return self.p

"""Galaxy image dataset for StyleGAN training."""

from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class GalaxyDataset(Dataset):
    """PyTorch Dataset for galaxy images.
    
    Supports loading preprocessed PNG images for StyleGAN3 training.
    Images are expected to be square and in RGB format.
    
    Attributes:
        root: Path to dataset directory
        resolution: Target image resolution (images will be resized)
        transform: Optional torchvision transforms
    """
    
    def __init__(
        self,
        root: str | Path,
        resolution: int = 256,
        transform: Callable | None = None,
        max_samples: int | None = None,
    ) -> None:
        """Initialize dataset.
        
        Args:
            root: Path to directory containing images
            resolution: Target resolution (square)
            transform: Optional additional transforms
            max_samples: Limit number of samples (for debugging)
        """
        self.root = Path(root)
        self.resolution = resolution
        self.transform = transform
        
        # Collect image paths
        self.image_paths: list[Path] = []
        for ext in ["*.png", "*.jpg", "*.jpeg"]:
            self.image_paths.extend(self.root.glob(f"**/{ext}"))
        
        self.image_paths = sorted(self.image_paths)
        
        if max_samples is not None:
            self.image_paths = self.image_paths[:max_samples]
        
        if len(self.image_paths) == 0:
            raise ValueError(f"No images found in {root}")
    
    def __len__(self) -> int:
        return len(self.image_paths)
    
    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """Load and preprocess a single image.
        
        Returns:
            Dictionary with:
                - 'image': Tensor of shape (C, H, W) in range [-1, 1]
                - 'path': Original file path (for debugging)
        """
        img_path = self.image_paths[idx]
        
        # Load image
        image = Image.open(img_path).convert("RGB")
        
        # Resize to target resolution
        if image.size != (self.resolution, self.resolution):
            image = image.resize(
                (self.resolution, self.resolution), 
                Image.Resampling.LANCZOS
            )
        
        # Apply additional transforms if provided
        if self.transform is not None:
            image = self.transform(image)
        
        # Convert to tensor and normalize to [-1, 1]
        image_array = np.array(image, dtype=np.float32)
        image_tensor = torch.from_numpy(image_array).permute(2, 0, 1)  # HWC -> CHW
        image_tensor = image_tensor / 127.5 - 1.0  # [0, 255] -> [-1, 1]
        
        return {
            "image": image_tensor,
            "path": str(img_path),
        }
    
    def get_label(self, idx: int) -> torch.Tensor:
        """Get conditioning label for sample (for cGAN).
        
        Currently returns empty tensor for unconditional training.
        Override this method for class-conditional generation.
        """
        return torch.zeros(0)


class InfiniteDataLoader:
    """Wrapper for infinite iteration over dataset.
    
    Used for GAN training where we iterate by number of images
    rather than epochs.
    """
    
    def __init__(
        self,
        dataset: Dataset,
        batch_size: int = 32,
        num_workers: int = 4,
        pin_memory: bool = True,
        shuffle: bool = True,
    ) -> None:
        self.dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=True,
            persistent_workers=num_workers > 0,
        )
        self._iterator = iter(self.dataloader)
    
    def __iter__(self):
        return self
    
    def __next__(self) -> dict[str, torch.Tensor]:
        try:
            batch = next(self._iterator)
        except StopIteration:
            self._iterator = iter(self.dataloader)
            batch = next(self._iterator)
        return batch

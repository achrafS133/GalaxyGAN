"""StyleGAN3 Generator implementation.

This module implements a simplified but functional StyleGAN3 generator
for galaxy image synthesis. The architecture follows the alias-free
design from Karras et al., 2021.

Reference: https://github.com/NVlabs/stylegan3
"""

import math
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class MappingNetwork(nn.Module):
    """Mapping network that transforms latent z to intermediate w.
    
    Maps random latent codes from Z space to a learned intermediate
    latent space W, which provides better disentanglement.
    
    Args:
        z_dim: Input latent dimension
        w_dim: Output intermediate latent dimension
        num_layers: Number of mapping layers
        lr_multiplier: Learning rate multiplier for mapping layers
    """
    
    def __init__(
        self,
        z_dim: int = 512,
        w_dim: int = 512,
        num_layers: int = 8,
        lr_multiplier: float = 0.01,
    ) -> None:
        super().__init__()
        
        self.z_dim = z_dim
        self.w_dim = w_dim
        self.num_layers = num_layers
        
        # Build mapping layers
        layers = []
        for i in range(num_layers):
            in_features = z_dim if i == 0 else w_dim
            out_features = w_dim
            
            # Linear layer with equalized learning rate
            layers.append(
                EqualizedLinear(in_features, out_features, lr_multiplier=lr_multiplier)
            )
            layers.append(nn.LeakyReLU(0.2))
        
        self.layers = nn.Sequential(*layers)
    
    def forward(
        self,
        z: torch.Tensor,
        truncation_psi: float = 1.0,
        truncation_cutoff: Optional[int] = None,
    ) -> torch.Tensor:
        """Map z to w with optional truncation.
        
        Args:
            z: Input latent codes (batch, z_dim)
            truncation_psi: Truncation strength (1.0 = no truncation)
            truncation_cutoff: Layer index for truncation cutoff
            
        Returns:
            w: Intermediate latent codes (batch, w_dim)
        """
        # Normalize z
        z = F.normalize(z, dim=1)
        
        # Map to w
        w = self.layers(z)
        
        # Apply truncation if requested
        if truncation_psi < 1.0:
            w_avg = self.get_w_avg()
            w = w_avg + truncation_psi * (w - w_avg)
        
        return w
    
    def get_w_avg(self) -> torch.Tensor:
        """Get average w vector (computed during training)."""
        # In practice, this should be an EMA over training samples
        # For simplicity, return zeros (override with actual EMA)
        return torch.zeros(1, self.w_dim, device=next(self.parameters()).device)


class SynthesisNetwork(nn.Module):
    """Synthesis network that generates images from w.
    
    Converts intermediate latent codes into RGB images through
    a series of progressive resolution blocks.
    
    Args:
        w_dim: Intermediate latent dimension
        img_resolution: Output image resolution
        img_channels: Number of output channels (3 for RGB)
        channel_base: Base channel multiplier
    """
    
    def __init__(
        self,
        w_dim: int = 512,
        img_resolution: int = 256,
        img_channels: int = 3,
        channel_base: int = 16384,
        channel_max: int = 512,
    ) -> None:
        super().__init__()
        
        self.w_dim = w_dim
        self.img_resolution = img_resolution
        self.img_channels = img_channels
        
        # Calculate number of layers
        self.num_layers = int(np.log2(img_resolution)) * 2 - 2
        
        # Channel counts for each resolution
        self.channels = {
            res: min(channel_base // res, channel_max)
            for res in [2**i for i in range(2, int(np.log2(img_resolution)) + 1)]
        }
        
        # Learned constant input
        init_res = 4
        init_channels = self.channels[init_res]
        self.const = nn.Parameter(torch.randn(1, init_channels, init_res, init_res))
        
        # Build synthesis layers
        self.layers = nn.ModuleList()
        self.to_rgb = nn.ModuleList()
        
        in_channels = init_channels
        for res in [2**i for i in range(2, int(np.log2(img_resolution)) + 1)]:
            out_channels = self.channels[res]
            
            # Add synthesis block
            self.layers.append(
                SynthesisBlock(in_channels, out_channels, w_dim, res)
            )
            
            # Add toRGB layer
            self.to_rgb.append(
                ToRGBLayer(out_channels, img_channels, w_dim)
            )
            
            in_channels = out_channels
    
    def forward(
        self,
        w: torch.Tensor,
        noise_mode: str = "random",
    ) -> torch.Tensor:
        """Generate image from w.
        
        Args:
            w: Intermediate latent code (batch, w_dim) or (batch, num_layers, w_dim)
            noise_mode: How to generate noise ('random', 'const', 'none')
            
        Returns:
            Generated images (batch, 3, resolution, resolution)
        """
        batch_size = w.size(0)
        
        # Broadcast w to all layers if needed
        if w.dim() == 2:
            w = w.unsqueeze(1).repeat(1, self.num_layers, 1)
        
        # Start from learned constant
        x = self.const.repeat(batch_size, 1, 1, 1)
        
        # Progressive synthesis
        img = None
        w_idx = 0
        
        for layer, to_rgb in zip(self.layers, self.to_rgb):
            x = layer(x, w[:, w_idx], noise_mode=noise_mode)
            w_idx += 1
            
            # Accumulate RGB
            rgb = to_rgb(x, w[:, w_idx])
            w_idx += 1
            
            if img is None:
                img = rgb
            else:
                img = F.interpolate(img, scale_factor=2, mode="bilinear", align_corners=False)
                img = img + rgb
        
        return img


class SynthesisBlock(nn.Module):
    """Single block in the synthesis network.
    
    Contains upsampling, convolution, and modulation.
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        w_dim: int,
        resolution: int,
    ) -> None:
        super().__init__()
        
        self.resolution = resolution
        
        # Upsample if not first block
        self.upsample = resolution > 4
        
        # Modulated convolution layers
        self.conv1 = ModulatedConv2d(in_channels, out_channels, 3, w_dim, upsample=self.upsample)
        self.conv2 = ModulatedConv2d(out_channels, out_channels, 3, w_dim)
        
        # Noise injection
        self.noise_strength1 = nn.Parameter(torch.zeros(1))
        self.noise_strength2 = nn.Parameter(torch.zeros(1))
        
        self.activation = nn.LeakyReLU(0.2)
    
    def forward(
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        noise_mode: str = "random",
    ) -> torch.Tensor:
        """Forward pass through synthesis block."""
        # First conv with optional upsample
        x = self.conv1(x, w)
        x = x + self._get_noise(x, noise_mode) * self.noise_strength1
        x = self.activation(x)
        
        # Second conv
        x = self.conv2(x, w)
        x = x + self._get_noise(x, noise_mode) * self.noise_strength2
        x = self.activation(x)
        
        return x
    
    def _get_noise(self, x: torch.Tensor, mode: str) -> torch.Tensor:
        """Generate noise tensor."""
        if mode == "none":
            return torch.zeros_like(x[:, :1])
        elif mode == "const":
            return torch.ones_like(x[:, :1])
        else:  # random
            return torch.randn(x.size(0), 1, x.size(2), x.size(3), device=x.device)


class ToRGBLayer(nn.Module):
    """Convert features to RGB."""
    
    def __init__(self, in_channels: int, out_channels: int, w_dim: int) -> None:
        super().__init__()
        self.conv = ModulatedConv2d(in_channels, out_channels, 1, w_dim, demodulate=False)
    
    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return self.conv(x, w)


class ModulatedConv2d(nn.Module):
    """Modulated convolution layer (StyleGAN2/3).
    
    Applies style-based modulation and optional demodulation.
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        w_dim: int,
        upsample: bool = False,
        demodulate: bool = True,
    ) -> None:
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.upsample = upsample
        self.demodulate = demodulate
        self.padding = kernel_size // 2
        
        # Weight and affine transform
        self.weight = nn.Parameter(
            torch.randn(out_channels, in_channels, kernel_size, kernel_size)
        )
        self.affine = nn.Linear(w_dim, in_channels)
        
        # Initialize
        nn.init.kaiming_normal_(self.weight)
        nn.init.ones_(self.affine.weight)
        nn.init.zeros_(self.affine.bias)
    
    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """Apply modulated convolution."""
        batch_size = x.size(0)
        
        # Get modulation from style
        style = self.affine(w)  # (batch, in_channels)
        
        # Modulate weights
        weight = self.weight.unsqueeze(0)  # (1, out, in, k, k)
        weight = weight * style.view(batch_size, 1, -1, 1, 1)  # Modulate
        
        # Demodulate
        if self.demodulate:
            demod = torch.rsqrt(weight.pow(2).sum([2, 3, 4]) + 1e-8)
            weight = weight * demod.view(batch_size, -1, 1, 1, 1)
        
        # Reshape for group convolution
        weight = weight.view(
            batch_size * self.out_channels, self.in_channels, 
            self.kernel_size, self.kernel_size
        )
        x = x.view(1, batch_size * self.in_channels, x.size(2), x.size(3))
        
        # Upsample if needed
        if self.upsample:
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        
        # Grouped convolution
        x = F.conv2d(x, weight, padding=self.padding, groups=batch_size)
        
        # Reshape back
        x = x.view(batch_size, self.out_channels, x.size(2), x.size(3))
        
        return x


class EqualizedLinear(nn.Module):
    """Linear layer with equalized learning rate."""
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        lr_multiplier: float = 1.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        
        self.lr_multiplier = lr_multiplier
        self.weight_scale = lr_multiplier / math.sqrt(in_features)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight * self.weight_scale
        bias = self.bias * self.lr_multiplier if self.bias is not None else None
        return F.linear(x, weight, bias)


class Generator(nn.Module):
    """Complete StyleGAN3 Generator.
    
    Combines mapping network and synthesis network for
    end-to-end image generation from random latents.
    
    Args:
        z_dim: Input latent dimension
        w_dim: Intermediate latent dimension
        img_resolution: Output resolution
        img_channels: Output channels (3 for RGB)
        mapping_layers: Depth of mapping network
    """
    
    def __init__(
        self,
        z_dim: int = 512,
        w_dim: int = 512,
        img_resolution: int = 256,
        img_channels: int = 3,
        mapping_layers: int = 8,
        c_dim: int = 0,
    ) -> None:
        super().__init__()
        
        self.z_dim = z_dim
        self.w_dim = w_dim
        self.img_resolution = img_resolution
        self.img_channels = img_channels
        self.c_dim = c_dim
        
        # Networks
        self.mapping = MappingNetwork(z_dim, w_dim, mapping_layers)
        self.synthesis = SynthesisNetwork(w_dim, img_resolution, img_channels)
        
        # W average for truncation
        self.register_buffer("w_avg", torch.zeros(w_dim))
    
    def forward(
        self,
        z: torch.Tensor,
        c: Optional[torch.Tensor] = None,
        truncation_psi: float = 1.0,
        noise_mode: str = "random",
    ) -> torch.Tensor:
        """Generate images from random latents.
        
        Args:
            z: Random latent codes (batch, z_dim)
            c: Optional conditioning labels (batch, c_dim)
            truncation_psi: Truncation strength (1.0 = no truncation)
            noise_mode: Noise generation mode
            
        Returns:
            Generated images (batch, 3, resolution, resolution) in [-1, 1]
        """
        # Map z to w
        w = self.mapping(z, truncation_psi)
        
        # Synthesize image
        img = self.synthesis(w, noise_mode=noise_mode)
        
        return img
    
    def generate(
        self,
        batch_size: int = 1,
        device: str = "cuda",
        truncation_psi: float = 0.7,
        seed: Optional[int] = None,
    ) -> torch.Tensor:
        """Convenience method for generating random samples.
        
        Args:
            batch_size: Number of images to generate
            device: Target device
            truncation_psi: Truncation strength
            seed: Random seed for reproducibility
            
        Returns:
            Generated images in [0, 1] range
        """
        if seed is not None:
            torch.manual_seed(seed)
        
        z = torch.randn(batch_size, self.z_dim, device=device)
        
        with torch.no_grad():
            images = self(z, truncation_psi=truncation_psi)
        
        # Convert from [-1, 1] to [0, 1]
        images = (images + 1) / 2
        images = torch.clamp(images, 0, 1)
        
        return images

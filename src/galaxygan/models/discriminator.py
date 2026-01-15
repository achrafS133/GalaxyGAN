"""StyleGAN3 Discriminator implementation.

Discriminator for adversarial training of the generator.
Uses residual architecture with progressive growing.
"""

import math
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Discriminator(nn.Module):
    """StyleGAN3 Discriminator.
    
    Progressive discriminator that processes images from high to low resolution.
    Outputs a single logit indicating real/fake probability.
    
    Args:
        img_resolution: Input image resolution
        img_channels: Number of input channels (3 for RGB)
        channel_base: Base channel multiplier
        channel_max: Maximum channels per layer
        c_dim: Conditioning dimension (0 for unconditional)
    """
    
    def __init__(
        self,
        img_resolution: int = 256,
        img_channels: int = 3,
        channel_base: int = 16384,
        channel_max: int = 512,
        c_dim: int = 0,
        mbstd_group_size: int = 4,
    ) -> None:
        super().__init__()
        
        self.img_resolution = img_resolution
        self.img_channels = img_channels
        self.c_dim = c_dim
        self.mbstd_group_size = mbstd_group_size
        
        # Calculate channels for each resolution
        resolutions = [2**i for i in range(int(np.log2(img_resolution)), 1, -1)]
        self.channels = {
            res: min(channel_base // res, channel_max)
            for res in resolutions + [4]
        }
        
        # Initial from_rgb layer
        self.from_rgb = Conv2dLayer(img_channels, self.channels[img_resolution], 1)
        
        # Build discriminator blocks
        self.blocks = nn.ModuleList()
        in_channels = self.channels[img_resolution]
        
        for res in resolutions[:-1]:
            out_channels = self.channels[res // 2]
            self.blocks.append(
                DiscriminatorBlock(in_channels, out_channels, res)
            )
            in_channels = out_channels
        
        # Final layers
        final_channels = self.channels[4]
        
        # Minibatch std
        self.mbstd = MinibatchStdLayer(mbstd_group_size)
        
        # Final conv and dense layers
        self.final_conv = Conv2dLayer(final_channels + 1, final_channels, 3)
        self.final_dense = nn.Linear(final_channels * 4 * 4, final_channels)
        self.output = nn.Linear(final_channels, 1 + c_dim)  # Logit + projection
    
    def forward(
        self,
        img: torch.Tensor,
        c: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Discriminate real/fake images.
        
        Args:
            img: Input images (batch, 3, resolution, resolution) in [-1, 1]
            c: Optional conditioning labels (batch, c_dim)
            
        Returns:
            Logits (batch, 1) where positive = real, negative = fake
        """
        # From RGB
        x = self.from_rgb(img)
        
        # Progressive discrimination
        for block in self.blocks:
            x = block(x)
        
        # Minibatch std
        x = self.mbstd(x)
        
        # Final layers
        x = self.final_conv(x)
        x = F.leaky_relu(x, 0.2)
        
        x = x.view(x.size(0), -1)
        x = self.final_dense(x)
        x = F.leaky_relu(x, 0.2)
        
        out = self.output(x)
        
        # Handle conditioning
        if self.c_dim > 0 and c is not None:
            # Projection discriminator
            logit = out[:, :1]
            projection = (out[:, 1:] * c).sum(dim=1, keepdim=True)
            return logit + projection
        
        return out[:, :1]


class DiscriminatorBlock(nn.Module):
    """Single block in the discriminator.
    
    Residual block with downsampling.
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        resolution: int,
    ) -> None:
        super().__init__()
        
        self.conv1 = Conv2dLayer(in_channels, in_channels, 3)
        self.conv2 = Conv2dLayer(in_channels, out_channels, 3, downsample=True)
        
        # Skip connection with downsampling
        self.skip = Conv2dLayer(in_channels, out_channels, 1, downsample=True, bias=False)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with residual connection."""
        skip = self.skip(x)
        
        x = self.conv1(x)
        x = F.leaky_relu(x, 0.2)
        x = self.conv2(x)
        x = F.leaky_relu(x, 0.2)
        
        # Residual connection
        x = (x + skip) / math.sqrt(2)
        
        return x


class Conv2dLayer(nn.Module):
    """Convolution layer with optional downsampling."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        downsample: bool = False,
        bias: bool = True,
    ) -> None:
        super().__init__()
        
        self.downsample = downsample
        self.padding = kernel_size // 2
        
        # Weight with equalized learning rate
        self.weight = nn.Parameter(
            torch.randn(out_channels, in_channels, kernel_size, kernel_size)
        )
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        
        self.weight_scale = 1 / math.sqrt(in_channels * kernel_size * kernel_size)
        
        nn.init.kaiming_normal_(self.weight)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply convolution with optional downsampling."""
        weight = self.weight * self.weight_scale
        
        # Downsample with blur
        if self.downsample:
            x = F.avg_pool2d(x, 2)
        
        x = F.conv2d(x, weight, self.bias, padding=self.padding)
        
        return x


class MinibatchStdLayer(nn.Module):
    """Minibatch standard deviation layer.
    
    Appends a channel containing the standard deviation
    across the minibatch, encouraging diversity.
    """
    
    def __init__(self, group_size: int = 4, num_channels: int = 1) -> None:
        super().__init__()
        self.group_size = group_size
        self.num_channels = num_channels
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, height, width = x.shape
        
        # Adjust group size if batch is smaller
        group_size = min(self.group_size, batch_size)
        
        # Reshape to groups
        y = x.view(group_size, -1, self.num_channels, channels // self.num_channels, height, width)
        
        # Compute std across group
        y = y.var(dim=0)  # Variance
        y = torch.sqrt(y + 1e-8)  # Std
        y = y.mean(dim=[2, 3, 4], keepdim=True)  # Average over channels and spatial
        y = y.mean(dim=2)  # Average over features
        
        # Broadcast to match input shape
        y = y.repeat(group_size, 1, height, width)
        
        # Concatenate
        return torch.cat([x, y], dim=1)


class ResidualDiscriminator(nn.Module):
    """Alternative residual discriminator architecture.
    
    Simpler architecture useful for lower resolutions or faster training.
    """
    
    def __init__(
        self,
        img_resolution: int = 256,
        img_channels: int = 3,
        base_channels: int = 64,
    ) -> None:
        super().__init__()
        
        num_downsample = int(np.log2(img_resolution)) - 2
        
        layers = [
            nn.Conv2d(img_channels, base_channels, 4, 2, 1),
            nn.LeakyReLU(0.2),
        ]
        
        channels = base_channels
        for i in range(num_downsample - 1):
            next_channels = min(channels * 2, 512)
            layers.extend([
                nn.Conv2d(channels, next_channels, 4, 2, 1),
                nn.BatchNorm2d(next_channels),
                nn.LeakyReLU(0.2),
            ])
            channels = next_channels
        
        layers.extend([
            nn.Conv2d(channels, 1, 4, 1, 0),
        ])
        
        self.model = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor, c: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.model(x).view(-1, 1)

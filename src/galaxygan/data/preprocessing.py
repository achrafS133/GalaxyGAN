"""Image preprocessing utilities for astronomical data."""

from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image


def preprocess_fits(
    fits_path: str | Path,
    output_path: str | Path | None = None,
    resolution: int = 256,
    stretch: str = "asinh",
    clip_percentile: Tuple[float, float] = (1.0, 99.5),
) -> np.ndarray:
    """Preprocess FITS astronomical image to normalized array.
    
    Handles the dynamic range and noise characteristics of telescope images.
    
    Args:
        fits_path: Path to FITS file
        output_path: Optional path to save PNG
        resolution: Target resolution
        stretch: Stretch function ('linear', 'log', 'asinh', 'sqrt')
        clip_percentile: Percentile range for clipping
        
    Returns:
        Normalized uint8 RGB array
    """
    from astropy.io import fits
    from astropy.visualization import (
        AsinhStretch, LinearStretch, LogStretch, SqrtStretch,
        ImageNormalize, MinMaxInterval, AsymmetricPercentileInterval,
    )
    
    # Load FITS data
    with fits.open(fits_path) as hdul:
        # Try to find image data (might be in different extensions)
        data = None
        for hdu in hdul:
            if hdu.data is not None and len(hdu.data.shape) >= 2:
                data = hdu.data
                break
        
        if data is None:
            raise ValueError(f"No image data found in {fits_path}")
    
    # Handle 3D data (multi-band) - take mean or specific bands
    if len(data.shape) == 3:
        if data.shape[0] in [3, 4]:  # RGB(A)
            data = data[:3]  # Take RGB
        else:
            # Assume it's multiple exposures, take mean
            data = np.mean(data, axis=0)
    
    # Select stretch function
    stretch_map = {
        "linear": LinearStretch(),
        "log": LogStretch(),
        "asinh": AsinhStretch(),
        "sqrt": SqrtStretch(),
    }
    stretch_fn = stretch_map.get(stretch, AsinhStretch())
    
    # Normalize with percentile clipping
    interval = AsymmetricPercentileInterval(*clip_percentile)
    norm = ImageNormalize(data, interval=interval, stretch=stretch_fn)
    normalized = norm(data)
    
    # Convert to uint8
    result = (normalized * 255).astype(np.uint8)
    
    # Ensure it's RGB (grayscale -> RGB)
    if len(result.shape) == 2:
        result = np.stack([result] * 3, axis=-1)
    elif result.shape[0] == 3:  # CHW -> HWC
        result = np.transpose(result, (1, 2, 0))
    
    # Resize if needed
    if result.shape[0] != resolution or result.shape[1] != resolution:
        img = Image.fromarray(result)
        img = img.resize((resolution, resolution), Image.Resampling.LANCZOS)
        result = np.array(img)
    
    # Save if output path provided
    if output_path is not None:
        Image.fromarray(result).save(output_path)
    
    return result


def normalize_image(
    image: np.ndarray,
    method: str = "minmax",
) -> np.ndarray:
    """Normalize image array to [0, 1] range.
    
    Args:
        image: Input image array
        method: Normalization method ('minmax', 'zscore', 'percentile')
        
    Returns:
        Normalized array in [0, 1]
    """
    image = image.astype(np.float32)
    
    if method == "minmax":
        min_val = image.min()
        max_val = image.max()
        if max_val - min_val > 0:
            image = (image - min_val) / (max_val - min_val)
        else:
            image = np.zeros_like(image)
            
    elif method == "zscore":
        mean = image.mean()
        std = image.std()
        if std > 0:
            image = (image - mean) / std
            # Clip to reasonable range and rescale
            image = np.clip(image, -3, 3)
            image = (image + 3) / 6
        else:
            image = np.zeros_like(image)
            
    elif method == "percentile":
        p1, p99 = np.percentile(image, [1, 99])
        image = np.clip(image, p1, p99)
        if p99 - p1 > 0:
            image = (image - p1) / (p99 - p1)
        else:
            image = np.zeros_like(image)
    
    return image


def create_rgb_composite(
    r_band: np.ndarray,
    g_band: np.ndarray,
    b_band: np.ndarray,
    stretch: str = "asinh",
    q: float = 10.0,
) -> np.ndarray:
    """Create RGB composite from multi-band astronomical data.
    
    Args:
        r_band: Red channel array
        g_band: Green channel array  
        b_band: Blue channel array
        stretch: Stretch function
        q: Asinh softening parameter
        
    Returns:
        RGB uint8 array
    """
    from astropy.visualization import make_lupton_rgb
    
    # Use Lupton RGB algorithm (designed for astronomical images)
    rgb = make_lupton_rgb(r_band, g_band, b_band, Q=q, stretch=0.5)
    
    return rgb

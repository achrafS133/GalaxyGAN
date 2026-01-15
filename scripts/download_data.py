"""Download Galaxy datasets for GalaxyGAN training.

Supports multiple sources with fallback options.
"""

import os
import sys
import hashlib
from pathlib import Path
from urllib.request import urlretrieve
from urllib.error import URLError

# Try to import optional dependencies
try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False


# Dataset sources with fallbacks
DATASETS = {
    "galaxy10": {
        "description": "Galaxy10 DECaLS - 17,736 galaxy images at 256x256",
        "sources": [
            "https://zenodo.org/records/4539560/files/Galaxy10_DECals.h5",
            "https://huggingface.co/datasets/mwalmsley/galaxy10/resolve/main/Galaxy10_DECals.h5",
        ],
        "filename": "Galaxy10_DECals.h5",
        "size_mb": 269,
    },
    "galaxy_mnist": {
        "description": "Galaxy MNIST - 10,000 galaxy images at 64x64",
        "sources": [
            "https://zenodo.org/records/4573248/files/galaxy_mnist.npz",
        ],
        "filename": "galaxy_mnist.npz",
        "size_mb": 50,
    },
}


class DownloadProgressBar:
    """Progress bar for downloads."""
    
    def __init__(self, total_size: int):
        self.total = total_size
        self.current = 0
        if HAS_TQDM:
            self.pbar = tqdm(total=total_size, unit='B', unit_scale=True)
        else:
            self.pbar = None
    
    def update(self, block_num: int, block_size: int, total_size: int):
        if self.pbar:
            self.pbar.update(block_size)
        else:
            self.current += block_size
            percent = (self.current / total_size) * 100
            sys.stdout.write(f"\rDownloading: {percent:.1f}%")
            sys.stdout.flush()
    
    def close(self):
        if self.pbar:
            self.pbar.close()
        else:
            print()


def download_dataset(dataset_name: str, output_dir: str = "data/raw") -> Path:
    """Download a galaxy dataset.
    
    Args:
        dataset_name: Name of dataset (galaxy10, galaxy_mnist)
        output_dir: Directory to save dataset
        
    Returns:
        Path to downloaded file
    """
    if dataset_name not in DATASETS:
        available = ", ".join(DATASETS.keys())
        raise ValueError(f"Unknown dataset: {dataset_name}. Available: {available}")
    
    info = DATASETS[dataset_name]
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    filepath = output_path / info["filename"]
    
    if filepath.exists():
        print(f"✓ {info['filename']} already exists")
        return filepath
    
    print(f"\nDownloading: {info['description']}")
    print(f"Size: ~{info['size_mb']} MB\n")
    
    for i, url in enumerate(info["sources"]):
        try:
            print(f"Trying source {i+1}/{len(info['sources'])}: {url[:50]}...")
            
            # Create progress callback
            def progress_hook(block_num, block_size, total_size):
                if block_num == 0:
                    progress_hook.pbar = DownloadProgressBar(total_size)
                progress_hook.pbar.update(block_num, block_size, total_size)
            
            urlretrieve(url, filepath, reporthook=progress_hook)
            
            if hasattr(progress_hook, 'pbar'):
                progress_hook.pbar.close()
            
            print(f"\n✓ Downloaded to {filepath}")
            return filepath
            
        except (URLError, Exception) as e:
            print(f"✗ Failed: {e}")
            if filepath.exists():
                filepath.unlink()
            continue
    
    raise RuntimeError(f"All download sources failed for {dataset_name}")


def create_synthetic_dataset(
    output_dir: str = "data/raw",
    num_images: int = 1000,
    resolution: int = 256,
) -> Path:
    """Create synthetic galaxy-like images for testing.
    
    Generates simple spiral/elliptical patterns for pipeline testing.
    
    Args:
        output_dir: Output directory
        num_images: Number of images to generate
        resolution: Image resolution
        
    Returns:
        Path to output directory
    """
    import numpy as np
    from PIL import Image
    
    output_path = Path(output_dir) / "synthetic"
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f"Generating {num_images} synthetic galaxy images...")
    
    for i in range(num_images):
        # Create base image
        img = np.zeros((resolution, resolution, 3), dtype=np.float32)
        
        # Center coordinates
        cx, cy = resolution // 2, resolution // 2
        
        # Random galaxy parameters
        galaxy_type = np.random.choice(["spiral", "elliptical"])
        brightness = np.random.uniform(0.5, 1.0)
        angle = np.random.uniform(0, 2 * np.pi)
        
        # Generate coordinate grid
        y, x = np.ogrid[:resolution, :resolution]
        x = x - cx
        y = y - cy
        
        # Rotate coordinates
        x_rot = x * np.cos(angle) - y * np.sin(angle)
        y_rot = x * np.sin(angle) + y * np.cos(angle)
        
        if galaxy_type == "elliptical":
            # Elliptical galaxy - simple gaussian
            a = np.random.uniform(30, 60)
            b = np.random.uniform(20, 40)
            r = np.sqrt((x_rot / a) ** 2 + (y_rot / b) ** 2)
            intensity = np.exp(-r ** 2) * brightness
            
            # Yellowish color for elliptical
            img[:, :, 0] = intensity * 1.0
            img[:, :, 1] = intensity * 0.9
            img[:, :, 2] = intensity * 0.7
            
        else:
            # Spiral galaxy
            r = np.sqrt(x ** 2 + y ** 2)
            theta = np.arctan2(y, x)
            
            # Spiral arms
            num_arms = np.random.randint(2, 5)
            arm_tightness = np.random.uniform(0.2, 0.5)
            spiral = np.sin(num_arms * theta + r * arm_tightness)
            spiral = (spiral + 1) / 2
            
            # Core
            core = np.exp(-r ** 2 / 400)
            
            # Disk
            disk = np.exp(-r / 50)
            
            # Combine
            intensity = (core + disk * spiral * 0.3) * brightness
            
            # Bluish tint for spirals
            img[:, :, 0] = intensity * 0.8
            img[:, :, 1] = intensity * 0.85
            img[:, :, 2] = intensity * 1.0
        
        # Add noise
        noise = np.random.normal(0, 0.02, img.shape)
        img = np.clip(img + noise, 0, 1)
        
        # Add random stars (background)
        num_stars = np.random.randint(5, 20)
        for _ in range(num_stars):
            sx = np.random.randint(0, resolution)
            sy = np.random.randint(0, resolution)
            star_brightness = np.random.uniform(0.3, 1.0)
            img[sy, sx] = star_brightness
        
        # Convert to uint8
        img_uint8 = (img * 255).astype(np.uint8)
        
        # Save
        pil_img = Image.fromarray(img_uint8)
        pil_img.save(output_path / f"galaxy_{i:05d}.png")
        
        if (i + 1) % 100 == 0:
            print(f"  Generated {i + 1}/{num_images}")
    
    print(f"✓ Created {num_images} synthetic images in {output_path}")
    return output_path


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Download galaxy datasets")
    parser.add_argument(
        "--dataset",
        choices=list(DATASETS.keys()) + ["synthetic"],
        default="synthetic",
        help="Dataset to download",
    )
    parser.add_argument(
        "--output-dir",
        default="data/raw",
        help="Output directory",
    )
    parser.add_argument(
        "--num-synthetic",
        type=int,
        default=1000,
        help="Number of synthetic images to generate",
    )
    
    args = parser.parse_args()
    
    if args.dataset == "synthetic":
        create_synthetic_dataset(args.output_dir, args.num_synthetic)
    else:
        download_dataset(args.dataset, args.output_dir)


if __name__ == "__main__":
    main()

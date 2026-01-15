"""Gradio demo interface for GalaxyGAN.

Interactive web UI for:
- Single image generation
- Batch generation with grid display
- Latent space exploration
- Interpolation visualization
"""

import io
import base64
from typing import Optional, Tuple

import numpy as np
import torch
from PIL import Image

try:
    import gradio as gr
    GRADIO_AVAILABLE = True
except ImportError:
    GRADIO_AVAILABLE = False


def create_demo(generator: torch.nn.Module, device: torch.device) -> "gr.Blocks":
    """Create Gradio demo interface.
    
    Args:
        generator: Loaded generator model
        device: Torch device
        
    Returns:
        Gradio Blocks app
    """
    if not GRADIO_AVAILABLE:
        raise ImportError("Gradio is not installed. Install with: pip install gradio")
    
    latent_dim = 512  # Default, could be from model config
    
    def generate_single(seed: int, truncation: float) -> Tuple[Image.Image, str]:
        """Generate single galaxy image."""
        torch.manual_seed(seed)
        
        with torch.no_grad():
            z = torch.randn(1, latent_dim, device=device)
            img = generator(z, truncation_psi=truncation)
            
            img = (img.clamp(-1, 1) + 1) / 2 * 255
            img = img[0].permute(1, 2, 0).cpu().numpy().astype(np.uint8)
        
        pil_img = Image.fromarray(img)
        info = f"Seed: {seed} | Truncation: {truncation:.2f}"
        
        return pil_img, info
    
    def generate_grid(
        num_images: int,
        truncation: float,
        seed: Optional[int] = None,
    ) -> Tuple[Image.Image, str]:
        """Generate grid of galaxy images."""
        if seed is not None:
            torch.manual_seed(seed)
        
        num_images = min(max(int(num_images), 1), 16)
        
        with torch.no_grad():
            z = torch.randn(num_images, latent_dim, device=device)
            images = generator(z, truncation_psi=truncation)
            
            images = (images.clamp(-1, 1) + 1) / 2 * 255
            images = images.permute(0, 2, 3, 1).cpu().numpy().astype(np.uint8)
        
        # Create grid
        grid_size = int(np.ceil(np.sqrt(num_images)))
        img_size = images.shape[1]
        
        grid = Image.new('RGB', (grid_size * img_size, grid_size * img_size), (0, 0, 0))
        
        for idx, img in enumerate(images):
            pil_img = Image.fromarray(img)
            row = idx // grid_size
            col = idx % grid_size
            grid.paste(pil_img, (col * img_size, row * img_size))
        
        info = f"Generated {num_images} images | Truncation: {truncation:.2f}"
        if seed is not None:
            info += f" | Seed: {seed}"
        
        return grid, info
    
    def interpolate(
        seed1: int,
        seed2: int,
        steps: int,
        truncation: float,
    ) -> Tuple[Image.Image, str]:
        """Generate interpolation between two latents."""
        steps = min(max(int(steps), 2), 20)
        
        with torch.no_grad():
            torch.manual_seed(seed1)
            z1 = torch.randn(1, latent_dim, device=device)
            
            torch.manual_seed(seed2)
            z2 = torch.randn(1, latent_dim, device=device)
            
            images = []
            for i in range(steps):
                alpha = i / (steps - 1)
                z = torch.lerp(z1, z2, alpha)
                img = generator(z, truncation_psi=truncation)
                
                img = (img.clamp(-1, 1) + 1) / 2 * 255
                img = img[0].permute(1, 2, 0).cpu().numpy().astype(np.uint8)
                images.append(Image.fromarray(img))
        
        # Create horizontal strip
        img_size = images[0].size[0]
        strip = Image.new('RGB', (steps * img_size, img_size), (0, 0, 0))
        
        for idx, img in enumerate(images):
            strip.paste(img, (idx * img_size, 0))
        
        info = f"Interpolation: seed {seed1} → seed {seed2} | {steps} steps"
        
        return strip, info
    
    def random_seed() -> int:
        """Generate random seed."""
        return np.random.randint(0, 2**31)
    
    # Build Gradio interface
    with gr.Blocks(
        title="GalaxyGAN Generator",
        theme=gr.themes.Soft(),
    ) as demo:
        gr.Markdown(
            """
            # 🌌 GalaxyGAN Generator
            
            Generate synthetic galaxy images using StyleGAN3 trained on Galaxy Zoo data.
            
            Adjust the **truncation** parameter to control diversity vs. quality:
            - Low truncation (0.3-0.5): Higher quality, less diverse
            - High truncation (0.8-1.0): More diverse, may have artifacts
            """
        )
        
        with gr.Tabs():
            # Tab 1: Single Generation
            with gr.TabItem("Single Image"):
                with gr.Row():
                    with gr.Column(scale=1):
                        seed_input = gr.Number(
                            label="Seed",
                            value=42,
                            precision=0,
                        )
                        random_btn = gr.Button("🎲 Random Seed")
                        truncation_slider = gr.Slider(
                            minimum=0.0,
                            maximum=1.0,
                            value=0.7,
                            step=0.05,
                            label="Truncation (ψ)",
                        )
                        generate_btn = gr.Button("Generate", variant="primary")
                    
                    with gr.Column(scale=2):
                        output_image = gr.Image(label="Generated Galaxy")
                        output_info = gr.Textbox(label="Info", interactive=False)
                
                random_btn.click(fn=random_seed, outputs=seed_input)
                generate_btn.click(
                    fn=generate_single,
                    inputs=[seed_input, truncation_slider],
                    outputs=[output_image, output_info],
                )
            
            # Tab 2: Grid Generation
            with gr.TabItem("Grid View"):
                with gr.Row():
                    with gr.Column(scale=1):
                        num_images_slider = gr.Slider(
                            minimum=1,
                            maximum=16,
                            value=9,
                            step=1,
                            label="Number of Images",
                        )
                        grid_truncation = gr.Slider(
                            minimum=0.0,
                            maximum=1.0,
                            value=0.7,
                            step=0.05,
                            label="Truncation (ψ)",
                        )
                        grid_seed = gr.Number(
                            label="Seed (optional)",
                            value=None,
                            precision=0,
                        )
                        grid_btn = gr.Button("Generate Grid", variant="primary")
                    
                    with gr.Column(scale=2):
                        grid_output = gr.Image(label="Galaxy Grid")
                        grid_info = gr.Textbox(label="Info", interactive=False)
                
                grid_btn.click(
                    fn=generate_grid,
                    inputs=[num_images_slider, grid_truncation, grid_seed],
                    outputs=[grid_output, grid_info],
                )
            
            # Tab 3: Interpolation
            with gr.TabItem("Interpolation"):
                with gr.Row():
                    with gr.Column(scale=1):
                        interp_seed1 = gr.Number(
                            label="Start Seed",
                            value=42,
                            precision=0,
                        )
                        interp_seed2 = gr.Number(
                            label="End Seed",
                            value=123,
                            precision=0,
                        )
                        interp_steps = gr.Slider(
                            minimum=2,
                            maximum=20,
                            value=10,
                            step=1,
                            label="Steps",
                        )
                        interp_truncation = gr.Slider(
                            minimum=0.0,
                            maximum=1.0,
                            value=0.7,
                            step=0.05,
                            label="Truncation (ψ)",
                        )
                        interp_btn = gr.Button("Interpolate", variant="primary")
                    
                    with gr.Column(scale=2):
                        interp_output = gr.Image(label="Interpolation")
                        interp_info = gr.Textbox(label="Info", interactive=False)
                
                interp_btn.click(
                    fn=interpolate,
                    inputs=[interp_seed1, interp_seed2, interp_steps, interp_truncation],
                    outputs=[interp_output, interp_info],
                )
        
        gr.Markdown(
            """
            ---
            ### About
            
            This demo uses a StyleGAN3 generator trained on the Galaxy Zoo dataset.
            
            **Links:**
            - [Galaxy Zoo](https://www.zooniverse.org/projects/zookeeper/galaxy-zoo/)
            - [StyleGAN3 Paper](https://arxiv.org/abs/2106.12423)
            """
        )
    
    return demo


def launch_demo(
    model_path: str,
    device: str = "cuda",
    share: bool = False,
    port: int = 7860,
):
    """Launch Gradio demo server.
    
    Args:
        model_path: Path to generator checkpoint
        device: Device to use
        share: Create public share link
        port: Port to run on
    """
    from galaxygan.models.generator import Generator
    
    # Load model
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    
    generator = Generator(
        z_dim=512,
        w_dim=512,
        img_resolution=256,
        img_channels=3,
    )
    
    if "g_ema" in checkpoint:
        generator.load_state_dict(checkpoint["g_ema"])
    else:
        generator.load_state_dict(checkpoint)
    
    generator = generator.to(device)
    generator.eval()
    
    # Create and launch demo
    demo = create_demo(generator, device)
    demo.launch(
        server_name="0.0.0.0",
        server_port=port,
        share=share,
    )


if __name__ == "__main__":
    import typer
    
    typer.run(launch_demo)

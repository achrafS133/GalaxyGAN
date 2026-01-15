"""Serving module for GalaxyGAN inference."""

from galaxygan.serving.api import app, create_app
from galaxygan.serving.gradio_app import create_demo

__all__ = ["app", "create_app", "create_demo"]

"""GAN model architectures."""

from galaxygan.models.generator import Generator, MappingNetwork, SynthesisNetwork
from galaxygan.models.discriminator import Discriminator
from galaxygan.models.losses import (
    GANLoss,
    generator_loss,
    discriminator_loss,
    r1_gradient_penalty,
    path_length_regularization,
)

__all__ = [
    "Generator",
    "MappingNetwork",
    "SynthesisNetwork",
    "Discriminator",
    "GANLoss",
    "generator_loss",
    "discriminator_loss",
    "r1_gradient_penalty",
    "path_length_regularization",
]

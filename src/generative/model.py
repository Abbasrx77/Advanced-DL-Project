"""Class-conditional GAN for 64x64 EuroSAT images.

Architecture (a DCGAN conditioned on the class, with the two standard conditioning tricks):

- **Generator** ``G(z, y)``: a noise vector ``z`` and a class index ``y`` are mapped to a
  ``(3, 64, 64)`` image in ``[-1, 1]`` (``tanh``), i.e. exactly the range produced by
  ``src/data/transforms.py`` for real images. The image is built from a 4x4 map that is
  upsampled four times (4 -> 8 -> 16 -> 32 -> 64). The class acts in two places: its embedding
  is concatenated to ``z`` at the input, and every normalisation layer is a
  :class:`ConditionalBatchNorm2d` whose scale and shift depend on the class, so the class can
  steer colours and textures at every resolution.
- **Discriminator** ``D(x, y)``: a strided CNN (64 -> 32 -> 16 -> 8 -> 4) with spectral
  normalisation (keeps D smooth, which stabilises GAN training). Conditioning uses the
  *projection* trick (Miyato & Koyama, 2018): ``D(x, y) = psi(h) + <embed(y), h>`` where
  ``h`` is the image feature vector. D therefore answers "is this a *real image of class y*?",
  not only "is this a real image?". A minibatch standard-deviation layer lets D see the
  diversity of the batch, which fights mode collapse (G ignoring the noise ``z``).
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn.utils import spectral_norm

from src.data.classes import NUM_CLASSES

# Default hyperparameters, overridden by the ``generative`` section of the config.
DEFAULTS: dict[str, Any] = {
    "z_dim": 128,
    "g_channels": 32,
    "d_channels": 32,
}


class ConditionalBatchNorm2d(nn.Module):
    """BatchNorm whose affine parameters (gamma, beta) are learned per class.

    Args:
        num_features: Number of channels.
        num_classes: Number of classes.
    """

    def __init__(self, num_features: int, num_classes: int) -> None:
        super().__init__()
        self.bn = nn.BatchNorm2d(num_features, affine=False)
        self.gamma = nn.Embedding(num_classes, num_features)
        self.beta = nn.Embedding(num_classes, num_features)
        nn.init.ones_(self.gamma.weight)  # start as a plain BatchNorm (scale 1, shift 0)
        nn.init.zeros_(self.beta.weight)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Normalise ``x`` then apply the scale and shift of class ``y``."""
        out = self.bn(x)
        gamma = self.gamma(y).unsqueeze(-1).unsqueeze(-1)
        beta = self.beta(y).unsqueeze(-1).unsqueeze(-1)
        return gamma * out + beta


class UpBlock(nn.Module):
    """Doubles the resolution: nearest upsampling, 3x3 conv, conditional BN, ReLU.

    Upsampling followed by a convolution avoids the checkerboard artefacts of transposed
    convolutions.
    """

    def __init__(self, in_ch: int, out_ch: int, num_classes: int) -> None:
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn = ConditionalBatchNorm2d(out_ch, num_classes)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Upsample ``x`` (class ``y`` modulates the normalisation)."""
        return self.act(self.bn(self.conv(self.up(x)), y))


class Generator(nn.Module):
    """Class-conditional generator: ``(z, y) -> image (3, 64, 64)`` in ``[-1, 1]``.

    Args:
        z_dim: Size of the noise vector.
        channels: Base width ``c``; the feature maps go 8c (4x4), 4c, 2c, c, c (64x64).
        num_classes: Number of classes.
    """

    def __init__(self, z_dim: int = 128, channels: int = 32, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.z_dim = z_dim
        c = channels
        self.embed = nn.Embedding(num_classes, z_dim)
        self.fc = nn.Linear(2 * z_dim, 8 * c * 4 * 4)
        self.bn0 = ConditionalBatchNorm2d(8 * c, num_classes)
        self.blocks = nn.ModuleList(
            [
                UpBlock(8 * c, 4 * c, num_classes),  # 4 -> 8
                UpBlock(4 * c, 2 * c, num_classes),  # 8 -> 16
                UpBlock(2 * c, c, num_classes),  # 16 -> 32
                UpBlock(c, c, num_classes),  # 32 -> 64
            ]
        )
        self.to_rgb = nn.Conv2d(c, 3, kernel_size=3, padding=1)
        self.c = c

    def forward(self, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Generate one image per ``(z[i], y[i])`` pair."""
        h = self.fc(torch.cat([z, self.embed(y)], dim=1))
        h = h.view(-1, 8 * self.c, 4, 4)
        h = torch.relu(self.bn0(h, y))
        for block in self.blocks:
            h = block(h, y)
        return torch.tanh(self.to_rgb(h))


class MinibatchStdDev(nn.Module):
    """Appends one channel: the feature standard deviation across groups of images.

    Without it, D judges every image alone and cannot notice that all the fakes of a batch are
    the same image (mode collapse). With it, a batch of identical images has an abnormally low
    standard deviation that D learns to spot, which pushes G to produce varied images
    (Karras et al., ProGAN, 2018).

    Args:
        group_size: Number of images per group (the batch size must be a multiple of it, or
            smaller than it).
    """

    def __init__(self, group_size: int = 4) -> None:
        super().__init__()
        self.group_size = group_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, C, H, W) -> (B, C + 1, H, W)``."""
        b, c, h, w = x.shape
        g = min(self.group_size, b)
        if b % g:
            g = 1
        if g == 1:  # a single image: no batch statistics, append zeros
            return torch.cat([x, x.new_zeros(b, 1, h, w)], dim=1)
        groups = x.view(g, -1, c, h, w)  # image i is grouped with i + B/g, i + 2B/g, ...
        std = (groups.var(dim=0, unbiased=False) + 1e-8).sqrt()  # (B/g, C, H, W)
        std = std.mean(dim=(1, 2, 3)).view(-1, 1, 1, 1).repeat(g, 1, h, w)  # (B, 1, H, W)
        return torch.cat([x, std], dim=1)


class Discriminator(nn.Module):
    """Projection discriminator: ``(image, y) -> realism score`` (one scalar per image).

    Args:
        channels: Base width ``c``; the feature maps go c (32x32), 2c, 4c, 8c (4x4).
        num_classes: Number of classes.
    """

    def __init__(self, channels: int = 32, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        c = channels

        def down(in_ch: int, out_ch: int) -> nn.Sequential:
            # 4x4 kernel, stride 2: halves the resolution (DCGAN convention)
            return nn.Sequential(
                spectral_norm(nn.Conv2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1)),
                nn.LeakyReLU(0.2, inplace=True),
            )

        self.features = nn.Sequential(
            down(3, c),  # 64 -> 32
            down(c, 2 * c),  # 32 -> 16
            down(2 * c, 4 * c),  # 16 -> 8
            down(4 * c, 8 * c),  # 8 -> 4
        )
        self.mbstd = MinibatchStdDev()
        self.final = nn.Sequential(
            spectral_norm(nn.Conv2d(8 * c + 1, 8 * c, kernel_size=3, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.linear = spectral_norm(nn.Linear(8 * c, 1))
        self.embed = spectral_norm(nn.Embedding(num_classes, 8 * c))

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Score each image ``x[i]`` as a real image of class ``y[i]``."""
        h = self.final(self.mbstd(self.features(x)))
        h = h.sum(dim=(2, 3))  # global sum pooling -> (B, 8c)
        projection = (self.embed(y) * h).sum(dim=1, keepdim=True)
        return (self.linear(h) + projection).squeeze(1)


def generative_params(config: dict[str, Any]) -> dict[str, Any]:
    """Architecture parameters: defaults overridden by the ``generative`` config section.

    Args:
        config: Full project configuration or its ``generative`` section.
    """
    section = config.get("generative", config)
    return {key: section.get(key, value) for key, value in DEFAULTS.items()}


def build_generative_model(config: dict[str, Any]) -> nn.Module:
    """Build the generator network (the part used at inference time).

    Args:
        config: Full configuration or its ``generative`` section.

    Returns:
        A :class:`Generator` conditioned on the EuroSAT class index.
    """
    params = generative_params(config)
    return Generator(z_dim=params["z_dim"], channels=params["g_channels"])


def build_discriminator(config: dict[str, Any]) -> nn.Module:
    """Build the discriminator (only needed for training).

    Args:
        config: Full configuration or its ``generative`` section.
    """
    return Discriminator(channels=generative_params(config)["d_channels"])

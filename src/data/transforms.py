"""Image preprocessing shared by training, generated images and the app.

Every component must use these functions instead of defining its own preprocessing.

Output convention: a float32 tensor of shape ``(3, image_size, image_size)`` with values in
``[-1, 1]`` (pixel / 255, then ``(x - 0.5) / 0.5``). This range matches a ``tanh`` output
layer, which is what GAN / VAE generators usually end with, so generated tensors and
real-image tensors live in the same space. :func:`tensor_to_pil` is the exact inverse.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from PIL import Image
from torchvision import transforms as T

# One normalisation for the whole project: maps [0, 1] to [-1, 1] on each channel.
MEAN = (0.5, 0.5, 0.5)
STD = (0.5, 0.5, 0.5)


def load_rgb(path: str) -> Image.Image:
    """Open an image file as a PIL RGB image.

    Args:
        path: Path to the image file.

    Returns:
        The image in RGB mode.
    """
    with Image.open(path) as img:
        return img.convert("RGB")  # convert() loads the pixels, so the file can be closed


class RandomRotate90:
    """Rotate a PIL image by a random multiple of 90 degrees.

    Satellite images have no "up": a rotated field is still a field, and 90 degree rotations
    add no interpolation artefacts (unlike arbitrary angles).
    """

    def __call__(self, image: Image.Image) -> Image.Image:
        """Return the image rotated by 0, 90, 180 or 270 degrees."""
        # torch.randint (not Python's random) so that torch.manual_seed makes training reproducible
        return image.rotate(90 * int(torch.randint(0, 4, (1,)).item()))

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}()"


def _base_steps(image_size: int) -> list[Callable]:
    """Steps common to training and evaluation: size check, tensor conversion, normalisation."""
    return [
        # EuroSAT is already 64x64, so this is a no-op there. It only matters for images
        # coming from elsewhere (e.g. an upload in the app).
        T.Resize((image_size, image_size), interpolation=T.InterpolationMode.BILINEAR),
        T.ToTensor(),  # PIL uint8 [0, 255] -> float32 [0, 1], layout (C, H, W)
        T.Normalize(MEAN, STD),
    ]


def resize_image(image: Image.Image, image_size: int) -> Image.Image:
    """Resize a PIL image to ``image_size`` x ``image_size`` (no-op if it already has that size).

    For components that work on PIL images rather than tensors (e.g. the scikit-image baseline),
    so that they resize exactly like the tensor transforms do.
    """
    return T.Resize((image_size, image_size), interpolation=T.InterpolationMode.BILINEAR)(image)


def get_train_transform(image_size: int) -> Callable[[Image.Image], torch.Tensor]:
    """Return the training transform (random flips and 90 degree rotations, then the base steps).

    Args:
        image_size: Target side length in pixels (``image_size`` in the config).

    Returns:
        A callable mapping a PIL RGB image to a model input tensor.
    """
    augmentations = [
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        RandomRotate90(),
    ]
    return T.Compose([*augmentations, *_base_steps(image_size)])


def get_eval_transform(image_size: int) -> Callable[[Image.Image], torch.Tensor]:
    """Return the deterministic transform used for evaluation, generation checks and the app.

    Args:
        image_size: Target side length in pixels (``image_size`` in the config).

    Returns:
        A callable mapping a PIL RGB image to a model input tensor.
    """
    return T.Compose(_base_steps(image_size))


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """Convert a model output tensor back to a PIL RGB image (inverse of normalisation).

    Values outside ``[-1, 1]`` (e.g. from a generator) are clipped.

    Args:
        tensor: Image tensor of shape ``(3, H, W)``.

    Returns:
        The corresponding PIL RGB image.
    """
    mean = torch.tensor(MEAN, dtype=tensor.dtype, device=tensor.device).view(3, 1, 1)
    std = torch.tensor(STD, dtype=tensor.dtype, device=tensor.device).view(3, 1, 1)
    pixels = (tensor.detach() * std + mean).clamp(0.0, 1.0)
    return T.ToPILImage()(pixels.cpu())

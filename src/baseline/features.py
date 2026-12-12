"""Hand-crafted feature extraction (scikit-image).

Three groups of descriptors, chosen from what the EDA showed (see ``notebooks/01_eda.ipynb``):

- ``color``: RGB histograms + mean/std in RGB and HSV. Separates dark/smooth classes (Forest,
  SeaLake) from bright ones (Industrial, crops).
- ``texture``: uniform LBP histogram + contrast and edge density. Tells smooth surfaces from
  busy ones (Forest vs Residential).
- ``hog``: histogram of oriented gradients. Captures the structure (roads, building blocks,
  field borders) that colour cannot see.

The groups used are listed in ``baseline.features.groups`` in the config, which makes
ablations (colour only, colour + texture, ...) a one-line change.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from joblib import Parallel, delayed
from PIL import Image
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import hog, local_binary_pattern
from skimage.filters import sobel

from src.data.transforms import resize_image

ALL_GROUPS = ("color", "texture", "hog")


def feature_config(config: dict[str, Any]) -> dict[str, Any]:
    """Build the dictionary expected by the extraction functions from the project config.

    It merges ``baseline.features`` with the global ``image_size`` and ``baseline.n_jobs``.
    """
    return {
        **config["baseline"]["features"],
        "image_size": config["image_size"],
        "n_jobs": config["baseline"].get("n_jobs", 1),
    }


def _color_features(rgb: np.ndarray, bins: int) -> np.ndarray:
    """Histogram of each RGB channel (normalised to sum to 1) + mean/std in RGB and HSV."""
    hists = [np.histogram(rgb[..., c], bins=bins, range=(0, 256))[0] for c in range(3)]
    hists = np.concatenate(hists) / (rgb.shape[0] * rgb.shape[1])

    rgb01 = rgb / 255.0
    hsv = rgb2hsv(rgb01)
    stats = [
        rgb01.mean(axis=(0, 1)),
        rgb01.std(axis=(0, 1)),
        hsv.mean(axis=(0, 1)),
        hsv.std(axis=(0, 1)),
    ]
    return np.concatenate([hists, *stats])


def _texture_features(gray: np.ndarray, points: int, radius: int) -> np.ndarray:
    """Uniform LBP histogram (``points + 2`` bins) + grey contrast + edge density."""
    lbp = local_binary_pattern((gray * 255).astype(np.uint8), points, radius, method="uniform")
    # "uniform" LBP gives integer codes in [0, points + 1]
    lbp_hist = np.bincount(lbp.astype(int).ravel(), minlength=points + 2) / lbp.size
    edges = sobel(gray)
    return np.concatenate([lbp_hist, [gray.std(), edges.mean(), edges.std()]])


def _hog_features(gray: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """HOG descriptor of the grey image."""
    cells = cfg["hog_pixels_per_cell"]
    block = cfg["hog_cells_per_block"]
    return hog(
        gray,
        orientations=cfg["hog_orientations"],
        pixels_per_cell=(cells, cells),
        cells_per_block=(block, block),
        feature_vector=True,
    )


def extract_features(image: Image.Image, config: dict[str, Any]) -> np.ndarray:
    """Compute the feature vector of one image.

    Args:
        image: PIL RGB image.
        config: ``baseline.features`` part of the config (``groups`` and the parameters of
            each group).

    Returns:
        1-D feature vector (float64). Same length for every image for a given config.
    """
    image = resize_image(image.convert("RGB"), config.get("image_size", 64))
    rgb = np.asarray(image, dtype=np.float64)  # (H, W, 3), values in [0, 255]
    gray = rgb2gray(rgb / 255.0)  # (H, W), values in [0, 1]

    parts = []
    for group in config["groups"]:
        if group == "color":
            parts.append(_color_features(rgb, config["color_bins"]))
        elif group == "texture":
            parts.append(_texture_features(gray, config["lbp_points"], config["lbp_radius"]))
        elif group == "hog":
            parts.append(_hog_features(gray, config))
        else:
            raise ValueError(f"Unknown feature group {group!r}, expected one of {ALL_GROUPS}")
    return np.concatenate(parts)


def extract_features_batch(images: list[Image.Image], config: dict[str, Any]) -> np.ndarray:
    """Compute features for a list of images.

    Args:
        images: PIL RGB images.
        config: ``baseline.features`` part of the config. An optional ``n_jobs`` key (number of
            worker processes, ``-1`` = all cores, default ``1``) parallelises the loop.

    Returns:
        Feature matrix of shape ``(n_images, n_features)``.
    """
    n_jobs = config.get("n_jobs", 1)
    rows = Parallel(n_jobs=n_jobs, batch_size=64)(
        delayed(extract_features)(image, config) for image in images
    )
    return np.stack(rows)

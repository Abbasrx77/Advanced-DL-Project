"""Download and verify the EuroSAT RGB dataset."""

from __future__ import annotations

import shutil
import urllib.request
import zipfile
from pathlib import Path

from PIL import Image

from src.config import load_config, resolve_path
from src.data.classes import CLASSES

# The official host (madm.dfki.de) is often unreachable, so we use the Hugging Face mirror
# of the same archive (the one torchvision/torchgeo also use). Source: Helber et al., 2019.
EUROSAT_URL = "https://huggingface.co/datasets/torchgeo/eurosat/resolve/main/EuroSAT.zip"
ARCHIVE_NAME = "EuroSAT.zip"
# Total number of images announced by the EuroSAT paper (10 classes, 2000 to 3000 each).
EXPECTED_TOTAL = 27_000


def download_eurosat(dest_dir: Path) -> Path:
    """Download and extract EuroSAT RGB into ``dest_dir``.

    Does nothing if the dataset is already extracted, so it is safe to call twice.

    Args:
        dest_dir: Destination directory (normally ``paths.data`` from the config).

    Returns:
        Path to the extracted dataset root (one sub-directory per class).
    """
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    root = find_dataset_root(dest_dir)
    if root is not None:
        return root

    archive = dest_dir / ARCHIVE_NAME
    if not archive.exists():
        print(f"Downloading {EUROSAT_URL}")
        tmp = archive.with_suffix(".part")
        urllib.request.urlretrieve(EUROSAT_URL, tmp)  # noqa: S310 (fixed https URL)
        tmp.rename(archive)

    print(f"Extracting {archive}")
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(dest_dir)

    root = find_dataset_root(dest_dir)
    if root is None:
        raise RuntimeError(f"Archive extracted but no class folders found in {dest_dir}")
    archive.unlink()  # the extracted images are enough, keep the disk clean
    # macOS archives may carry a useless __MACOSX folder
    shutil.rmtree(dest_dir / "__MACOSX", ignore_errors=True)
    return root


def find_dataset_root(dest_dir: Path) -> Path | None:
    """Return the folder that directly contains the 10 class folders, if any.

    The archive extracts into a sub-folder (``2750``), so we look in ``dest_dir`` and one
    level below.
    """
    dest_dir = Path(dest_dir)
    if not dest_dir.is_dir():
        return None
    for candidate in (dest_dir, *sorted(p for p in dest_dir.iterdir() if p.is_dir())):
        if all((candidate / name).is_dir() for name in CLASSES):
            return candidate
    return None


def verify_dataset(root: Path) -> dict[str, int]:
    """Check that the dataset is complete and readable.

    Args:
        root: Dataset root returned by :func:`download_eurosat`.

    Returns:
        Number of images per class name.

    Raises:
        RuntimeError: If a class folder is missing or empty, or an image cannot be decoded.
    """
    root = Path(root)
    counts: dict[str, int] = {}
    for name in CLASSES:
        folder = root / name
        if not folder.is_dir():
            raise RuntimeError(f"Missing class folder: {folder}")
        files = sorted(folder.glob("*.jpg"))
        if not files:
            raise RuntimeError(f"No image in {folder}")
        for path in files:
            with Image.open(path) as img:
                img.verify()  # raises if the file is truncated or corrupted
        counts[name] = len(files)
    return counts


def main() -> None:
    """Command-line entry point: ``python -m src.data.download``."""
    config = load_config()
    root = download_eurosat(resolve_path(config, "data"))
    counts = verify_dataset(root)
    total = sum(counts.values())
    for name, n in counts.items():
        print(f"{name:22s} {n:5d}")
    print(f"{'TOTAL':22s} {total:5d}")
    if total != EXPECTED_TOTAL:
        print(f"Warning: expected {EXPECTED_TOTAL} images, found {total}")


if __name__ == "__main__":
    main()

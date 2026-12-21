"""Image generation with the trained model (implements ``interfaces.Generator``).

Two entry points:

- :meth:`ConditionalGenerator.generate` takes a EuroSAT class name (the ``Generator`` contract).
- :meth:`ConditionalGenerator.generate_from_text` takes a free-text request such as
  ``"génère 4 images de forêt"``: :func:`parse_label` finds the class in the text, then the
  class-conditional model generates. The model itself is conditioned on the class index, the
  text is only mapped to that index (10 classes: a keyword table is reliable, transparent and
  needs no extra model).

``python -m src.generative.generate "une rivière" --n 8 --seed 0`` saves a grid in ``reports/``.
"""

from __future__ import annotations

import argparse
import re
import unicodedata
from pathlib import Path
from typing import Any

import torch

from src.config import load_config, resolve_path
from src.data.classes import CLASS_TO_IDX, CLASSES
from src.data.transforms import tensor_to_pil
from src.generative.model import build_generative_model
from src.generative.train import train_params
from src.interfaces import GenerationResult

# Keywords (lower case, without accents) -> class. English and French, singular forms;
# plurals are handled by an optional trailing "s"/"x" in the matcher.
KEYWORDS: dict[str, tuple[str, ...]] = {
    "AnnualCrop": (
        "annualcrop",
        "annual crop",
        "culture annuelle",
        "cultures annuelles",
        "champ",
        "cereale",
        "ble",
        "crop field",
        "cropland",
        "terre arable",
        "labour",
    ),
    "Forest": ("forest", "foret", "bois", "woodland", "arbre", "tree", "sylve"),
    "HerbaceousVegetation": (
        "herbaceousvegetation",
        "herbaceous",
        "vegetation herbacee",
        "herbace",
        "lande",
        "broussaille",
        "garrigue",
        "maquis",
        "shrub",
        "scrub",
        "friche",
        "herbe",
    ),
    "Highway": (
        "highway",
        "autoroute",
        "route",
        "road",
        "motorway",
        "freeway",
        "voie rapide",
        "echangeur",
    ),
    "Industrial": (
        "industrial",
        "industriel",
        "industrielle",
        "industrie",
        "usine",
        "factory",
        "entrepot",
        "warehouse",
        "zone industrielle",
        "zone d'activite",
    ),
    "Pasture": ("pasture", "paturage", "prairie", "meadow", "grassland", "elevage"),
    "PermanentCrop": (
        "permanentcrop",
        "permanent crop",
        "culture permanente",
        "cultures permanentes",
        "verger",
        "orchard",
        "vigne",
        "vignoble",
        "vineyard",
        "olivier",
        "olive",
    ),
    "Residential": (
        "residential",
        "residentiel",
        "residentielle",
        "habitation",
        "maison",
        "house",
        "ville",
        "city",
        "town",
        "village",
        "quartier",
        "lotissement",
        "urbain",
        "urban",
        "suburb",
        "banlieue",
    ),
    "River": ("river", "riviere", "fleuve", "stream", "cours d'eau", "canal"),
    "SeaLake": (
        "sealake",
        "sea",
        "lake",
        "mer",
        "lac",
        "ocean",
        "etang",
        "pond",
        "reservoir",
        "plan d'eau",
        "coast",
        "plage",
    ),
}


def _normalise(text: str) -> str:
    """Lower case, accents removed, apostrophes unified."""
    text = unicodedata.normalize("NFKD", text.lower().replace("’", "'"))
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def parse_label(text: str) -> str | None:
    """Find the EuroSAT class named in a free-text request.

    Every keyword is searched as a whole word (an optional plural ``s``/``x`` is allowed); the
    class whose matched keyword is the **longest** wins (ties: the first one in the text), so
    ``"culture permanente"`` beats a shorter, vaguer keyword; an exact class name always wins.

    Args:
        text: Request in French or English, e.g. ``"Generate a satellite image of a lake"``.

    Returns:
        The class name, or ``None`` if no class is recognised.
    """
    norm = _normalise(text)
    for name in CLASSES:  # an exact class name, in any case, is unambiguous
        if name.lower() in norm.replace(" ", ""):
            return name
    # Candidates sorted by (longest keyword first, then earliest position in the text).
    matches: list[tuple[int, int, str]] = []
    for name, words in KEYWORDS.items():
        for word in words:
            found = re.search(rf"\b{re.escape(word)}[sx]?\b", norm)
            if found:
                matches.append((-len(word), found.start(), name))
    return min(matches)[2] if matches else None


class ConditionalGenerator:
    """Generative model loaded from a checkpoint.

    Args:
        checkpoint: Path to the saved checkpoint (``models/generator.pt``).
        config: Project configuration. The architecture actually built is the one saved in the
            checkpoint, so a later config change cannot break loading.
    """

    def __init__(self, checkpoint: Path, config: dict[str, Any]) -> None:
        payload = torch.load(Path(checkpoint), map_location="cpu")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = build_generative_model(payload["generative_config"]).to(self.device)
        self.model.load_state_dict(payload["generator_state_dict"])
        self.model.eval()
        self.z_dim = self.model.z_dim

    @torch.no_grad()
    def generate_tensors(self, label: str, n: int, seed: int) -> torch.Tensor:
        """Generate ``n`` image tensors ``(n, 3, 64, 64)`` in ``[-1, 1]`` (on CPU)."""
        if label not in CLASS_TO_IDX:
            raise ValueError(f"Unknown class {label!r}; expected one of {CLASSES}")
        # A dedicated CPU generator: same seed -> same noise -> same images, on any device.
        noise = torch.randn(n, self.z_dim, generator=torch.Generator().manual_seed(seed))
        y = torch.full((n,), CLASS_TO_IDX[label], dtype=torch.long)
        return self.model(noise.to(self.device), y.to(self.device)).cpu()

    def generate(self, label: str, n: int, seed: int) -> GenerationResult:
        """Generate ``n`` images of class ``label``.

        Args:
            label: EuroSAT class name.
            n: Number of images to generate.
            seed: Random seed (same seed, same images).

        Returns:
            Generated PIL RGB images, converted with ``src/data/transforms.py``.
        """
        tensors = self.generate_tensors(label, n, seed)
        images = [tensor_to_pil(t) for t in tensors]
        return GenerationResult(images=images, prompt=label, label=label, seed=seed)

    def generate_from_text(self, prompt: str, n: int, seed: int) -> GenerationResult:
        """Generate ``n`` images of the class named in a free-text ``prompt``.

        Raises:
            ValueError: If no EuroSAT class is recognised in the prompt.
        """
        label = parse_label(prompt)
        if label is None:
            raise ValueError(
                f"No EuroSAT class recognised in {prompt!r}. Known classes: {', '.join(CLASSES)}"
            )
        result = self.generate(label, n, seed)
        result.prompt = prompt
        return result


def default_checkpoint(config: dict[str, Any]) -> Path:
    """Path of the generator checkpoint named in the config (``models/generator.pt``)."""
    return resolve_path(config, "models") / train_params(config)["checkpoint_name"]


def main() -> None:
    """Command-line entry point: generate a grid of images from a text request."""
    parser = argparse.ArgumentParser(description="Generate EuroSAT-like images from text.")
    parser.add_argument("prompt", help='e.g. "une forêt" or "Residential"')
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None, help="output PNG (default: reports/figures/)")
    args = parser.parse_args()

    from torchvision.utils import make_grid

    config = load_config()
    generator = ConditionalGenerator(default_checkpoint(config), config)
    result = generator.generate_from_text(args.prompt, args.n, args.seed)
    out = (
        Path(args.out)
        if args.out
        else resolve_path(config, "reports") / "figures" / f"generated_{result.label}.png"
    )
    grid = make_grid(generator.generate_tensors(result.label, args.n, args.seed), nrow=args.n)
    out.parent.mkdir(parents=True, exist_ok=True)
    tensor_to_pil(grid).save(out)
    print(f"{args.prompt!r} -> {result.label}: {args.n} images saved to {out}")


if __name__ == "__main__":
    main()

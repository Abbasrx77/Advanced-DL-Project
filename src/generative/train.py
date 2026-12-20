"""Train the class-conditional GAN on the train split.

``python -m src.generative.train`` (options: ``--epochs N``, ``--resume``).

Outputs:

- ``models/<checkpoint_name>`` (default ``generator.pt``): the generator used for inference
  (EMA weights, see below) and the architecture parameters it was built with.
- ``models/generative_last.pt``: full training state (G, D, EMA, optimisers), saved after every
  epoch, so a long CPU run can be resumed with ``--resume``.
- ``models/generative_progress/epoch_XXX.png``: one row of samples per class, same noise at
  every epoch, to watch training progress.
- ``reports/metrics/generative_train_log.csv``: losses and timing per epoch.

Training recipe (standard, see SNGAN / SAGAN / BigGAN):

- **Hinge loss**. D minimises ``relu(1 - D(real)) + relu(1 + D(fake))``, G minimises
  ``-D(fake)``.
- **TTUR**: D learns faster than G (``lr_d > lr_g``), Adam with ``betas = (0, 0.9)``.
- **EMA of the generator weights**: the weights used to generate are a moving average of the
  trained ones. It removes most of the epoch-to-epoch jitter of GAN training and gives cleaner
  images, at no training cost.
- **Standing BatchNorm statistics** for the EMA generator (:func:`recalibrate_batchnorm`).
- **Augmentation**: the same random flips and 90 degree rotations as
  ``get_train_transform`` (a rotated field is still a field), applied to whole batches for speed.
"""

from __future__ import annotations

import argparse
import copy
import csv
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from tqdm import tqdm

from src.config import load_config, resolve_path
from src.data.classes import CLASS_TO_IDX, NUM_CLASSES
from src.data.download import find_dataset_root
from src.data.splits import load_splits
from src.data.transforms import get_eval_transform, load_rgb, tensor_to_pil
from src.generative.model import build_discriminator, build_generative_model, generative_params

TRAIN_DEFAULTS: dict[str, Any] = {
    "epochs": 30,
    "batch_size": 64,
    "lr_g": 0.0001,
    "lr_d": 0.0004,
    "betas": [0.0, 0.9],
    "ema_decay": 0.999,
    "checkpoint_name": "generator.pt",
    "num_threads": 0,  # 0 = let PyTorch decide
}
LAST_STATE_NAME = "generative_last.pt"
LOG_NAME = "generative_train_log.csv"


def train_params(config: dict[str, Any]) -> dict[str, Any]:
    """Training parameters: defaults overridden by the ``generative`` config section."""
    section = config.get("generative", {}) or {}
    return {key: section.get(key, value) for key, value in TRAIN_DEFAULTS.items()}


def get_device() -> torch.device:
    """CUDA if available, otherwise CPU (MPS is skipped: spectral norm is unreliable there)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_split_tensors(config: dict[str, Any], split: str = "train") -> tuple[torch.Tensor, ...]:
    """Load a whole split in memory as normalised tensors.

    Every image goes through ``get_eval_transform`` (the project preprocessing: values in
    ``[-1, 1]``); the random augmentations are applied later, per batch.

    Returns:
        ``(images, labels)``: float32 ``(N, 3, 64, 64)`` and int64 ``(N,)``.
    """
    data_root = find_dataset_root(resolve_path(config, "data"))
    if data_root is None:
        raise FileNotFoundError("Dataset not found: run `python -m src.data.download` first.")
    samples = load_splits(resolve_path(config, "splits"))[split]
    transform = get_eval_transform(config["image_size"])
    images = torch.empty((len(samples), 3, config["image_size"], config["image_size"]))
    labels = torch.empty(len(samples), dtype=torch.long)
    for i, (rel_path, class_name) in enumerate(tqdm(samples, desc=f"Loading {split}")):
        images[i] = transform(load_rgb(str(data_root / rel_path)))
        labels[i] = CLASS_TO_IDX[class_name]
    return images, labels


def augment(batch: torch.Tensor) -> torch.Tensor:
    """Random horizontal/vertical flips and 90 degree rotations, drawn per image."""
    n = batch.shape[0]
    hflip = torch.rand(n) < 0.5
    batch = torch.where(hflip.view(-1, 1, 1, 1), batch.flip(3), batch)
    vflip = torch.rand(n) < 0.5
    batch = torch.where(vflip.view(-1, 1, 1, 1), batch.flip(2), batch)
    k = torch.randint(0, 4, (n,))
    out = batch.clone()
    for turns in (1, 2, 3):
        mask = k == turns
        if mask.any():
            out[mask] = torch.rot90(batch[mask], turns, dims=(2, 3))
    return out


@torch.no_grad()
def update_ema(ema: nn.Module, model: nn.Module, decay: float) -> None:
    """``ema = decay * ema + (1 - decay) * model`` for weights; buffers are copied."""
    for p_ema, p in zip(ema.parameters(), model.parameters(), strict=True):
        p_ema.lerp_(p, 1.0 - decay)
    for b_ema, b in zip(ema.buffers(), model.buffers(), strict=True):
        b_ema.copy_(b)


@torch.no_grad()
def recalibrate_batchnorm(
    generator: nn.Module, z_dim: int, n_batches: int = 50, batch_size: int = 64
) -> None:
    """Recompute the BatchNorm running statistics of ``generator`` ("standing statistics").

    At inference the generator is in ``eval`` mode: BatchNorm then uses running averages of the
    training statistics instead of the statistics of the current batch. For the EMA generator
    those averages were measured on *other* weights (the trained ones), and the mismatch makes
    the images duller and less varied. Here they are measured again with the EMA weights, as an
    exact average over ``n_batches`` random batches (BigGAN, Brock et al., 2019).
    """
    bns = [m for m in generator.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    momenta = [bn.momentum for bn in bns]
    for bn in bns:
        bn.reset_running_stats()
        bn.momentum = None  # None = cumulative average instead of exponential average
    was_training = generator.training
    generator.train()
    device = next(generator.parameters()).device
    rng = torch.Generator().manual_seed(1234)
    for _ in range(n_batches):
        z = torch.randn(batch_size, z_dim, generator=rng).to(device)
        y = torch.randint(0, NUM_CLASSES, (batch_size,), generator=rng).to(device)
        generator(z, y)
    for bn, momentum in zip(bns, momenta, strict=True):
        bn.momentum = momentum
    generator.train(was_training)


@torch.no_grad()
def sample_grid(generator: nn.Module, z: torch.Tensor, path: Path) -> None:
    """Save a grid with one row per class (``z`` has shape ``(per_row, z_dim)``)."""
    from torchvision.utils import make_grid  # local import: only needed here

    was_training = generator.training
    generator.eval()
    per_row = z.shape[0]
    zz = z.repeat(NUM_CLASSES, 1)
    y = torch.arange(NUM_CLASSES, device=z.device).repeat_interleave(per_row)
    images = generator(zz, y)
    grid = make_grid(images, nrow=per_row, padding=2, pad_value=1.0)
    path.parent.mkdir(parents=True, exist_ok=True)
    tensor_to_pil(grid).save(path)
    generator.train(was_training)


def save_generator(generator: nn.Module, config: dict[str, Any], path: Path, epoch: int) -> None:
    """Save the inference checkpoint (weights + the architecture parameters)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "generator_state_dict": generator.state_dict(),
            "generative_config": generative_params(config),
            "epoch": epoch,
            "seed": config["seed"],
        },
        path,
    )


def train_gan(
    config: dict[str, Any],
    images: torch.Tensor,
    labels: torch.Tensor,
    out_dir: Path,
    log_path: Path | None = None,
    resume: bool = False,
    max_steps: int | None = None,
) -> Path:
    """Adversarial training loop.

    Args:
        config: Project configuration.
        images: Normalised training images ``(N, 3, 64, 64)``.
        labels: Class indices ``(N,)``.
        out_dir: Where checkpoints and progress images are written (normally ``models/``).
        log_path: CSV file for per-epoch metrics (``None`` = no log).
        resume: Continue from ``out_dir / generative_last.pt`` if it exists.
        max_steps: Stop after this many steps per epoch (only for quick tests).

    Returns:
        Path to the inference checkpoint.
    """
    params = train_params(config)
    torch.manual_seed(config["seed"])
    if params["num_threads"]:
        torch.set_num_threads(int(params["num_threads"]))
    device = get_device()

    gen = build_generative_model(config).to(device)
    disc = build_discriminator(config).to(device)
    ema = copy.deepcopy(gen).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    betas = tuple(params["betas"])
    opt_g = torch.optim.Adam(gen.parameters(), lr=params["lr_g"], betas=betas)
    opt_d = torch.optim.Adam(disc.parameters(), lr=params["lr_d"], betas=betas)

    z_dim = generative_params(config)["z_dim"]
    fixed_z = torch.randn(8, z_dim, generator=torch.Generator().manual_seed(0)).to(device)

    start_epoch = 0
    last_path = out_dir / LAST_STATE_NAME
    if resume and last_path.exists():
        state = torch.load(last_path, map_location=device)
        gen.load_state_dict(state["generator"])
        disc.load_state_dict(state["discriminator"])
        ema.load_state_dict(state["ema"])
        opt_g.load_state_dict(state["opt_g"])
        opt_d.load_state_dict(state["opt_d"])
        torch.set_rng_state(state["rng"])
        start_epoch = state["epoch"]
        print(f"Resuming after epoch {start_epoch}")

    n = images.shape[0]
    batch_size = params["batch_size"]
    steps_per_epoch = n // batch_size  # drop the last incomplete batch (BatchNorm needs it full)
    if max_steps is not None:
        steps_per_epoch = min(steps_per_epoch, max_steps)
    ckpt_path = out_dir / params["checkpoint_name"]

    if log_path is not None and start_epoch == 0:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", newline="") as f:
            csv.writer(f).writerow(
                ["epoch", "d_loss", "g_loss", "d_real", "d_fake", "seconds"]
            )

    for epoch in range(start_epoch, params["epochs"]):
        gen.train()
        disc.train()
        perm = torch.randperm(n)
        sums = {"d_loss": 0.0, "g_loss": 0.0, "d_real": 0.0, "d_fake": 0.0}
        t0 = time.time()
        bar = tqdm(range(steps_per_epoch), desc=f"Epoch {epoch + 1}/{params['epochs']}")
        for step in bar:
            idx = perm[step * batch_size : (step + 1) * batch_size]
            real = augment(images[idx]).to(device)
            y = labels[idx].to(device)

            # 1) Discriminator step: real images of class y -> high score, fakes -> low score.
            #    Fakes use the same labels as the real batch, so classes stay balanced.
            z = torch.randn(batch_size, z_dim, device=device)
            with torch.no_grad():
                fake = gen(z, y)
            d_real = disc(real, y)
            d_fake = disc(fake, y)
            d_loss = F.relu(1.0 - d_real).mean() + F.relu(1.0 + d_fake).mean()
            opt_d.zero_grad(set_to_none=True)
            d_loss.backward()
            opt_d.step()

            # 2) Generator step: make D score the fakes of class y as real.
            z = torch.randn(batch_size, z_dim, device=device)
            g_loss = -disc(gen(z, y), y).mean()
            opt_g.zero_grad(set_to_none=True)
            g_loss.backward()
            opt_g.step()

            update_ema(ema, gen, params["ema_decay"])

            sums["d_loss"] += d_loss.item()
            sums["g_loss"] += g_loss.item()
            sums["d_real"] += d_real.mean().item()
            sums["d_fake"] += d_fake.mean().item()
            bar.set_postfix(d=f"{d_loss.item():.3f}", g=f"{g_loss.item():.3f}")

        means = {k: v / steps_per_epoch for k, v in sums.items()}
        seconds = time.time() - t0
        print(
            f"epoch {epoch + 1}: d_loss={means['d_loss']:.3f} g_loss={means['g_loss']:.3f} "
            f"D(real)={means['d_real']:.3f} D(fake)={means['d_fake']:.3f} ({seconds:.0f}s)"
        )
        if log_path is not None:
            with log_path.open("a", newline="") as f:
                csv.writer(f).writerow(
                    [epoch + 1, *(round(means[k], 4) for k in sums), round(seconds, 1)]
                )

        recalibrate_batchnorm(ema, z_dim)
        save_generator(ema, config, ckpt_path, epoch + 1)
        sample_grid(ema, fixed_z, out_dir / "generative_progress" / f"epoch_{epoch + 1:03d}.png")
        torch.save(
            {
                "generator": gen.state_dict(),
                "discriminator": disc.state_dict(),
                "ema": ema.state_dict(),
                "opt_g": opt_g.state_dict(),
                "opt_d": opt_d.state_dict(),
                "rng": torch.get_rng_state(),
                "epoch": epoch + 1,
            },
            last_path,
        )
    return ckpt_path


def train_generative_model(config: dict[str, Any], resume: bool = False) -> Path:
    """Train on the train split and save the checkpoint.

    Args:
        config: Project configuration.
        resume: Continue an interrupted run.

    Returns:
        Path to the saved checkpoint.
    """
    images, labels = load_split_tensors(config, "train")
    return train_gan(
        config,
        images,
        labels,
        out_dir=resolve_path(config, "models"),
        log_path=resolve_path(config, "reports") / "metrics" / LOG_NAME,
        resume=resume,
    )


def main() -> None:
    """Command-line entry point: ``python -m src.generative.train``."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default=None, help="YAML config (default: configs/default)")
    parser.add_argument("--epochs", type=int, default=None, help="override generative.epochs")
    parser.add_argument("--resume", action="store_true", help="continue an interrupted run")
    args = parser.parse_args()

    config = load_config(args.config)
    config["generative"] = dict(config.get("generative") or {})
    if args.epochs is not None:
        config["generative"]["epochs"] = args.epochs
    path = train_generative_model(config, resume=args.resume)
    print(f"Generator saved to {path}")


if __name__ == "__main__":
    main()

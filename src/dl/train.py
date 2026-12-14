"""Train the deep learning classifier."""

import argparse
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

from src.config import load_config, resolve_path
from src.data.dataset import build_dataloaders
from src.dl.model import build_model


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Select the best available device (MPS on Mac, CUDA, or CPU)."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def evaluate_val_f1(
    model: nn.Module,
    val_loader: Any,
    device: torch.device,
    criterion: nn.Module,
) -> tuple[float, float]:
    """Compute validation loss and macro F1-score."""
    model.eval()
    total_loss = 0.0
    all_preds: list[int] = []
    all_targets: list[int] = []

    with torch.no_grad():
        for images, targets in val_loader:
            images = images.to(device)
            targets = targets.to(device)
            logits = model(images)
            loss = criterion(logits, targets)
            total_loss += float(loss.item()) * images.size(0)
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(targets.cpu().tolist())

    avg_loss = total_loss / max(len(val_loader.dataset), 1)
    macro_f1 = float(f1_score(all_targets, all_preds, average="macro", zero_division=0))
    return avg_loss, macro_f1


def train_model(config: dict[str, Any]) -> Path:
    """Train on the train split, select on the validation split and save the best checkpoint."""
    seed = int(config.get("seed", 42))
    set_seed(seed)
    device = get_device()

    dl_cfg = config.get("dl", {})
    epochs = int(dl_cfg.get("epochs", 5))
    lr = float(dl_cfg.get("lr", 1e-3))
    weight_decay = float(dl_cfg.get("weight_decay", 1e-4))
    checkpoint_name = str(dl_cfg.get("checkpoint_name", "dl_best.pt"))

    loaders = build_dataloaders(config)
    train_loader = loaders["train"]
    val_loader = loaders["val"]

    model = build_model(config).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=weight_decay,
    )

    models_dir = resolve_path(config, "models")
    models_dir.mkdir(parents=True, exist_ok=True)
    best_path = models_dir / checkpoint_name

    best_val_f1 = -1.0
    print(f"Training on device={device}, seed={seed}, epochs={epochs}, lr={lr}")

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0

        for images, targets in train_loader:
            images = images.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * images.size(0)

        train_loss = running_loss / max(len(train_loader.dataset), 1)
        val_loss, val_f1 = evaluate_val_f1(model, val_loader, device, criterion)
        print(
            f"Epoch {epoch}/{epochs} | train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | val_f1_macro={val_f1:.4f}"
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "dl_config": dl_cfg,
                    "seed": seed,
                    "val_f1_macro": best_val_f1,
                },
                best_path,
            )

    print(f"Best val_f1_macro={best_val_f1:.4f} -> saved to {best_path}")
    return best_path


def main() -> None:
    """Command-line entry point: ``python -m src.dl.train``."""
    parser = argparse.ArgumentParser(description="Train DL classifier")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate")
    parser.add_argument("--arch", type=str, default=None, help="Override architecture")
    args = parser.parse_args()

    config = load_config(args.config)
    config.setdefault("dl", {})
    if args.epochs is not None:
        config["dl"]["epochs"] = args.epochs
    if args.lr is not None:
        config["dl"]["lr"] = args.lr
    if args.arch is not None:
        config["dl"]["arch"] = args.arch

    train_model(config)


if __name__ == "__main__":
    main()

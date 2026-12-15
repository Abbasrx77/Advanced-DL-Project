"""Train the deep learning classifier and optionally run a validation hyperparameter grid."""

import argparse
import csv
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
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


def evaluate_val_metrics(
    model: nn.Module,
    val_loader: Any,
    device: torch.device,
    criterion: nn.Module,
) -> tuple[float, float, float]:
    """Compute validation loss, macro F1-score, and accuracy."""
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
    val_acc = float(accuracy_score(all_targets, all_preds))
    return avg_loss, macro_f1, val_acc


def train_model(config: dict[str, Any], save_checkpoint: bool = True) -> dict[str, Any]:
    """Train on the train split, select on the validation split, and optionally save checkpoint."""
    seed = int(config.get("seed", 42))
    set_seed(seed)
    device = get_device()

    dl_cfg = config.get("dl", {})
    epochs = int(dl_cfg.get("epochs", 5))
    lr = float(dl_cfg.get("lr", 1e-4))
    weight_decay = float(dl_cfg.get("weight_decay", 1e-4))
    dropout = float(dl_cfg.get("dropout", 0.2))
    arch = str(dl_cfg.get("arch", "resnet18"))
    pretrained = bool(dl_cfg.get("pretrained", True))
    freeze_backbone = bool(dl_cfg.get("freeze_backbone", False))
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
    best_val_loss = float("inf")
    best_val_acc = 0.0
    print(
        f"Training arch={arch}, pretrained={pretrained}, freeze_backbone={freeze_backbone}, "
        f"dropout={dropout}, lr={lr}, epochs={epochs}, seed={seed} on device={device}"
    )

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
        val_loss, val_f1, val_acc = evaluate_val_metrics(model, val_loader, device, criterion)
        print(
            f"Epoch {epoch}/{epochs} | train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | val_acc={val_acc:.4f} | val_f1_macro={val_f1:.4f}"
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_val_loss = val_loss
            best_val_acc = val_acc
            if save_checkpoint:
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "dl_config": dl_cfg,
                        "seed": seed,
                        "val_f1_macro": best_val_f1,
                    },
                    best_path,
                )

    print(f"Best val_f1_macro={best_val_f1:.4f} (checkpoint={best_path})")
    return {
        "arch": arch,
        "pretrained": pretrained,
        "freeze_backbone": freeze_backbone,
        "dropout": dropout,
        "lr": lr,
        "weight_decay": weight_decay,
        "epochs": epochs,
        "seed": seed,
        "val_loss": best_val_loss,
        "val_accuracy": best_val_acc,
        "val_f1_macro": best_val_f1,
    }


def run_tuning_grid(config: dict[str, Any], csv_path: Path) -> Path:
    """Run a systematic hyperparameter grid on the validation split and log results to CSV."""
    grid_space = [
        {
            "arch": "simple_cnn",
            "pretrained": False,
            "freeze_backbone": False,
            "lr": 1e-3,
            "dropout": 0.2,
        },
        {
            "arch": "resnet18",
            "pretrained": True,
            "freeze_backbone": True,
            "lr": 1e-3,
            "dropout": 0.2,
        },
        {
            "arch": "resnet18",
            "pretrained": True,
            "freeze_backbone": False,
            "lr": 3e-4,
            "dropout": 0.2,
        },
        {
            "arch": "resnet18",
            "pretrained": True,
            "freeze_backbone": False,
            "lr": 1e-4,
            "dropout": 0.2,
        },
        {
            "arch": "resnet18",
            "pretrained": True,
            "freeze_backbone": False,
            "lr": 1e-4,
            "dropout": 0.3,
        },
    ]

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    for idx, params in enumerate(grid_space, start=1):
        run_cfg = {
            **config,
            "dl": {
                **config.get("dl", {}),
                **params,
            },
        }
        print(f"\n--- Tuning run {idx}/{len(grid_space)}: {params} ---")
        result = train_model(run_cfg, save_checkpoint=False)
        rows.append({"run": idx, **result})

    fieldnames = [
        "run",
        "arch",
        "pretrained",
        "freeze_backbone",
        "dropout",
        "lr",
        "weight_decay",
        "epochs",
        "seed",
        "val_loss",
        "val_accuracy",
        "val_f1_macro",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    best_row = max(rows, key=lambda r: r["val_f1_macro"])
    print(f"\nTuning log saved to {csv_path}")
    print(
        f"Best tuning run #{best_row['run']} ({best_row['arch']}, lr={best_row['lr']}, "
        f"dropout={best_row['dropout']}, freeze_backbone={best_row['freeze_backbone']}) "
        f"-> val_f1_macro={best_row['val_f1_macro']:.4f}"
    )
    return csv_path


def main() -> None:
    """Command-line entry point: ``python -m src.dl.train``."""
    parser = argparse.ArgumentParser(description="Train DL classifier")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate")
    parser.add_argument("--dropout", type=float, default=None, help="Override dropout")
    parser.add_argument("--arch", type=str, default=None, help="Override architecture")
    parser.add_argument(
        "--freeze-backbone",
        action="store_true",
        help="Freeze pretrained backbone parameters",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Run systematic validation hyperparameter grid and save CSV log",
    )
    parser.add_argument(
        "--tune-csv",
        type=str,
        default=None,
        help="Output CSV path for tuning results (default: reports/metrics/dl_tuning.csv)",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    config.setdefault("dl", {})
    if args.epochs is not None:
        config["dl"]["epochs"] = args.epochs
    if args.lr is not None:
        config["dl"]["lr"] = args.lr
    if args.dropout is not None:
        config["dl"]["dropout"] = args.dropout
    if args.arch is not None:
        config["dl"]["arch"] = args.arch
    if args.freeze_backbone:
        config["dl"]["freeze_backbone"] = True

    if args.tune:
        reports_dir = resolve_path(config, "reports")
        default_csv = reports_dir / "metrics" / "dl_tuning.csv"
        out_csv = Path(args.tune_csv) if args.tune_csv is not None else default_csv
        run_tuning_grid(config, out_csv)
    else:
        train_model(config, save_checkpoint=True)


if __name__ == "__main__":
    main()

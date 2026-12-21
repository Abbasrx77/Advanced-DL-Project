"""Plot validation/test comparison against baseline and confusion matrix from a metrics JSON."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate baseline comparison and confusion matrix figure."
    )
    parser.add_argument(
        "--metrics-json",
        type=str,
        default="reports/metrics/dl_val.json",
        help="Path to DL evaluation JSON (e.g. reports/metrics/dl_val.json or dl.json)",
    )
    parser.add_argument(
        "--baseline-f1",
        type=float,
        default=0.9015,
        help="Baseline macro F1 score for comparison (default: 0.9015 on val)",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="reports/figures/dl_val_summary.png",
        help="Output path for the generated figure",
    )
    args = parser.parse_args()

    payload = json.loads(Path(args.metrics_json).read_text(encoding="utf-8"))
    split = payload.get("split", "val")
    dl_f1 = float(payload["metrics"]["f1_macro"])
    cm = np.array(payload["confusion_matrix"], dtype=float)
    classes = payload.get("classes", [str(i) for i in range(cm.shape[0])])

    fig, (ax_bar, ax_cm) = plt.subplots(
        1, 2, figsize=(14, 5.8), gridspec_kw={"width_ratios": [1, 1.35]}
    )

    models = [f"Baseline ML ({split})", f"ResNet18 DL ({split})"]
    scores = [args.baseline_f1, dl_f1]
    colors = ["#8c96a5", "#1f6feb"]
    bars = ax_bar.bar(models, scores, color=colors, width=0.52)
    ax_bar.set_ylim(0.0, 1.05)
    ax_bar.set_ylabel("Macro F1-score")
    ax_bar.set_title(f"Macro F1 Comparison ({split})")
    ax_bar.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, score in zip(bars, scores, strict=True):
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2,
            score + 0.02,
            f"{score:.4f}",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums > 0)
    im = ax_cm.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)
    cbar.set_label("Recall / Row proportion")

    ax_cm.set_xticks(np.arange(len(classes)))
    ax_cm.set_yticks(np.arange(len(classes)))
    ax_cm.set_xticklabels(classes, rotation=35, ha="right", fontsize=8)
    ax_cm.set_yticklabels(classes, fontsize=8)
    ax_cm.set_xlabel("Predicted class")
    ax_cm.set_ylabel("True class")
    ax_cm.set_title(f"Confusion Matrix ({split})")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            text_color = "white" if cm_norm[i, j] > 0.55 else "black"
            ax_cm.text(
                j,
                i,
                f"{cm_norm[i, j]:.2f}\n({int(cm[i, j])})",
                ha="center",
                va="center",
                color=text_color,
                fontsize=6.5,
            )

    fig.tight_layout()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"Saved figure to {out_path}")


if __name__ == "__main__":
    main()

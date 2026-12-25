"""Trade-off plots: accuracy vs latency, per-class accuracy, qualitative predictions."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

FAMILY_COLORS = {"cnn": "tab:blue", "transformer": "tab:red"}
FAMILY_LABELS = {"cnn": "CNN", "transformer": "Transformer"}


def plot_accuracy_vs_latency(table: pd.DataFrame, device: str, out_path: Path) -> Path | None:
    """Scatter of mAP50-95 vs mean latency; marker area is proportional to parameter count."""
    latency_col = f"latency_{device}_ms"
    if latency_col not in table.columns or table["mAP50-95"].isna().all():
        return None
    data = table.dropna(subset=[latency_col, "mAP50-95"])

    fig, ax = plt.subplots(figsize=(7, 5))
    for _, row in data.iterrows():
        ax.scatter(
            row[latency_col],
            row["mAP50-95"],
            s=max(40.0, row.get("params_M", 1.0) * 15),
            color=FAMILY_COLORS.get(row["family"], "tab:gray"),
            alpha=0.7,
            edgecolors="black",
        )
        ax.annotate(row["model"], (row[latency_col], row["mAP50-95"]), textcoords="offset points", xytext=(8, 4))

    for family, color in FAMILY_COLORS.items():
        ax.scatter([], [], color=color, label=FAMILY_LABELS[family])
    ax.set_xlabel(f"Mean end-to-end latency on {device.upper()} (ms / image)")
    ax.set_ylabel("mAP@0.5:0.95 (test)")
    ax.set_title("Accuracy vs speed (marker size ~ #params)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_per_class(per_class: pd.DataFrame, out_path: Path) -> Path | None:
    if per_class.empty:
        return None
    ax = per_class.sort_index().plot.barh(figsize=(8, max(4, 0.45 * len(per_class))))
    ax.set_xlabel("mAP@0.5:0.95 (test)")
    ax.set_title("Per-class accuracy")
    ax.grid(axis="x", alpha=0.3)
    fig = ax.get_figure()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def save_prediction_grid(
    rows: Sequence[Sequence], row_labels: Sequence[str], col_labels: Sequence[str], out_path: Path
) -> Path:
    """Save a grid of RGB arrays; rows are images, columns are models."""
    n_rows, n_cols = len(rows), len(col_labels)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 3.4 * n_rows), squeeze=False)
    for r, row in enumerate(rows):
        for c, image in enumerate(row):
            ax = axes[r][c]
            ax.imshow(image)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(col_labels[c])
        axes[r][0].set_ylabel(row_labels[r], fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path

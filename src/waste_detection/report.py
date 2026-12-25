"""Comparison tables and trade-off plots (accuracy vs speed, accuracy vs model size)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def build_comparison_table(quality_df: pd.DataFrame, speed_df: pd.DataFrame) -> pd.DataFrame:
    """Merge quality and speed results into a single comparison DataFrame."""
    if speed_df.empty:
        return quality_df.copy()
    return quality_df.merge(speed_df, on="model", how="left")


def plot_tradeoffs(comparison_df: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Generate mAP@0.5 vs FPS and mAP@0.5 vs Parameters scatter plots."""
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    if comparison_df.empty:
        return saved

    colors = {"cnn": "#1f77b4", "transformer": "#d62728"}

    # 1) Accuracy vs Parameters
    unique_models = comparison_df.drop_duplicates(subset=["model"])
    fig, ax = plt.subplots(figsize=(7, 5))
    for _, row in unique_models.iterrows():
        color = colors.get(str(row.get("family", "")), "#333333")
        ax.scatter(row["params_M"], row["mAP50"], s=110, color=color, zorder=3)
        ax.annotate(
            row["model"],
            (row["params_M"], row["mAP50"]),
            textcoords="offset points",
            xytext=(6, 6),
        )
    ax.set_xlabel("Parameters (M)")
    ax.set_ylabel("mAP@0.5")
    ax.set_title("Detection Accuracy vs Model Size (TACO)")
    ax.grid(True, linestyle="--", alpha=0.4)
    p1 = out_dir / "map_vs_params.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # 2) Accuracy vs FPS (per device)
    if "fps" in comparison_df.columns and "device" in comparison_df.columns:
        for dev, group in comparison_df.dropna(subset=["fps"]).groupby("device"):
            fig, ax = plt.subplots(figsize=(7, 5))
            for _, row in group.iterrows():
                color = colors.get(str(row.get("family", "")), "#333333")
                ax.scatter(row["fps"], row["mAP50"], s=110, color=color, zorder=3)
                ax.annotate(
                    row["model"],
                    (row["fps"], row["mAP50"]),
                    textcoords="offset points",
                    xytext=(6, 6),
                )
            ax.set_xlabel(f"Inference Speed (FPS, {dev.upper()})")
            ax.set_ylabel("mAP@0.5")
            ax.set_title(f"Detection Accuracy vs Inference Speed ({dev.upper()})")
            ax.grid(True, linestyle="--", alpha=0.4)
            p2 = out_dir / f"map_vs_fps_{dev}.png"
            fig.tight_layout()
            fig.savefig(p2, dpi=150)
            plt.close(fig)
            saved.append(p2)

    return saved


def generate_report(results_dir: Path, figures_dir: Path | None = None) -> Path:
    """Read ``quality.csv`` and ``speed.csv`` and write ``comparison.csv``, ``summary.md``, and plots."""
    quality_df = pd.read_csv(results_dir / "quality.csv")
    speed_path = results_dir / "speed.csv"
    speed_df = pd.read_csv(speed_path) if speed_path.exists() and speed_path.stat().st_size > 0 else pd.DataFrame()

    comparison = build_comparison_table(quality_df, speed_df)
    comparison.to_csv(results_dir / "comparison.csv", index=False)

    figs = plot_tradeoffs(comparison, figures_dir or (results_dir.parent / "figures"))

    summary_path = results_dir / "summary.md"
    md_lines = [
        "# Waste Detection Comparison Summary",
        "",
        comparison.to_markdown(index=False),
        "",
    ]
    if figs:
        md_lines.append("## Figures")
        md_lines.extend(f"- `{p.name}`" for p in figs)
        md_lines.append("")
    summary_path.write_text("\n".join(md_lines), encoding="utf-8")
    return summary_path

"""Aggregate stored results into CSV/Markdown tables and figures."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from waste_detection.reporting.figures import plot_accuracy_vs_latency, plot_per_class
from waste_detection.reporting.results_store import ResultsStore
from waste_detection.reporting.tables import per_class_table, summary_table

logger = logging.getLogger(__name__)


@dataclass
class ReportArtifacts:
    files: list[Path] = field(default_factory=list)


def build_report(store: ResultsStore, reports_dir: Path, devices: tuple[str, ...]) -> ReportArtifacts:
    records = store.load_all()
    artifacts = ReportArtifacts()
    if not records:
        logger.warning("No results found in %s", store.directory)
        return artifacts

    reports_dir.mkdir(parents=True, exist_ok=True)
    summary = summary_table(records)
    per_class = per_class_table(records)

    for name, table in (("summary", summary), ("per_class", per_class)):
        csv_path = reports_dir / f"{name}.csv"
        md_path = reports_dir / f"{name}.md"
        table.to_csv(csv_path, index=name == "per_class")
        md_path.write_text(table.to_markdown(index=name == "per_class", floatfmt=".3f"), encoding="utf-8")
        artifacts.files += [csv_path, md_path]

    for device in devices:
        plot = plot_accuracy_vs_latency(summary, device, reports_dir / f"accuracy_vs_latency_{device}.png")
        if plot:
            artifacts.files.append(plot)

    per_class_plot = plot_per_class(per_class, reports_dir / "per_class_map.png")
    if per_class_plot:
        artifacts.files.append(per_class_plot)

    logger.info("Report written: %s", [str(p) for p in artifacts.files])
    return artifacts

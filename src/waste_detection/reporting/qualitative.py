"""Side-by-side predictions of all models on the same test images."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from waste_detection.config import ModelSpec
from waste_detection.models import load_detector
from waste_detection.reporting.figures import save_prediction_grid


def label_path_for(image_path: Path) -> Path:
    """``<root>/images/<split>/x.jpg`` -> ``<root>/labels/<split>/x.txt``."""
    image_path = Path(image_path)
    root, split = image_path.parent.parent.parent, image_path.parent.name
    return root / "labels" / split / image_path.with_suffix(".txt").name


def ground_truth_column(images: Sequence[Path], data_yaml: Path) -> list:
    """Render ground-truth boxes with the same plotting style Ultralytics uses for predictions."""
    import cv2
    import yaml
    from ultralytics.utils.plotting import Annotator, colors

    names = yaml.safe_load(Path(data_yaml).read_text(encoding="utf-8"))["names"]
    rendered = []
    for image_path in images:
        image = cv2.imread(str(image_path))
        h, w = image.shape[:2]
        annotator = Annotator(image)
        for line in label_path_for(image_path).read_text(encoding="utf-8").splitlines():
            cls, xc, yc, bw, bh = line.split()
            box = (
                (float(xc) - float(bw) / 2) * w,
                (float(yc) - float(bh) / 2) * h,
                (float(xc) + float(bw) / 2) * w,
                (float(yc) + float(bh) / 2) * h,
            )
            annotator.box_label(box, names[int(cls)], color=colors(int(cls), True))
        rendered.append(annotator.result()[..., ::-1])
    return rendered


def prediction_grid(
    models: Sequence[tuple[ModelSpec, Path]],
    images: Sequence[Path],
    data_yaml: Path,
    imgsz: int,
    conf: float,
    device: str,
    out_path: Path,
) -> Path:
    columns = [ground_truth_column(images, data_yaml)]
    for spec, weights in models:
        model = load_detector(weights, spec.family)
        results = model.predict([str(p) for p in images], imgsz=imgsz, conf=conf, device=device, verbose=False)
        columns.append([r.plot()[..., ::-1] for r in results])

    rows = [list(row) for row in zip(*columns)]
    col_labels = ["Ground truth"] + [spec.name for spec, _ in models]
    return save_prediction_grid(rows, [p.stem for p in images], col_labels, out_path)

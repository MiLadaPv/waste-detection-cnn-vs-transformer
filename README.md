# Waste Detection for Automated Sorting: CNN vs Transformer

Course project for *Deep Learning in Computer Vision*. We compare a CNN-based detector (**YOLOv8**) with a
Transformer-based real-time detector (**RT-DETR**) on waste detection and analyse the trade-off between
detection accuracy, inference speed and model complexity. The approved proposal is in
[`docs/proposal_waste_sorting_detection.md`](docs/proposal_waste_sorting_detection.md).

## Experimental setup

| | |
|---|---|
| Dataset | [TACO](http://tacodataset.org/), 1500 images, 4784 boxes |
| Classes | TACO-10 protocol: 9 most frequent supercategories + `Other` (`Unlabeled litter` is merged into `Other`) |
| Split | 80 / 10 / 10 by image, fixed seed 42 |
| Models | `yolov8s` (11M params), `yolov8m` (26M), `rtdetr-l` (32M), all COCO-pretrained |
| Budget | identical for all models: 640 px, 60 epochs, early stopping patience 20 |
| Accuracy | mAP@0.5, mAP@0.5:0.95, precision, recall, F1, per-class mAP on the test split |
| Efficiency | end-to-end latency (mean / p95) and FPS on GPU and CPU, #params, GFLOPs, checkpoint size, peak GPU memory |

`yolov8m` is included so that RT-DETR is also compared with a CNN of similar size, not only with a smaller one.

## Project structure

```
configs/taco.yaml            experiment configuration (single source of truth)
src/waste_detection/
  config.py                  typed config loading and validation
  data/                      TACO download, class mapping, split, COCO -> YOLO export
  models.py                  YOLO / RT-DETR construction
  training.py                fine-tuning under a shared budget
  evaluation/                accuracy (test mAP) and efficiency (latency, size, memory)
  reporting/                 results store, tables, trade-off plots, qualitative grids
  pipeline.py                pipeline stages
  cli.py                     command line entry point
notebooks/train_on_gpu.ipynb full run on Colab / Kaggle GPU
tests/                       unit tests (no GPU or network needed)
```

## Running

```bash
pip install -e ".[dev]"
python -m pytest -q

python -m waste_detection prepare        # download TACO and build data/processed/taco
python -m waste_detection train          # or: train --models rtdetr-l
python -m waste_detection evaluate
python -m waste_detection benchmark      # --devices cuda cpu
python -m waste_detection qualitative
python -m waste_detection report         # tables and figures in reports/
```

`python -m waste_detection all` runs every stage. Each stage reads its inputs from disk, so a stage can be
re-run on its own (for example, after a Colab disconnect).

Training needs a GPU. The easiest way is to open `notebooks/train_on_gpu.ipynb` in Google Colab or Kaggle.

## Outputs

- `reports/summary.md|csv`: one row per model with accuracy, size and speed
- `reports/per_class.md|csv`: per-class mAP@0.5:0.95
- `reports/accuracy_vs_latency_{cuda,cpu}.png`: trade-off plots
- `reports/per_class_map.png`, `reports/qualitative_predictions.png`
- `runs/<model>/`: Ultralytics training curves, confusion matrices and checkpoints

## Datasets beyond TACO

ZeroWaste (industrial conveyor belt) needs an access request with an academic e-mail on
[Zenodo](https://zenodo.org/records/4899927). Its annotations are COCO-format, so the same
`export_yolo_dataset` function can convert it once access is granted. TrashNet stays as the fallback
classification task from the proposal.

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
| Accuracy | mAP@0.5, mAP@0.5:0.95, precision, recall on the test split |
| Efficiency | end-to-end latency and FPS on GPU and CPU, #params, peak GPU memory |

`yolov8m` is included so that RT-DETR is also compared with a CNN of similar size, not only with a smaller one.

## Project structure

```
configs/taco.yaml                         experiment configuration
src/waste_detection/                      data, training, evaluation, report
notebooks/taco_cnn_vs_transformer.ipynb   full run on Colab or Kaggle GPU
tests/                                    unit tests (no GPU or network needed)
```

## Running

```bash
pip install -e ".[dev]"
python -m pytest -q

python -m waste_detection prepare        # download TACO and build data/processed/taco
python -m waste_detection train          # or: train --models rtdetr-l
python -m waste_detection evaluate       # test metrics, speed benchmark, prediction images
python -m waste_detection report         # tables and figures in reports/
```

Each stage reads its inputs from disk, so a stage can be re-run on its own.
`train` reuses a finished model and resumes an interrupted one from `last.pt`.
Use `train --force` to start that model again.

Training needs a GPU. Open `notebooks/taco_cnn_vs_transformer.ipynb` in Google Colab with a T4 runtime, or in Kaggle with Accelerator GPU T4 and Internet on. The notebook stops if the hosted runtime has no CUDA device.

## Outputs

- `reports/results/quality.csv`, `speed.csv`, `comparison.csv`, `summary.md`
- `reports/figures/map_vs_params.png`, `map_vs_fps_{cuda,cpu}.png`
- `reports/qualitative/<model>/`: prediction images on the test split
- `runs/<model>/`: Ultralytics training curves and checkpoints

## Datasets beyond TACO

ZeroWaste (industrial conveyor belt) needs an access request with an academic e-mail on
[Zenodo](https://zenodo.org/records/4899927). Its annotations are COCO-format, so the same
`export_yolo_dataset` function can convert it once access is granted. TrashNet stays as the fallback
classification task from the proposal.

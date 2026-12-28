# Official Kaggle T4 run

These files come from the finished Kaggle Tesla T4 experiment. Training was not repeated.

The public notebook is:

https://www.kaggle.com/code/milanapetskalyova/taco-cnn-vs-transformer

Version 1 of that notebook was saved without rerunning the experiment, so the public version page does not contain the original 60-epoch log. The files in this folder are the original run artifacts.

## What to check without retraining

- `runs/<model>/args.yaml`: Ultralytics settings used on Kaggle (`seed=42`, `imgsz=640`, `epochs=60`, `patience=20`)
- `runs/<model>/results.csv`: 60 validation epochs for YOLOv8s, YOLOv8m and RT-DETR-L
- `runs/<model>/results.png`: training curves from the same CSV
- `all_models_val_curves.png`: validation mAP curves of the three models
- `test_plots/<model>/`: held-out test confusion matrix and PR curve
- `../results/quality.csv`, `speed.csv`, `comparison.csv`, `per_class.csv`: official test tables
- `benchmark_protocol.md`: how latency, FPS and peak GPU memory were measured
- `weights.md`: sizes and SHA256 hashes of the official `best.pt` checkpoints
- `SHA256SUMS`: hashes of the copied run files

Validation metrics in `results.csv` are not the official test numbers. The official test mAP@0.5:0.95 values are 0.2864 for YOLOv8s, 0.2891 for YOLOv8m and 0.3545 for RT-DETR-L.

YOLO and RT-DETR log different loss terms, so absolute loss values must not be compared across families.

## Checkpoints and data

The TACO image split and the full `runs/` directories stay out of Git. The official `best.pt` files are listed in `weights.md` and published at https://github.com/MiLadaPv/waste-detection-cnn-vs-transformer/releases/tag/official-kaggle-t4.

To repeat the experiment, use `configs/taco.yaml` and `notebooks/taco_cnn_vs_transformer.ipynb` on a T4 GPU. To check the finished numbers without retraining, use the tables and logs in `reports/`.

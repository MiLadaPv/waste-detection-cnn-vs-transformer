# Latency, FPS and GPU-memory protocol

The official speed table was produced by `evaluate_all()` in `src/waste_detection/evaluate.py`. The Kaggle notebook calls that function after training. The numbers are in `reports/results/speed.csv`.

## Hardware and inputs

- GPU run: Kaggle Tesla T4, CUDA device 0
- CPU run: the same Kaggle session CPU
- Images: the first 50 files from `data/processed/taco/images/test`, sorted by filename
- Input size: 640
- Each timed call receives one image

## Code path

1. Load the trained `best.pt` with Ultralytics.
2. Run 10 untimed `predict()` calls as warmup.
3. On CUDA, call `torch.cuda.synchronize()` and `torch.cuda.reset_peak_memory_stats()`.
4. Time 100 CUDA calls, or 20 CPU calls.
5. Each call is `detector.predict(image, imgsz=640, device=..., verbose=False)`.
6. On CUDA, synchronize again before stopping the timer.
7. Latency is the mean wall-clock time of one `predict()` call, in milliseconds.
8. FPS is `1000 / latency_ms`.
9. Peak GPU memory is `torch.cuda.max_memory_allocated() / 1024**2`, measured after the timed CUDA loop.

## What this measurement includes

The timer covers the full Ultralytics `predict()` path: preprocessing, forward pass and postprocessing. It is ordinary PyTorch inference. It is not TensorRT, and it is not the `Speed: ... inference ... ms` line printed by `model.val()`.

## Official results

| Model | CUDA latency, ms | CUDA FPS | Peak GPU memory, MB | CPU latency, ms | CPU FPS |
|---|---:|---:|---:|---:|---:|
| YOLOv8s | 22.28 | 44.88 | 824.8 | 111.68 | 8.95 |
| YOLOv8m | 38.78 | 25.79 | 1006.7 | 231.79 | 4.31 |
| RT-DETR-L | 62.21 | 16.07 | 1155.9 | 590.96 | 1.69 |

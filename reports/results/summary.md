# Waste Detection Comparison Summary

| model    | family      |   params_M |   mAP50 |   mAP50_95 |   precision |   recall | device   |   latency_ms |   fps |   peak_gpu_MB |
|:---------|:------------|-----------:|--------:|-----------:|------------:|---------:|:---------|-------------:|------:|--------------:|
| yolov8s  | cnn         |      11.14 |  0.3603 |     0.2864 |      0.464  |   0.3762 | cuda     |        22.28 | 44.88 |         824.8 |
| yolov8s  | cnn         |      11.14 |  0.3603 |     0.2864 |      0.464  |   0.3762 | cpu      |       111.68 |  8.95 |         nan   |
| yolov8m  | cnn         |      25.86 |  0.3597 |     0.2891 |      0.373  |   0.4043 | cuda     |        38.78 | 25.79 |        1006.7 |
| yolov8m  | cnn         |      25.86 |  0.3597 |     0.2891 |      0.373  |   0.4043 | cpu      |       231.79 |  4.31 |         nan   |
| rtdetr-l | transformer |      32.83 |  0.4166 |     0.3545 |      0.5278 |   0.3953 | cuda     |        62.21 | 16.07 |        1155.9 |
| rtdetr-l | transformer |      32.83 |  0.4166 |     0.3545 |      0.5278 |   0.3953 | cpu      |       590.96 |  1.69 |         nan   |

## Figures
- `map_vs_params.png`
- `map_vs_fps_cpu.png`
- `map_vs_fps_cuda.png`

# CNN vs Transformer on TACO: quality and efficiency

This note reports the finished comparison of YOLOv8 and RT-DETR on the TACO-10 waste-detection split. All numbers below come from the Kaggle T4 run of `notebooks/taco_cnn_vs_transformer.ipynb`. The public notebook is https://www.kaggle.com/code/milanapetskalyova/taco-cnn-vs-transformer. Epoch logs and `args.yaml` from that run are in `reports/official_run/`.

## Setup

| Item | Value |
|---|---|
| Dataset | TACO, 1500 images, 4784 boxes |
| Classes | TACO-10: 9 most frequent supercategories + `Other` |
| Split | 1200 / 150 / 150 images, seed 42 |
| Test set | 150 images, 521 objects |
| Input | 640 px |
| Budget | 60 epochs, patience 20, seed 42 |
| Hardware | Kaggle Tesla T4 |
| Models | YOLOv8s, YOLOv8m, RT-DETR-L, COCO-pretrained |

YOLOv8m is included so the Transformer is compared with a CNN of similar size, not only with the smaller YOLOv8s. RT-DETR used batch 8; both YOLO models used batch 16, because the larger detector otherwise would not fit the same GPU.

All three models completed 60 epochs. Training time on the T4 was 1006 s for YOLOv8s, 2238 s for YOLOv8m and 4530 s for RT-DETR-L. The primary quality metric is mAP@0.5:0.95 on the held-out test split.

## Test quality

| Model | Family | Params, M | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall |
|---|---|---:|---:|---:|---:|---:|
| YOLOv8s | CNN | 11.14 | 0.360 | 0.286 | 0.464 | 0.376 |
| YOLOv8m | CNN | 25.86 | 0.360 | 0.289 | 0.373 | 0.404 |
| RT-DETR-L | Transformer | 32.83 | 0.417 | 0.355 | 0.528 | 0.395 |

RT-DETR-L has the best mAP and the best precision. Relative to YOLOv8s, its mAP@0.5:0.95 is higher by 0.068, about 24%. YOLOv8m is only 0.003 above YOLOv8s on mAP@0.5:0.95 and slightly below it on mAP@0.5. The larger CNN raises recall from 0.376 to 0.404, but precision falls from 0.464 to 0.373. Extra YOLO capacity did not buy a clear accuracy gain on this split.

## Per-class mAP@0.5:0.95

| Class | Objects | YOLOv8s | YOLOv8m | RT-DETR-L |
|---|---:|---:|---:|---:|
| Plastic bag & wrapper | 81 | 0.277 | 0.292 | 0.374 |
| Cigarette | 140 | 0.084 | 0.110 | 0.137 |
| Bottle | 41 | 0.542 | 0.508 | 0.621 |
| Bottle cap | 30 | 0.289 | 0.357 | 0.374 |
| Can | 19 | 0.488 | 0.422 | 0.623 |
| Other plastic | 47 | 0.066 | 0.067 | 0.040 |
| Carton | 22 | 0.089 | 0.125 | 0.264 |
| Cup | 21 | 0.582 | 0.527 | 0.549 |
| Straw | 7 | 0.268 | 0.329 | 0.378 |
| Other | 113 | 0.179 | 0.155 | 0.186 |

The mean of each per-class column matches the aggregate test mAP@0.5:0.95. Bottle, Can and Cup are the strongest classes. Cigarette is the most frequent test class and remains weak for every model, so frequency alone does not explain the errors. Other plastic is difficult for all three detectors, and RT-DETR is worse on that class than either YOLO model. Straw has only 7 test objects, so its score is unstable.

## Speed and memory

Latency is end-to-end Ultralytics `predict()` time, including preprocessing and postprocessing. It is not a TensorRT measurement.

| Model | Device | Latency, ms | FPS | Peak GPU memory, MB |
|---|---|---:|---:|---:|
| YOLOv8s | CUDA | 22.28 | 44.88 | 824.8 |
| YOLOv8m | CUDA | 38.78 | 25.79 | 1006.7 |
| RT-DETR-L | CUDA | 62.21 | 16.07 | 1155.9 |
| YOLOv8s | CPU | 111.68 | 8.95 | — |
| YOLOv8m | CPU | 231.79 | 4.31 | — |
| RT-DETR-L | CPU | 590.96 | 1.69 | — |

On the T4, YOLOv8s is about 2.8 times faster than RT-DETR-L and uses less GPU memory. On CPU the gap is larger: 8.95 FPS versus 1.69 FPS. YOLOv8m sits between them on speed and does not close the accuracy gap to RT-DETR.

## Trade-off

The accuracy-speed plots are in `reports/figures/`. Their vertical axis is mAP@0.5, not the primary metric mAP@0.5:0.95. The ranking is the same: RT-DETR-L is higher and slower, YOLOv8s is fastest, and YOLOv8m stays close to YOLOv8s.

- If the sorter can spend about 62 ms per frame on a T4-class GPU, RT-DETR-L is the better detector: higher mAP and higher precision.
- If the budget is closer to 20–40 ms, or if the device is a CPU, YOLOv8s is the better choice. It keeps almost the same mAP as YOLOv8m and is the fastest of the three models.
- YOLOv8m is not an attractive compromise here. It is slower than YOLOv8s and much less accurate than RT-DETR-L.

The practical answer to the project question is therefore conditional. RT-DETR does improve detection quality on TACO, and the gain is large enough to matter when missed or misclassified objects are costly. The same gain is expensive: higher latency, lower FPS and higher GPU memory. For a throughput-limited sorting line, the smaller CNN is the more realistic default.

## Qualitative examples

Prediction images at confidence 0.35 are in `reports/qualitative/`. They are illustrations, not a second metric.

On `batch_10_000013`, the label contains two Bottle boxes. Neither YOLO model drew a box above the confidence threshold. RT-DETR-L marked one Bottle and one Other object.

On `batch_10_000029`, the label contains one Bottle and three Other objects. YOLOv8s marked the object as Bottle. YOLOv8m marked it as Plastic bag & wrapper. RT-DETR-L marked Plastic bag & wrapper and added Other, Bottle cap and Cigarette boxes. Extra boxes are not automatically correct.

On `batch_10_000045`, the label contains one small Bottle cap. None of the three models drew a box at confidence 0.35.

## Limitations

- The experiment uses one public litter dataset, not an industrial conveyor.
- ZeroWaste was not included.
- TACO-10 folds rare categories into `Other`.
- The test split has 150 images, and several classes have fewer than 25 objects.
- Speed numbers belong to this T4 / CPU setup and to unoptimized PyTorch inference.
- The comparison uses one seed and a 60-epoch budget.

## Conclusion

On the same TACO split, RT-DETR-L reached mAP@0.5:0.95 = 0.355, YOLOv8m = 0.289 and YOLOv8s = 0.286. On the T4, the same models ran at 16.07, 25.79 and 44.88 FPS. The Transformer is the accuracy winner. The small CNN is the efficiency winner. Which model should be deployed depends on whether the sorting system is limited by recognition errors or by frame time.

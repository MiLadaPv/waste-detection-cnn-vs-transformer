# Official fine-tuned checkpoints

These are the `best.pt` files from the finished Kaggle T4 run. They are not the COCO pretrained files `yolov8s.pt`, `yolov8m.pt` and `rtdetr-l.pt` that Ultralytics downloads at the start of training.

| File | Bytes | SHA256 |
|---|---:|---|
| `yolov8s-best.pt` | 22514922 | `2dfd26ba120111884697f5ac5b561b4c5f74910cfacfc6d7d1ee1aa68bbf5bef` |
| `yolov8m-best.pt` | 52030034 | `49a4c9d83fb0a5205f95d8679caa229c9964d91cf2604ff7da0112bee3b38fd5` |
| `rtdetr-l-best.pt` | 66259645 | `d70c9821c96c30b418cbff95a4d5e8e27ae3e25bf85fac0f133935ae0728e37d` |

The archive `official-best-weights.zip` is 129640106 bytes, SHA256 `e3ad76c4548082c217aa9f704314bc10172e993ce15f2f7757bca3a85bf96cd2`.

Git ignores `*.pt`, so the checkpoints are published as a GitHub Release rather than as repository files:

https://github.com/MiLadaPv/waste-detection-cnn-vs-transformer/releases/tag/official-kaggle-t4

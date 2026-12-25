# Project Proposal: Waste Detection for Automated Sorting

1) Section: Industrial Object Detection / Waste Sorting

2) Models to compare:
   - YOLOv8 (CNN-based real-time detector) — strong baseline for industrial detection pipelines
   - RT-DETR (Transformer-based real-time detector) — modern DETR-style alternative to YOLO
   - Optional (if time allows): YOLOv11 or a lighter YOLO variant (n/s) for extra efficiency comparison

3) Dataset:
   - Primary: TACO (Trash Annotations in Context) — multi-class litter/waste detection with COCO-format annotations
   - Domain-relevant (conveyor / recycling plant): ZeroWaste — industrial waste images from a real sorting facility (cardboard, soft plastic, rigid plastic, metal)
   - Fallback: TrashNet — recyclable waste image classification (glass, paper, cardboard, plastic, metal, trash)

4) Performance metrics:
   - Detection quality: mAP@0.5, mAP@0.5:0.95, Precision, Recall
   - Efficiency: Inference time / FPS (GPU/CPU), model size (#params), peak GPU memory
   - Trade-offs: accuracy vs latency vs model complexity under the same data split and training budget
     (critical for conveyor-belt sorting, where both class quality and real-time speed matter)

5) Research papers and resources:

For YOLOv8:
- Jocher et al., Ultralytics YOLOv8
- Docs: https://docs.ultralytics.com/models/yolov8/
- Code: https://github.com/ultralytics/ultralytics

For RT-DETR:
- Zhao et al., "DETRs Beat YOLOs on Real-time Object Detection", CVPR 2024
- arXiv: https://arxiv.org/abs/2304.08069
- Code: https://github.com/lyuwenyu/RT-DETR
- Also available via Ultralytics: https://docs.ultralytics.com/models/rtdetr/

For TACO dataset:
- Proença & Simões, "TACO: Trash Annotations in Context for Litter Detection"
- arXiv: https://arxiv.org/abs/2003.06975
- Website: http://tacodataset.org/
- GitHub: https://github.com/pedropro/TACO

For ZeroWaste dataset (conveyor / industrial sorting):
- Bashkirova et al., "ZeroWaste Dataset: Towards Deformable Object Segmentation in Cluttered Scenes", CVPR 2022
- arXiv: https://arxiv.org/abs/2106.02740
- Project page: https://ai.bu.edu/zerowaste/
- GitHub: https://github.com/dbash/zerowaste

For TrashNet (fallback):
- Thung & Yang, TrashNet dataset
- GitHub: https://github.com/garythung/trashnet

For evaluation protocol:
- Standard COCO-style detection metrics (mAP)
- Same train/val/test split and comparable training budget for all models
- Explicit comparison of quality–speed trade-offs for automated sorting scenarios

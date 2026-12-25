# Project Proposal: Waste Detection for Automated Sorting

**Section:** Industrial Object Detection / Waste Sorting

## Project Goal

The goal of this project is to compare CNN-based and Transformer-based object detection models for waste sorting.

I want to investigate how YOLOv8 and RT-DETR perform on waste detection tasks, particularly in terms of detection accuracy and inference speed. Since automated sorting systems need to process objects quickly, I am interested in finding out whether the potential accuracy improvements of RT-DETR justify its computational cost.

## Models to Compare

- **YOLOv8:** A CNN-based object detector, used as the baseline.
- **RT-DETR:** A Transformer-based real-time object detector.
- **Optional:** YOLO11 or smaller YOLO variants (n/s) to explore the trade-off between speed and accuracy.

## Datasets

- **TACO (Trash Annotations in Context):** The primary dataset, containing images of litter with object detection annotations.
- **ZeroWaste:** An additional dataset collected in a real recycling facility. I would like to use it to evaluate how the models perform in an industrial environment. Bounding-box annotations may need to be derived from its segmentation masks.
- **TrashNet:** A possible alternative for a simplified classification task if object detection experiments are not feasible.

## Evaluation Metrics

**Detection performance:**
- mAP@0.5 and mAP@0.5:0.95
- Precision and Recall

**Computational efficiency:**
- Inference time and FPS (GPU/CPU)
- Number of model parameters
- Peak GPU memory usage

Both models will be evaluated using the same training and evaluation data splits, with comparable training settings and computational budgets.
The main focus will be on understanding the relationship between detection accuracy, inference speed, and model complexity.

## Research Papers and Resources

**YOLOv8**
- Ultralytics YOLOv8: https://docs.ultralytics.com/models/yolov8/
- GitHub: https://github.com/ultralytics/ultralytics

**RT-DETR**
- Zhao et al., *DETRs Beat YOLOs on Real-time Object Detection*, CVPR 2024.
- Paper: https://arxiv.org/abs/2304.08069
- GitHub: https://github.com/lyuwenyu/RT-DETR

**TACO Dataset**
- Proença & Simões, *TACO: Trash Annotations in Context for Litter Detection*.
- Paper: https://arxiv.org/abs/2003.06975
- GitHub: https://github.com/pedropro/TACO

**ZeroWaste Dataset**
- Bashkirova et al., *ZeroWaste Dataset: Towards Deformable Object Segmentation in Cluttered Scenes*, CVPR 2022.
- Paper: https://arxiv.org/abs/2106.02740
- Project: https://ai.bu.edu/zerowaste/

**TrashNet Dataset**
- Thung & Yang, TrashNet.
- GitHub: https://github.com/garythung/trashnet

# Project Proposal: Brain Tumor Segmentation in MRI

1) Section: Medical Image Segmentation

2) Models to compare:
   - U-Net (CNN) — classic encoder-decoder baseline for biomedical segmentation
   - SegFormer (Transformer) — efficient vision transformer for semantic segmentation
   - Optional (if time allows): Attention U-Net or Swin-UNet as an additional comparison point

3) Dataset:
   - Primary: BraTS (Brain Tumor Segmentation Challenge) — multi-modal MRI (T1, T1ce, T2, FLAIR), multi-class tumor regions (e.g. WT / TC / ET)
   - Fallback / fast baseline: LGG MRI Segmentation (Kaggle, Mateusz Buda / TCGA) — FLAIR slices with tumor masks for rapid 2D experiments

4) Performance metrics:
   - Segmentation quality: Dice Score, IoU (Jaccard); for BraTS — Dice per region (WT / TC / ET)
   - Efficiency: Inference time (GPU/CPU), model size (#params), peak GPU memory
   - Trade-offs: accuracy vs latency vs model complexity under the same data split and training budget

5) Research papers and resources:

For U-Net:
- Ronneberger et al., "U-Net: Convolutional Networks for Biomedical Image Segmentation", MICCAI 2015
- arXiv: https://arxiv.org/abs/1505.04597
- Common implementations:
  - https://github.com/milesial/Pytorch-UNet
  - https://github.com/qubvel-org/segmentation_models.pytorch

For SegFormer:
- Xie et al., "SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers", NeurIPS 2021
- arXiv: https://arxiv.org/abs/2105.15203
- Code: https://github.com/NVlabs/SegFormer
- Hugging Face: https://huggingface.co/docs/transformers/model_doc/segformer

For BraTS dataset:
- Official challenge / data access: https://www.synapse.org/Synapse:syn53708249
- Overview / related materials: http://braintumorsegmentation.org/
- Public mirrors also available (e.g. Hugging Face mirrors of BraTS releases)

For LGG MRI Segmentation (fallback):
- Kaggle dataset: https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation
- Based on TCGA lower-grade glioma collection (TCIA)

For evaluation protocol:
- Dice / IoU as standard overlapping metrics for medical segmentation
- Patient-level train/val/test split to avoid leakage between slices of the same subject

# MedSAM for Prostate Segmentation

Official code repository for fine-tuning MedSAM for prostate segmentation in medical imaging.

## Overview

This repository contains code for training and evaluating MedSAM (Segment Anything Model for Medical Images) on prostate segmentation tasks. The implementation includes support for:

- Standard fine-tuning on single and multiple GPUs
- LoRA (Low-Rank Adaptation) efficient fine-tuning
- Variant architectures for ablation studies
- DICOM dataset support
- Point prompt and box prompt training
- Interactive GUI for inference

## Installation

1. Create a virtual environment:
```bash
conda create -n medsam python=3.10 -y
conda activate medsam
```

2. Install PyTorch 2.0+:
```bash
# Visit https://pytorch.org/get-started/locally/ for your specific setup
```

3. Install the package:
```bash
pip install -e .
```

## Project Structure

```
├── segment_anything/      # Core SAM model implementation
├── utils/                 # Utility functions
├── helpers/              # Helper modules
├── variants/             # Model architecture variants
├── train_one_gpu.py      # Single GPU training script
├── train_multi_gpus.py   # Multi-GPU training script
├── train_point_prompt.py # Point prompt training
├── MedSAM_Inference.py   # Inference script
├── gui.py                # Interactive GUI
├── datasets.py           # Dataset implementations
├── dicom_dataset.py      # DICOM-specific dataset
├── lora_utils.py         # LoRA utilities
└── data_split.py         # Data splitting utilities
```

## Usage

### Training

**Single GPU:**
```bash
python train_one_gpu.py -i path/to/dataset_protect/combined/ready_to_use/train -work_dir ./work_dir
```

**Multiple GPUs:**
```bash
bash train_multi_gpus.sh
```

### Inference

**Command line:**
```bash
python MedSAM_Inference.py -i input_image.png -o output_dir --box "[x1,y1,x2,y2]"
```

**GUI:**
```bash
python gui.py
```

## Data Format

The expected data format is:
```
data/
├── train/
│   ├── imgs/
│   ├── prostate_gts/
│   └── urethra_gts/
├── val/
│   ├── imgs/
│   ├── prostate_gts/
│   └── urethra_gts/
└── test/
    ├── imgs/
    ├── prostate_gts/
    └── urethra_gts/
```

Images should be preprocessed as `.npy` files normalized to [0, 1] with shape (1024, 1024, 3).
Masks should be `.npy` files with shape (1024, 1024) containing integer labels.

For DICOM data, use `dicom_dataset.py` which handles DICOM file loading and preprocessing.

## Model Variants

The `variants/` directory contains different architectural modifications for ablation studies:
- Attention mechanism variants
- Encoder modifications
- Decoder variations

## Citation

If you use this code in your research, please cite:

## Acknowledgments

Built upon the original [MedSAM](https://github.com/bowang-lab/MedSAM) and [Segment Anything](https://github.com/facebookresearch/segment-anything) projects.

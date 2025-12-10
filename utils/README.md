# Utils

Utility scripts for data preprocessing, organization, and checkpoint conversion.

## Data Organization

Organize datasets into unified structures for preprocessing.

### 3D NIfTI data
```
dataset_name/
├── images/
│   ├── xxxx_0000.nii.gz
│   └── ...
└── labels/
    ├── xxxx.nii.gz
    └── ...
```

### 2D data
```
dataset_name/
├── images/
│   ├── xxxx.jpg
│   └── ...
└── labels/
    ├── xxxx.png
    └── ...
```

### Format Conversion

Common format conversion functions are available in `format_convert.py`:
- `dcm2nii`, `mhd2nii`, `nii2nii`, `nrrd2nii`
- `jpg2png`, `tif2png`, `rle_decode`

## Data Splitting

Split datasets at the case/video level (not slice/frame level):

```bash
python split.py
```

Set the data path in the script. Output structure:
```
dataset_name/
├── images/
├── labels/
├── validation/
│   ├── images/
│   └── labels/
└── testing/
    ├── images/
    └── labels/
```

## Data Preprocessing

All images are preprocessed as `.npy` files for fast loading. The preprocessing pipeline:

1. Max-min normalization
2. Resample to 1024×1024
3. Save as `.npy` files

### CT/MR Images

Apply window level/width adjustments, then preprocess:
```bash
python pre_CT_MR.py
```

### Grey/RGB Images

Apply intensity cut-off or normalization:
```bash
python pre_grey_rgb.py
```

**Note:** Set paths and modality information in the scripts.

## Checkpoint Converting

Convert multi-GPU trained models for single-GPU inference:

```bash
python ckpt_convert.py
```

Set paths in the script:
- `sam_ckpt_path`: Original SAM checkpoint
- `medsam_ckpt_path`: Trained model checkpoint  
- `save_path`: Output path


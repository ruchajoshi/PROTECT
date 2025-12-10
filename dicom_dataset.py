import os
import torch
from torch.utils.data import Dataset
import numpy as np
from utils.dicom_utils import load_dicom_series, preprocess_dicom_for_model
import random

class DicomDataset(Dataset):
    """
    DICOM Dataset that behaves like NpyDataset.
    Automatically generated bounding boxes per slice using epsilon/bbox_shift logic
    """

    def __init__(self, dicom_folder, epsilon=0.1, num_bboxes=1, bbox_shift=0, use_prostate=True, use_urethra=False, gt_mask=None):
        """
        Args:
            dicom_folder: Path to the folder containing DICOM series
            epsilon: Fraction of image size to define bounding box size
            num_bboxes: Number of bounding boxes to generate per slice
            bbox_shift: Maximum random shift for bounding box center
            use_prostate: Whether to use prostate region for bbox generation
            use_urethra: Whether to use urethra region for bbox generation
            gt_mask: Ground truth mask (H, W, D) numpy array if available, else None
        """
        self.tensor_volume = preprocess_dicom_for_model(load_dicom_series(dicom_folder)[0])  # (D, 1, H, W)
        self.num_slices = self.tensor_volume.shape[0]
        self.num_bboxes = num_bboxes
        self.epsilon = epsilon
        self.bbox_shift = bbox_shift
        self.use_prostate = use_prostate
        self.use_urethra = use_urethra

        if gt_mask is not None:
            self.gt_volume = torch.from_numpy(gt_mask).unsqueeze(1).float()  # (H, W, D) -> (D, 1, H, W)
        else:
            self.gt_volume = None

    def __len__(self):
        return self.num_slices * self.num_bboxes
    
    def __getitem__(self, index):
        slice_idx = index // self.num_bboxes
        bbox_idx = index % self.num_bboxes

        img = self.tensor_volume[slice_idx]  # (1, H, W)
        if self.gt_volume is not None:
            gt_slice = self.gt_volume[slice_idx].squeeze(0).numpy().astype(np.uint8) # (H, W)
            label_ids = np.unique(gt_slice)
            label_ids = label_ids[label_ids != 0]  # Exclude background
            if len(label_ids) == 0:
                gt2D = np.zeros_like(gt_slice)
            else:
                gt2D = np.uint8(gt_slice == random.choice(label_ids.tolist()))  # Randomly choose one label for bbox generation
        else:
            gt2D = np.zeros(img.shape[1:], dtype=np.uint8)  # (H, W)

        # ---- bounding box logic from NpyDataset ----
        H, W = gt2D.shape
        y_indices, x_indices = np.where(gt2D > 0)
        if len(x_indices) == 0 or len(y_indices) == 0:
            # No positive pixels
            x_min, x_max, y_min, y_max = 0, W, 0, H
        else:
            x_min, x_max = np.min(x_indices), np.max(x_indices)
            y_min, y_max = np.min(y_indices), np.max(y_indices)

        if self.use_urethra and self.epsilon > 0 and self.bbox_shift == 0:
            width = x_max - x_min
            height = y_max - y_min
            scale = 1 + random.uniform(0, self.epsilon)
            center_x = (x_min + x_max) / 2
            center_y = (y_min + y_max) / 2
            new_x_min = max(0, int(center_x - (width * scale) / 2))
            new_x_max = min(W, int(center_x + (width * scale) / 2))
            new_y_min = max(0, int(center_y - (height * scale) / 2))
            new_y_max = min(H, int(center_y + (height * scale) / 2))

        elif self.use_prostate and self.epsilon > 0 and self.bbox_shift == 0:
            diag = np.sqrt((x_max - x_min) ** 2 + (y_max - y_min) ** 2)
            new_diag = diag * (1 + random.uniform(0, self.epsilon))
            new_x_min = max(0, x_min * (1 + random.uniform(0, self.epsilon)))
            new_y_min = max(0, y_min * (1 + random.uniform(0, self.epsilon)))
            new_x_max = min(W, new_x_min + new_diag)
            new_y_max = min(H, new_y_min + new_diag)
        else:
            new_x_min = max(0, x_min - random.randint(0, self.bbox_shift))
            new_y_min = max(0, y_min - random.randint(0, self.bbox_shift))
            new_x_max = min(W, x_max + random.randint(0, self.bbox_shift))
            new_y_max = min(H, y_max + random.randint(0, self.bbox_shift))

        bbox = np.array([new_x_min, new_y_min, new_x_max, new_y_max], dtype=np.int32)  # (4,)
        bbox = np.clip(bbox, 0, max(H, W))  # Ensure bbox is within image bounds
        bbox = np.repeat(bbox[None, :], self.num_bboxes, axis=0)  # (4,)

        return (
            torch.tensor(img).float(),  # (1, H, W)
            torch.tensor(gt2D[None, :, :]).float(),  # (1, H, W)
            torch.tensor(bbox[bbox_idx]).float(),  # (4,)
            slice_idx,  # int
        )
    

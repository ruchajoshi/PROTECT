# -*- coding: utf-8 -*-
"""
Dataset classes for MedSAM training and evaluation.
Extracted from finetune.py and train_one_gpu.py for centralized management.
"""

import numpy as np
import os
import glob
import random
import torch
from torch.utils.data import Dataset

join = os.path.join


class NpyDataset(Dataset):
    """
    Dataset for loading preprocessed .npy images and ground truth masks.
    Supports both prostate and urethra segmentation with organ-specific bbox perturbations.
    """
    def __init__(self, data_root, epsilon=0.1, num_bboxes=1, bbox_shift=0, use_urethra=True, use_prostate=True):
        self.data_root = data_root
        self.img_path = join(data_root, "imgs")
        self.epsilon = epsilon
        self.num_bboxes = num_bboxes
        self.bbox_shift = bbox_shift

        self.gt_files = []

        if use_urethra:
            urethra_path = join(data_root, "urethra_gts")
            urethra_files = sorted(glob.glob(join(urethra_path, "**/*.npy"), recursive=True))
            urethra_files = [f for f in urethra_files if os.path.isfile(join(self.img_path, os.path.basename(f)))]
            self.gt_files.extend([(f, 'urethra') for f in urethra_files])

        if use_prostate:
            prostate_path = join(data_root, "prostate_gts")
            prostate_files = sorted(glob.glob(join(prostate_path, "**/*.npy"), recursive=True))
            prostate_files = [f for f in prostate_files if os.path.isfile(join(self.img_path, os.path.basename(f)))]
            self.gt_files.extend([(f, 'prostate') for f in prostate_files])

        random.shuffle(self.gt_files)

        print(f"Number of images: {len(self.gt_files)}")

    def __len__(self):
        return len(self.gt_files) * self.num_bboxes

    def __getitem__(self, index):
        img_idx = index // self.num_bboxes
        bbox_idx = index % self.num_bboxes

        gt_path, gt_type = self.gt_files[img_idx]
        img_name = os.path.basename(gt_path)
        img_1024 = np.load(join(self.img_path, img_name), "r", allow_pickle=True)
        img_1024 = np.transpose(img_1024, (2, 0, 1))
        assert np.max(img_1024) <= 1.0 and np.min(img_1024) >= 0.0

        gt = np.load(gt_path, "r", allow_pickle=True)
        label_ids = np.unique(gt)[1:]
        gt2D = np.uint8(gt == random.choice(label_ids.tolist()))
        assert np.max(gt2D) == 1 and np.min(gt2D) == 0.0

        y_indices, x_indices = np.where(gt2D > 0)
        x_min, x_max = np.min(x_indices), np.max(x_indices)
        y_min, y_max = np.min(y_indices), np.max(y_indices)
        H, W = gt2D.shape

        if gt_type == "urethra" and self.epsilon > 0 and self.bbox_shift == 0:
            # Urethra: center-based scaling (only enlarges)
            width = x_max - x_min
            height = y_max - y_min
            epsilon_i = random.uniform(0, self.epsilon)
            scale = 1 + epsilon_i
            center_x = (x_min + x_max) / 2
            center_y = (y_min + y_max) / 2
            new_width = width * scale
            new_height = height * scale
            new_x_min = max(0, min(W, center_x - new_width / 2))
            new_y_min = max(0, min(H, center_y - new_height / 2))
            new_x_max = max(0, min(W, center_x + new_width / 2))
            new_y_max = max(0, min(H, center_y + new_height / 2))
            bboxes_per_image = np.array([new_x_min, new_y_min, new_x_max, new_y_max])

        elif gt_type == "prostate" and self.epsilon > 0 and self.bbox_shift == 0:
            # Prostate: random scaling (bidirectional) + random shifting
            w = x_max - x_min
            h = y_max - y_min

            # Random scaling (can shrink or enlarge)
            scale = 1 + random.uniform(-self.epsilon, self.epsilon)
            new_w = w * scale
            new_h = h * scale

            # Random shifting
            shift_x = random.uniform(-self.epsilon, self.epsilon) * w
            shift_y = random.uniform(-self.epsilon, self.epsilon) * h

            new_x_min = x_min + shift_x
            new_y_min = y_min + shift_y
            new_x_max = new_x_min + new_w
            new_y_max = new_y_min + new_h

            # Clamp to image boundaries
            new_x_min = max(0, min(W - 1, new_x_min))
            new_y_min = max(0, min(H - 1, new_y_min))
            new_x_max = max(0, min(W, new_x_max))
            new_y_max = max(0, min(H, new_y_max))

            bboxes_per_image = np.array([new_x_min, new_y_min, new_x_max, new_y_max])

        else:
            # Simple bbox_shift perturbation
            x_min = max(0, x_min - random.randint(0, self.bbox_shift))
            x_max = min(W, x_max + random.randint(0, self.bbox_shift))
            y_min = max(0, y_min - random.randint(0, self.bbox_shift))
            y_max = min(H, y_max + random.randint(0, self.bbox_shift))
            bboxes_per_image = np.array([x_min, y_min, x_max, y_max])

        bboxes_per_image = np.clip(bboxes_per_image, 0, max(H, W))
        bboxes = np.repeat(bboxes_per_image[None, :], self.num_bboxes, axis=0)

        return (
            torch.tensor(img_1024).float(),
            torch.tensor(gt2D[None, :, :]).long(),
            torch.tensor(bboxes[bbox_idx]).float(),
            img_name,
        )


class NpyDatasetSeparateOrgans(Dataset):
    """
    Dataset for single-organ segmentation (urethra-focused).
    Supports enlarge_box and diagonal perturbation strategies.
    """
    def __init__(self, data_root, epsilon=0.1, num_bboxes=1, bbox_shift=0, enlarge_box=False):
        self.data_root = data_root
        self.gt_path = join(data_root, "urethra_gts")
        self.img_path = join(data_root, "imgs")
        self.gt_path_files = sorted(
            glob.glob(join(self.gt_path, "**/*.npy"), recursive=True)
        )
        self.gt_path_files = [
            file
            for file in self.gt_path_files
            if os.path.isfile(join(self.img_path, os.path.basename(file)))
        ]
        self.gt_path_files = self.gt_path_files[:1000]

        self.epsilon = epsilon
        self.num_bboxes = num_bboxes
        self.bbox_shift = bbox_shift
        self.enlarge_box = enlarge_box
        print(f"number of images: {len(self.gt_path_files)}")

    def __len__(self):
        return len(self.gt_path_files) * self.num_bboxes

    def __getitem__(self, index):
        img_idx = index // self.num_bboxes
        bbox_idx = index % self.num_bboxes

        # Load npy image (1024, 1024, 3), [0,1]
        img_name = os.path.basename(self.gt_path_files[img_idx])
        img_1024 = np.load(
            join(self.img_path, img_name), "r", allow_pickle=True
        )
        img_1024 = np.transpose(img_1024, (2, 0, 1))
        assert (
            np.max(img_1024) <= 1.0 and np.min(img_1024) >= 0.0
        ), "Image should be normalized to [0, 1]"
        
        gt = np.load(
            self.gt_path_files[img_idx], "r", allow_pickle=True
        )
        assert img_name == os.path.basename(self.gt_path_files[img_idx]), (
            "Image-GT name error: " + self.gt_path_files[img_idx]
        )
        label_ids = np.unique(gt)[1:]
        gt2D = np.uint8(gt == random.choice(label_ids.tolist()))
        assert np.max(gt2D) == 1 and np.min(gt2D) == 0.0, "Ground truth should be 0, 1"

        # Extract bounding box coordinates from gt2D mask
        y_indices, x_indices = np.where(gt2D > 0)
        x_min, x_max = np.min(x_indices), np.max(x_indices)
        y_min, y_max = np.min(y_indices), np.max(y_indices)

        H, W = gt2D.shape

        if self.enlarge_box:
            # Enlarge the box around its center
            width = x_max - x_min
            height = y_max - y_min

            epsilon_i = random.uniform(0, self.epsilon)
            scale = 1 + epsilon_i

            center_x = (x_min + x_max) / 2
            center_y = (y_min + y_max) / 2

            new_width = width * scale
            new_height = height * scale

            new_x_min = center_x - new_width / 2
            new_y_min = center_y - new_height / 2
            new_x_max = center_x + new_width / 2
            new_y_max = center_y + new_height / 2

            new_x_min = max(0, min(W, new_x_min))
            new_y_min = max(0, min(H, new_y_min))
            new_x_max = max(0, min(W, new_x_max))
            new_y_max = max(0, min(H, new_y_max))

            bboxes_per_image = np.array([
                new_x_min,
                new_y_min,
                new_x_max,
                new_y_max
            ])
        
        elif not self.enlarge_box and self.epsilon:
            # Calculate diagonal and apply perturbation
            diag = np.sqrt((x_max - x_min) ** 2 + (y_max - y_min) ** 2)
            epsilon_i = random.uniform(0, self.epsilon)
            new_diag = diag * (1 + epsilon_i)

            # Calculate new lower-left corner with perturbation
            epsilon_j = random.uniform(0, self.epsilon)
            new_x_min = x_min * (1 + epsilon_j)

            epsilon_k = random.uniform(0, self.epsilon)
            new_y_min = y_min * (1 + epsilon_k)

            # Adjust coordinates to ensure validity within bounds
            new_x_min = max(0, min(W, new_x_min))
            new_y_min = max(0, min(H, new_y_min))

            # Generate bounding box in (x_min, y_min, x_max, y_max)
            bboxes_per_image = np.array([
                new_x_min, 
                new_y_min, 
                new_x_min + new_diag, 
                new_y_min + new_diag
            ])

        else:
            x_min = max(0, x_min - random.randint(0, self.bbox_shift))
            x_max = min(W, x_max + random.randint(0, self.bbox_shift))
            y_min = max(0, y_min - random.randint(0, self.bbox_shift))
            y_max = min(H, y_max + random.randint(0, self.bbox_shift))

            bboxes_per_image = np.array([
                x_min,
                y_min,
                x_max,
                y_max
            ])

        bboxes_per_image = np.clip(bboxes_per_image, 0, max(H, W))
        bboxes = np.repeat(bboxes_per_image[None, :], self.num_bboxes, axis=0)

        return (
            torch.tensor(img_1024).float(),
            torch.tensor(gt2D[None, :, :]).long(),
            torch.tensor(bboxes[bbox_idx]).float(),
            img_name,
        )


class NpyDatasetOriginal(Dataset):
    """
    Original baseline dataset with simple bbox_shift perturbation.
    Uses single 'gts' folder structure.
    """
    def __init__(self, data_root, bbox_shift=20):
        self.data_root = data_root
        self.gt_path = join(data_root, "gts")
        self.img_path = join(data_root, "imgs")
        self.gt_path_files = sorted(
            glob.glob(join(self.gt_path, "**/*.npy"), recursive=True)
        )
        self.gt_path_files = [
            file
            for file in self.gt_path_files
            if os.path.isfile(join(self.img_path, os.path.basename(file)))
        ]
        self.bbox_shift = bbox_shift
        print(f"number of images: {len(self.gt_path_files)}")

    def __len__(self):
        return len(self.gt_path_files)

    def __getitem__(self, index):
        # load npy image (1024, 1024, 3), [0,1]
        img_name = os.path.basename(self.gt_path_files[index])
        img_1024 = np.load(
            join(self.img_path, img_name), "r", allow_pickle=True
        )
        img_1024 = np.transpose(img_1024, (2, 0, 1))
        assert (
            np.max(img_1024) <= 1.0 and np.min(img_1024) >= 0.0
        ), "image should be normalized to [0, 1]"
        
        gt = np.load(
            self.gt_path_files[index], "r", allow_pickle=True
        )
        assert img_name == os.path.basename(self.gt_path_files[index]), (
            "img gt name error" + self.gt_path_files[index]
        )
        label_ids = np.unique(gt)[1:]
        gt2D = np.uint8(
            gt == random.choice(label_ids.tolist())
        )
        assert np.max(gt2D) == 1 and np.min(gt2D) == 0.0, "ground truth should be 0, 1"
        
        y_indices, x_indices = np.where(gt2D > 0)
        x_min, x_max = np.min(x_indices), np.max(x_indices)
        y_min, y_max = np.min(y_indices), np.max(y_indices)
        
        # add perturbation to bounding box coordinates
        H, W = gt2D.shape
        x_min = max(0, x_min - random.randint(0, self.bbox_shift))
        x_max = min(W, x_max + random.randint(0, self.bbox_shift))
        y_min = max(0, y_min - random.randint(0, self.bbox_shift))
        y_max = min(H, y_max + random.randint(0, self.bbox_shift))
        bboxes = np.array([x_min, y_min, x_max, y_max])
        
        return (
            torch.tensor(img_1024).float(),
            torch.tensor(gt2D[None, :, :]).long(),
            torch.tensor(bboxes).float(),
            img_name,
        )

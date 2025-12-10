# -*- coding: utf-8 -*-
"""
train the image encoder and mask decoder
freeze prompt image encoder
"""

import numpy as np
import matplotlib.pyplot as plt
import os

join = os.path.join
from tqdm import tqdm
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import monai
from segment_anything import sam_model_registry
import torch.nn.functional as F
import argparse
import random
import math
from datetime import datetime
import shutil
import glob
import types

# set seeds
torch.manual_seed(2023)
torch.cuda.empty_cache()

os.environ["OMP_NUM_THREADS"] = "4"  # export OMP_NUM_THREADS=4
os.environ["OPENBLAS_NUM_THREADS"] = "4"  # export OPENBLAS_NUM_THREADS=4
os.environ["MKL_NUM_THREADS"] = "6"  # export MKL_NUM_THREADS=6
os.environ["VECLIB_MAXIMUM_THREADS"] = "4"  # export VECLIB_MAXIMUM_THREADS=4
os.environ["NUMEXPR_NUM_THREADS"] = "6"  # export NUMEXPR_NUM_THREADS=6

class NpyDataset(Dataset):
    def __init__(self, data_root, epsilon=0.1, num_bboxes=1, bbox_shift=0, use_urethra=True, use_prostate=True, slice_filter=None):
        self.data_root = data_root
        self.img_path = join(data_root, "imgs")
        self.epsilon = epsilon
        self.num_bboxes = num_bboxes
        self.bbox_shift = bbox_shift
        self.slice_filter = slice_filter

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

        # Apply slice filter if provided
        if self.slice_filter:
            self.gt_files = [(f, gt_type) for f, gt_type in self.gt_files if self.slice_filter in os.path.basename(f)]
            print(f"Applied slice filter '{self.slice_filter}': {len(self.gt_files)} files match")

        random.shuffle(self.gt_files)
        # self.gt_files = self.gt_files[:1000]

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
            # diag = np.sqrt((x_max - x_min) ** 2 + (y_max - y_min) ** 2)
            # epsilon_i = random.uniform(0, self.epsilon)
            # new_diag = diag * (1 + epsilon_i)
            # epsilon_j = random.uniform(0, self.epsilon)
            # epsilon_k = random.uniform(0, self.epsilon)
            # new_x_min = max(0, min(W, x_min * (1 + epsilon_j)))
            # new_y_min = max(0, min(H, y_min * (1 + epsilon_k)))
            # new_x_max = new_x_min + new_diag
            # new_y_max = new_y_min + new_diag
            # bboxes_per_image = np.array([new_x_min, new_y_min, new_x_max, new_y_max])
                # Original width/height
            w = x_max - x_min
            h = y_max - y_min

            # --- Random scaling ---
            scale = 1 + random.uniform(-self.epsilon, self.epsilon)   # scale can shrink or enlarge
            new_w = w * scale
            new_h = h * scale

            # --- Random shifting ---
            shift_x = random.uniform(-self.epsilon, self.epsilon) * w
            shift_y = random.uniform(-self.epsilon, self.epsilon) * h

            new_x_min = x_min + shift_x
            new_y_min = y_min + shift_y
            new_x_max = new_x_min + new_w
            new_y_max = new_y_min + new_h

            # --- Clamp to image boundaries ---
            new_x_min = max(0, min(W - 1, new_x_min))
            new_y_min = max(0, min(H - 1, new_y_min))
            new_x_max = max(0, min(W, new_x_max))
            new_y_max = max(0, min(H, new_y_max))

            bboxes_per_image = np.array([new_x_min, new_y_min, new_x_max, new_y_max])

        else:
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
        self.num_bboxes = num_bboxes  # Number of bounding boxes per image
        self.bbox_shift = bbox_shift
        self.enlarge_box = enlarge_box
        print(f"number of images: {len(self.gt_path_files)}")

    def __len__(self):
        # The length of the dataset is increased by the number of bounding boxes per image
        return len(self.gt_path_files) * self.num_bboxes

    def __getitem__(self, index):
        # Calculate which image the index corresponds to
        img_idx = index // self.num_bboxes  # Get the image index
        bbox_idx = index % self.num_bboxes  # Get which bounding box for this image

        # Load npy image (1024, 1024, 3), [0,1]
        img_name = os.path.basename(self.gt_path_files[img_idx])
        img_1024 = np.load(
            join(self.img_path, img_name), "r", allow_pickle=True
        )  # (1024, 1024, 3)
        # Convert the shape to (3, H, W)
        img_1024 = np.transpose(img_1024, (2, 0, 1))
        assert (
            np.max(img_1024) <= 1.0 and np.min(img_1024) >= 0.0
        ), "Image should be normalized to [0, 1]"
        gt = np.load(
            self.gt_path_files[img_idx], "r", allow_pickle=True
        )  # Multiple labels [0, 1,4,5...], (256,256)
        assert img_name == os.path.basename(self.gt_path_files[img_idx]), (
            "Image-GT name error: " + self.gt_path_files[img_idx]
        )
        label_ids = np.unique(gt)[1:]  # Get label ids excluding background
        gt2D = np.uint8(gt == random.choice(label_ids.tolist()))  # (256, 256)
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
            # epsilon_i = random.uniform(-self.epsilon, self.epsilon)
            epsilon_i = random.uniform(0, self.epsilon)
            new_diag = diag * (1 + epsilon_i)

            # Calculate new lower-left corner with perturbation
            # epsilon_j = random.uniform(-self.epsilon, self.epsilon)
            epsilon_j = random.uniform(0, self.epsilon)
            new_x_min = x_min * (1 + epsilon_j)

            # epsilon_k = random.uniform(-self.epsilon, self.epsilon)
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

        bboxes_per_image = np.clip(bboxes_per_image, 0, max(H, W))  # Clip values within image bounds

        # Duplicate this bounding box for each requested one
        bboxes = np.repeat(bboxes_per_image[None, :], self.num_bboxes, axis=0)

        # Return the output in the same format, each time for one bounding box
        return (
            torch.tensor(img_1024).float(),
            torch.tensor(gt2D[None, :, :]).long(),
            torch.tensor(bboxes[bbox_idx]).float(),  # Return only the bounding box corresponding to `bbox_idx`
            img_name,
        )



class NpyDatasetOriginal(Dataset):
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
        )  # (1024, 1024, 3)
        # convert the shape to (3, H, W)
        img_1024 = np.transpose(img_1024, (2, 0, 1))
        assert (
            np.max(img_1024) <= 1.0 and np.min(img_1024) >= 0.0
        ), "image should be normalized to [0, 1]"
        gt = np.load(
            self.gt_path_files[index], "r", allow_pickle=True
        )  # multiple labels [0, 1,4,5...], (256,256)
        assert img_name == os.path.basename(self.gt_path_files[index]), (
            "img gt name error" + self.gt_path_files[index] + self.npy_files[index]
        )
        label_ids = np.unique(gt)[1:]
        gt2D = np.uint8(
            gt == random.choice(label_ids.tolist())
        )  # only one label, (256, 256)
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

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-i",
        "--tr_npy_path",
        type=str,
        # default="path/to/dataset_protect/separate/us2/train",
        default="path/to/dataset_protect/combined/ready_to_use/train",
        help="path to training npy files; two subfolders: gts and imgs",
    )
    parser.add_argument("-task_name", type=str, default="PROTECT")
    parser.add_argument("-model_type", type=str, default="vit_b")
    parser.add_argument(
        "-checkpoint", type=str, default="../work_dir/SAM/sam_vit_b_01ec64.pth"
    )
    # parser.add_argument('-device', type=str, default='cuda:0')
    parser.add_argument(
        "--load_pretrain", type=bool, default=True, help="load pretrain model"
    )
    parser.add_argument("-pretrain_model_path", type=str, default="")
    parser.add_argument("-work_dir", type=str, default="../work_dir")
    # train
    parser.add_argument("-num_epochs", type=int, default=500)
    parser.add_argument("-batch_size", type=int, default=2)
    parser.add_argument("-num_workers", type=int, default=0)
    # Optimizer parameters
    parser.add_argument(
        "-weight_decay", type=float, default=0.01, help="weight decay (default: 0.01)"
    )
    parser.add_argument(
        "-lr", type=float, default=0.0001, metavar="LR", help="learning rate (absolute lr)"
    )
    parser.add_argument(
        "-use_wandb", type=bool, default=True, help="use wandb to monitor training"
    )
    parser.add_argument("-use_amp", action="store_true", default=False, help="use amp")
    parser.add_argument(
        "--resume", type=str, default="", help="Resuming training from checkpoint"
    )
    parser.add_argument("--device", type=str, default="cuda:0")

    # arguments for LoRA
    parser.add_argument("--lora_rank", type=int, default=8, help="Rank for LoRA adapters")
    parser.add_argument("--lora_alpha", type=int, default=16, help="Alpha for LoRA scaling")
    parser.add_argument("--lora_dropout", type=float, default=0.1, help="Dropout for LoRA")    
    parser.add_argument("--apply_lora_to_mlp", type=bool, default=True, help="Apply LoRA to MLPs")
    parser.add_argument("-slice_filter", type=str, default=None, help="Filter for slice type (e.g., '_V-' or '_L-')")

    args = parser.parse_args()

    try:
        run(args)
    except KeyboardInterrupt:
        print('Graceful Shutdown...')


class Adapter(nn.Module):
    def __init__(self, input_dim, bottleneck_dim=64):
        super(Adapter, self).__init__()
        self.down_project = nn.Linear(input_dim, bottleneck_dim)
        self.activation = nn.ReLU()
        self.up_project = nn.Linear(bottleneck_dim, input_dim)

    def forward(self, x):
        return self.up_project(self.activation(self.down_project(x)))


class LoRALinear(nn.Linear):
    """
    Linear layer with LoRA low-rank adapters.
    Compatible with nn.Linear's init and reset_parameters.
    """
    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.1,
        bias: bool = True,
    ):
        # Just store scalars before super().__init__
        if not isinstance(r, int) or r < 0:
            raise ValueError(f"LoRA rank 'r' must be a non-negative integer, got {r}")
        self.r = r
        self.lora_alpha = lora_alpha
        self._lora_dropout_p = lora_dropout  # temporary, used after init

        # Call parent (this creates weight, bias, and calls reset_parameters)
        super().__init__(in_features=in_features, out_features=out_features, bias=bias)

        # Now create LoRA layers/params safely
        self.lora_dropout = nn.Dropout(lora_dropout) if lora_dropout > 0 else nn.Identity()

        if self.r > 0:
            self.lora_A = nn.Parameter(torch.zeros((self.r, in_features)))
            self.lora_B = nn.Parameter(torch.zeros((out_features, self.r)))
            self.scaling = float(lora_alpha) / float(r)

            # Init LoRA weights
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)
        else:
            self.lora_A = None
            self.lora_B = None
            self.scaling = 0.0

        # Freeze pretrained weight
        self.weight.requires_grad = False
        if self.bias is not None:
            self.bias.requires_grad = False

    def reset_parameters(self):
        # Standard reset for Linear weights
        super().reset_parameters()
        # Reset LoRA params if they exist
        if hasattr(self, "lora_A") and self.lora_A is not None:
            # nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.normal_(self.lora_A, std=0.02)
        if hasattr(self, "lora_B") and self.lora_B is not None:
            nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor):
        out = super().forward(x)
        if self.r > 0 and self.lora_A is not None and self.lora_B is not None:
            delta = (self.lora_dropout(x) @ self.lora_A.T @ self.lora_B.T) * self.scaling
            out = out + delta
        return out


def replace_with_lora(module, args, proj_names=("q_proj", "k_proj", "v_proj", "out_proj")):
    """
    Replace specific projection attributes on `module` with LoRALinear.
    It is tolerant if a proj name does not exist.
    """
    for proj_name in proj_names:
        proj = getattr(module, proj_name, None)
        # print('Proj: ', proj)
        if proj is None:
            continue

        # Ensure the attribute looks like a Linear (has in_features/out_features)
        in_f = getattr(proj, "in_features", None)
        out_f = getattr(proj, "out_features", None)
        if in_f is None or out_f is None:
            # skip non-linear-like objects
            continue

        new_proj = LoRALinear(
            in_features=in_f,
            out_features=out_f,
            r=getattr(args, "lora_rank"),
            lora_alpha=getattr(args, "lora_alpha"),
            lora_dropout=getattr(args, "lora_dropout"),
            bias=(proj.bias is not None),
        )

        # Copy pre-trained weights/bias if present
        new_proj.weight.data.copy_(proj.weight.data)
        if proj.bias is not None:
            new_proj.bias.data.copy_(proj.bias.data)

        setattr(module, proj_name, new_proj)


def apply_lora_to_transformer(transformer, args):
    """
    Apply LoRA to the transformer in a compact, readable way.
    Expects transformer.layers to be iterable and each layer to have
    attributes self_attn, cross_attn_token_to_image, cross_attn_image_to_token (if present).
    """
    for layer in transformer.layers:
        # for attn_attr in ("self_attn", "cross_attn_token_to_image", "cross_attn_image_to_token"):
        #     attn_mod = getattr(layer, attn_attr, None)
        #     # print('Attn Mod: ', attn_mod)
        #     if attn_mod is None:
        #         continue
        #     replace_with_lora(attn_mod, args)

        # Optional: apply to MLP layers if requested in args
        # if getattr(args, "apply_lora_to_mlp", True):
        mlp_mod = getattr(layer, "mlp", None)
        print('MLP Mod: ', mlp_mod)
        if mlp_mod is not None:
            replace_with_lora(mlp_mod, args, proj_names=("lin1", "lin2"))



class MedSAM(nn.Module):
    def __init__(
        self,
        image_encoder,
        mask_decoder,
        prompt_encoder,
    ):
        super().__init__()
        self.image_encoder = image_encoder
        self.mask_decoder = mask_decoder
        self.prompt_encoder = prompt_encoder
        # freeze prompt encoder 
        for param in self.prompt_encoder.parameters():
            param.requires_grad = False
        # freeze image encoder - unfreezing by requires_grad = True
        for param in self.image_encoder.parameters():
            param.requires_grad = False
        # Unfreeze last 2-4 blocks of image encoder
        # for block in self.image_encoder.blocks[-2:]:  # Adjust range as needed
        #     for param in block.parameters():
        #         param.requires_grad = True
        
        # unfreeze only mlp layers in mask decoder
        for param in self.mask_decoder.parameters():
            param.requires_grad = False
            

    def forward(self, image, box):
        image_embedding = self.image_encoder(image)  # (B, 256, 64, 64)
        # do not compute gradients for prompt encoder
        with torch.no_grad():
            box_torch = torch.as_tensor(box, dtype=torch.float32, device=image.device)
            if len(box_torch.shape) == 2:
                box_torch = box_torch[:, None, :]  # (B, 1, 4)

            sparse_embeddings, dense_embeddings = self.prompt_encoder(
                points=None,
                boxes=box_torch,
                masks=None,
            )
        low_res_masks, _ = self.mask_decoder(
            image_embeddings=image_embedding,  # (B, 256, 64, 64)
            image_pe=self.prompt_encoder.get_dense_pe(),  # (1, 256, 64, 64)
            sparse_prompt_embeddings=sparse_embeddings,  # (B, 2, 256)
            dense_prompt_embeddings=dense_embeddings,  # (B, 256, 64, 64)
            multimask_output=False,
        )
        ori_res_masks = F.interpolate(
            low_res_masks,
            size=(image.shape[2], image.shape[3]),
            mode="bilinear",
            align_corners=False,
        )
        return ori_res_masks


def run(args):
    # device = args.device

    run_id = datetime.now().strftime("%Y%m%d-%H%M")
    # model_save_path = join(args.work_dir, args.task_name + "-" + run_id)
    model_save_path = join(args.work_dir, os.path.basename(__file__).replace(".py", "") + "-" + run_id)
    device = torch.device(args.device)

    if args.use_wandb:
        import wandb

        wandb.login()
        wandb.init(
            # project=args.task_name,
            project=os.path.basename(__file__).replace(".py", ""),
            config={
                "lr": args.lr,
                "batch_size": args.batch_size,
                "data_path": args.tr_npy_path,
                "model_type": args.model_type,
            },
        )

    os.makedirs(model_save_path, exist_ok=True)
    shutil.copyfile(
        __file__, join(model_save_path, run_id + "_" + os.path.basename(__file__))
    )

    sam_model = sam_model_registry[args.model_type](checkpoint=args.checkpoint)

    print("File: ", __file__)

    # print('IE:\n', sam_model.image_encoder.blocks)
    # print('MD:\n', sam_model.mask_decoder)
    # exit()

    # Modify the mask decoder's transformer to add adapters and residuals after each layer
    transformer = sam_model.mask_decoder.transformer
    # transformer = sam_model.image_encoder.blocks
    
    # uncomment next line to apply LoRA
    apply_lora_to_transformer(transformer, args)
    # print(next(transformer.layers[0].self_attn.q_proj.parameters()).shape)

    lora_params = sum(p.numel() for name, p in sam_model.named_parameters() if 'lora' in name.lower())
    print(f"LoRA params inserted: {lora_params}")

    medsam_model = MedSAM(
        image_encoder=sam_model.image_encoder,
        mask_decoder=sam_model.mask_decoder,
        prompt_encoder=sam_model.prompt_encoder,
    ).to(device)

    # Freeze all parameters and unfreeze only the LoRA for parameter-efficient fine-tuning
    # for param in medsam_model.parameters():
    #     param.requires_grad = False

    for name, param in medsam_model.named_parameters():
        if 'lora' in name.lower(): # match both lora_A and lora_B
            param.requires_grad = True

    medsam_model.train()

    print(
        "Number of total parameters: ",
        sum(p.numel() for p in medsam_model.parameters()),
    )  # 93735472
    print(
        "Number of trainable parameters: ",
        sum(p.numel() for p in medsam_model.parameters() if p.requires_grad),
    )  # Should be smaller

    # exit()
    
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, medsam_model.parameters()), 
        lr=args.lr, 
        weight_decay=args.weight_decay
    )
    print(
        "Number of optimized parameters: ",
        sum(p.numel() for p in medsam_model.parameters() if p.requires_grad),
    )  # 93729252

    seg_loss = monai.losses.DiceLoss(sigmoid=True, squared_pred=True, reduction="mean")
    # cross entropy loss
    ce_loss = nn.BCEWithLogitsLoss(reduction="mean")

    num_epochs = args.num_epochs
    iter_num = 0
    losses = []
    best_loss = 1e10
    train_dataset = NpyDataset(args.tr_npy_path, epsilon=0.1, num_bboxes=1, slice_filter=args.slice_filter)
    # data_root, epsilon=0.1, num_bboxes=1, bbox_shift=0, use_urethra=True, use_prostate=True, slice_filter=None)
    
    print("Number of training samples: ", len(train_dataset))
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    start_epoch = 0
    if args.resume is not None:
        if os.path.isfile(args.resume):
            ## Map model to be loaded to specified single GPU
            checkpoint = torch.load(args.resume, map_location=device)
            start_epoch = checkpoint["epoch"] + 1
            medsam_model.load_state_dict(checkpoint["model"])
            optimizer.load_state_dict(checkpoint["optimizer"])
    if args.use_amp:
        scaler = torch.cuda.amp.GradScaler()

    for epoch in range(start_epoch, num_epochs):
        epoch_loss = 0
        for step, (image, gt2D, boxes, _) in enumerate(tqdm(train_dataloader)):
            optimizer.zero_grad()
            boxes_np = boxes.detach().cpu().numpy()
            image, gt2D = image.to(device), gt2D.to(device)
            if args.use_amp:
                ## AMP
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    medsam_pred = medsam_model(image, boxes_np)
                    loss = seg_loss(medsam_pred, gt2D) + ce_loss(
                        medsam_pred, gt2D.float()
                    )
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
            else:
                medsam_pred = medsam_model(image, boxes_np)
                loss = seg_loss(medsam_pred, gt2D) + ce_loss(medsam_pred, gt2D.float())
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()

            epoch_loss += loss.item()
            iter_num += 1

        epoch_loss /= step
        losses.append(epoch_loss)
        if args.use_wandb:
            wandb.log({"epoch_loss": epoch_loss})
        print(
            f'Time: {datetime.now().strftime("%Y%m%d-%H%M")}, Epoch: {epoch}, Loss: {epoch_loss}'
        )
        ## save the latest model
        checkpoint = {
            "model": medsam_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
        }
        torch.save(checkpoint, join(model_save_path, "medsam_model_latest.pth"))
        ## save the best model
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            checkpoint = {
                "model": medsam_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
            }
            torch.save(checkpoint, join(model_save_path, "medsam_model_best.pth"))


        plt.plot(losses)
        plt.title("Dice + Cross Entropy Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        # plt.savefig(join(model_save_path, args.task_name + "train_loss.png"))
        plt.savefig(join(args.work_dir, os.path.basename(__file__).replace(".py", "") + "_train_loss.png"))
        plt.close()


if __name__ == "__main__":
    print('executing main function')
    main()
    print('done')
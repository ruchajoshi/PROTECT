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
from datetime import datetime
import shutil
import glob

# set seeds
torch.manual_seed(2023)
torch.cuda.empty_cache()

os.environ["OMP_NUM_THREADS"] = "4"  # export OMP_NUM_THREADS=4
os.environ["OPENBLAS_NUM_THREADS"] = "4"  # export OPENBLAS_NUM_THREADS=4
os.environ["MKL_NUM_THREADS"] = "6"  # export MKL_NUM_THREADS=6
os.environ["VECLIB_MAXIMUM_THREADS"] = "4"  # export VECLIB_MAXIMUM_THREADS=4
os.environ["NUMEXPR_NUM_THREADS"] = "6"  # export NUMEXPR_NUM_THREADS=6


class NpyDataset(Dataset):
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
            diag = np.sqrt((x_max - x_min) ** 2 + (y_max - y_min) ** 2)
            epsilon_i = random.uniform(0, self.epsilon)
            new_diag = diag * (1 + epsilon_i)
            epsilon_j = random.uniform(0, self.epsilon)
            epsilon_k = random.uniform(0, self.epsilon)
            new_x_min = max(0, min(W, x_min * (1 + epsilon_j)))
            new_y_min = max(0, min(H, y_min * (1 + epsilon_k)))
            new_x_max = new_x_min + new_diag
            new_y_max = new_y_min + new_diag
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
        "-checkpoint", type=str, default="work_dir/SAM/sam_vit_b_01ec64.pth"
    )
    parser.add_argument(
        "--load_pretrain", type=bool, default=True, help="load pretrain model"
    )
    parser.add_argument("-pretrain_model_path", type=str, default="")
    parser.add_argument("-work_dir", type=str, default="./work_dir")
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
    args = parser.parse_args()

    try:
        run(args)
    except KeyboardInterrupt:
        print('Graceful Shutdown...')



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
    model_save_path = join(args.work_dir, args.task_name + "-" + run_id)
    device = torch.device(args.device)

    if args.use_wandb:
        import wandb

        wandb.login()
        wandb.init(
            project=args.task_name,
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
    medsam_model = MedSAM(
        image_encoder=sam_model.image_encoder,
        mask_decoder=sam_model.mask_decoder,
        prompt_encoder=sam_model.prompt_encoder,
    ).to(device)
    medsam_model.train()

    print(
        "Number of total parameters: ",
        sum(p.numel() for p in medsam_model.parameters()),
    )  # 93735472
    print(
        "Number of trainable parameters: ",
        sum(p.numel() for p in medsam_model.parameters() if p.requires_grad),
    )  # 93729252

    img_mask_encdec_params = list(medsam_model.image_encoder.parameters()) + list(
        medsam_model.mask_decoder.parameters()
    )
    optimizer = torch.optim.AdamW(
        img_mask_encdec_params, lr=args.lr, weight_decay=args.weight_decay
    )
    print(
        "Number of image encoder and mask decoder parameters: ",
        sum(p.numel() for p in img_mask_encdec_params if p.requires_grad),
    )  # 93729252
    seg_loss = monai.losses.DiceLoss(sigmoid=True, squared_pred=True, reduction="mean")
    ce_loss = nn.BCEWithLogitsLoss(reduction="mean")
    
    num_epochs = args.num_epochs
    iter_num = 0
    losses = []
    best_loss = 1e10
    train_dataset = NpyDataset(args.tr_npy_path, epsilon=0.1, num_bboxes=1)
    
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
        plt.savefig(join(model_save_path, args.task_name + "train_loss.png"))
        plt.close()


if __name__ == "__main__":
    print('executing main function')
    main()
    print('done')
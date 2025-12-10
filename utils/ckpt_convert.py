# -*- coding: utf-8 -*-
import torch

sam_ckpt_path = "work_dir/SAM/sam_vit_b_01ec64.pth"
medsam_ckpt_path = "work_dir/PROTECT-20251015-1321/medsam_model_best.pth"
save_path = "work_dir/MedSAM/medsam_ft_type_temp4.pth"
multi_gpu_ckpt = False  # set as True if the model is trained with multi-gpu

sam_ckpt = torch.load(sam_ckpt_path)
medsam_ckpt = torch.load(medsam_ckpt_path)
sam_keys = sam_ckpt.keys()

for key in sam_keys:
    if not multi_gpu_ckpt:
        sam_ckpt[key] = medsam_ckpt["model"][key]
    else:
        sam_ckpt[key] = medsam_ckpt["model"]["module." + key]
print('Checkpoint conversion complete!')
torch.save(sam_ckpt, save_path)

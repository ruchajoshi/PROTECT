# -*- coding: utf-8 -*-
import torch

lora_ckpt_path = "work_dir/md_transformer_lora-20251108-2351/medsam_model_best.pth" 
merged_ckpt_path = "work_dir/md_transformer_lora-20251108-2351/medsam_model_merged.pth"

# load checkpoint
ckpt = torch.load(lora_ckpt_path, map_location="cpu")
state_dict = ckpt["model"] if "model" in ckpt else ckpt

# identify lora keys
lora_keys = [k for k in state_dict.keys() if "lora_" in k.lower()]
print(f"Found {len(lora_keys)//2} LoRA layers to merge.")

merged_state = state_dict.copy()

# hardcore scaling from lora args (alpha/rank)
lora_alpha = 16
rank = 8
scale = lora_alpha / rank
print(f'Using scaling factor: {scale}')


print(state_dict.keys())

# merge lora into base weights
num_merged = 0
for key in list(state_dict.keys()):
    if key.endswith("lora_A"):
        # derive paired keys
        base_key = key.replace("lora_A", "weight")
        lora_B_key = key.replace("lora_A", "lora_B")

        print(base_key, lora_B_key)

        # check if base weight exists
        if base_key not in state_dict:
            print(f"Warning: Base key not found in LoRA layer: {base_key}, skipping.")
            continue
        
        lora_A = state_dict[key]
        lora_B = state_dict[lora_B_key]

        # compute delta: lora_B @ lora_A * scale
        delta = torch.matmul(lora_B, lora_A) * scale

        # perform in-place LoRA merge
        merged_state[base_key] = state_dict[base_key] + delta
        num_merged += 1

        # cleanup
        merged_state.pop(key, None)
        merged_state.pop(lora_B_key, None)

        # print(f"Merged layer: {key} (delta shape: {delta.shape})")

# Verify: No LoRA keys left
remaining_lora = [k for k in merged_state.keys() if "lora_" in k.lower()]
if remaining_lora:
    print(f"Warning: {len(remaining_lora)} LoRA keys remain: {remaining_lora[:3]}...")  # Truncate for brevity
else:
    print("Cleanup successful: No LoRA keys left.")

print("LoRA merge complete. New weights integrated into base parameters.")

# save merged checkpoint
ckpt["model"] = merged_state
torch.save(ckpt, merged_ckpt_path)
print(f"Saved merged checkpoint to: {merged_ckpt_path}")
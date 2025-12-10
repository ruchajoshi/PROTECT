# -*- coding: utf-8 -*-
"""
Utility functions for LoRA (Low-Rank Adaptation) operations.
Extracted from finetune.py for reusability.
"""

import torch
import torch.nn as nn
import math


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
    
    Args:
        module: The module to modify (e.g., attention module)
        args: Arguments object with lora_rank, lora_alpha, lora_dropout attributes
        proj_names: Tuple of projection names to replace
    """
    for proj_name in proj_names:
        proj = getattr(module, proj_name, None)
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
            r=getattr(args, "lora_rank", 8),
            lora_alpha=getattr(args, "lora_alpha", 16),
            lora_dropout=getattr(args, "lora_dropout", 0.1),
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
    
    Args:
        transformer: Transformer module with layers attribute
        args: Arguments object with apply_lora_to_mlp, lora_rank, lora_alpha, lora_dropout
    """
    for layer in transformer.layers:
        # Optional: apply to MLP layers if requested in args
        if getattr(args, "apply_lora_to_mlp", True):
            mlp_mod = getattr(layer, "mlp", None)
            if mlp_mod is not None:
                replace_with_lora(mlp_mod, args, proj_names=("lin1", "lin2"))


class Adapter(nn.Module):
    """
    Bottleneck adapter layer for parameter-efficient fine-tuning.
    """
    def __init__(self, input_dim, bottleneck_dim=64):
        super(Adapter, self).__init__()
        self.down_project = nn.Linear(input_dim, bottleneck_dim)
        self.activation = nn.ReLU()
        self.up_project = nn.Linear(bottleneck_dim, input_dim)

    def forward(self, x):
        return self.up_project(self.activation(self.down_project(x)))

# Copyright (c) 2025 Robert Bosch GmbH
# SPDX-License-Identifier: AGPL-3.0

"""Model components used by DAAS training and evaluation."""

import torch
from torch import nn
from torch.nn import functional as F


class LinearLayer(nn.Module):
    """Project multi-scale visual tokens into the CLIP text embedding space."""

    def __init__(self, dim_in, dim_out, k, model):
        super().__init__()
        if "ViT" in model:
            self.fc = nn.ModuleList([nn.Linear(dim_in, dim_out) for _ in range(k)])
        else:
            self.fc = nn.ModuleList(
                [nn.Linear(dim_in * 2 ** (i + 2), dim_out) for i in range(k)]
            )

    def forward(self, tokens):
        for i in range(len(tokens)):
            if len(tokens[i].shape) == 3:
                tokens[i] = self.fc[i](tokens[i][:, 1:, :])
            else:
                b, c, h, w = tokens[i].shape
                tokens[i] = self.fc[i](tokens[i].view(b, c, -1).permute(0, 2, 1).contiguous())
        return tokens


class PostVCP(nn.Module):
    """Training-only visual-context prompt module.

    The module receives class-wise text features in the format used by the
    prompt encoders, attends to dense visual patch tokens, and returns a
    text-feature tensor with the same layout. It is trained together with the
    lightweight visual projection layer and is not required by the default
    inference scripts.
    """

    def __init__(self, dim_v=1024, dim_t=768, num_heads=8):
        super().__init__()
        self.dim_v = dim_v
        self.dim_t = dim_t
        self.num_heads = num_heads

        self.q_proj = nn.Conv1d(dim_t, dim_t, kernel_size=1)
        self.k_proj = nn.Linear(dim_v, dim_t)
        self.v_proj = nn.Linear(dim_v, dim_t)
        self.out_proj = nn.Conv1d(dim_t, dim_t, kernel_size=1)

        self.norm_text = nn.LayerNorm(dim_t)
        self.norm_visual = nn.LayerNorm(dim_v)
        self.temperature = nn.Parameter(torch.tensor(0.01), requires_grad=False)
        self.scale = (dim_t // num_heads) ** -0.5

        self._initialize_weights()
        for param in self.parameters():
            param.requires_grad = True

    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv1d)):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, text_features: torch.Tensor, visual_tokens: torch.Tensor) -> torch.Tensor:
        """Refine text features using patch-level visual context.

        Args:
            text_features: Text features with shape ``(B, D_t, C)``.
            visual_tokens: Patch features with shape ``(B, L, D_v)``.

        Returns:
            Optimized text features with shape ``(B, D_t, C)``.
        """
        batch_size, _, num_classes = text_features.shape
        visual_batch, num_patches, _ = visual_tokens.shape
        assert batch_size == visual_batch, (
            f"Batch size mismatch: {batch_size} vs {visual_batch}"
        )

        text_tokens = text_features.permute(0, 2, 1)
        text_tokens = self.norm_text(text_tokens)
        visual_tokens = self.norm_visual(visual_tokens)

        query = self.q_proj(text_tokens.permute(0, 2, 1)).permute(0, 2, 1)
        head_dim = self.dim_t // self.num_heads
        query = query.view(batch_size, num_classes, self.num_heads, head_dim)
        query = query.permute(0, 2, 1, 3)

        key = self.k_proj(visual_tokens)
        value = self.v_proj(visual_tokens)
        key = key.view(batch_size, num_patches, self.num_heads, head_dim).permute(0, 2, 1, 3)
        value = value.view(batch_size, num_patches, self.num_heads, head_dim).permute(0, 2, 1, 3)

        attention_scores = torch.matmul(query, key.transpose(-2, -1)) * self.scale
        attention_scores = torch.clamp(attention_scores, min=-10.0, max=10.0)
        attention_weights = F.softmax(attention_scores / self.temperature, dim=-1)

        attended = torch.matmul(attention_weights, value)
        attended = attended.permute(0, 2, 1, 3).contiguous()
        attended = attended.view(batch_size, num_classes, self.dim_t)

        output = text_tokens + attended
        output = self.out_proj(output.permute(0, 2, 1))
        output = output.permute(0, 2, 1)
        output = F.layer_norm(output, (self.dim_t,))

        optimized_text = output.permute(0, 2, 1)
        optimized_text = optimized_text / optimized_text.norm(dim=1, keepdim=True)
        return optimized_text

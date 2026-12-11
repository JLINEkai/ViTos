# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2026 ViToS contributors
# SPDX-License-Identifier: Apache-2.0
"""Cosine nearest-neighbor aggregation of dropped visual tokens."""

import math

import torch
import torch.nn.functional as F


@torch.no_grad()
def token_merging(image_embeds, keep_indices, scaling=1.0, chunk_size=1024):
    """Merge dropped tokens into their nearest retained token and average.

    Retained tokens have weight `scaling`; each assigned token has weight one.
    Output follows sorted original token indices. Float32 accumulation and
    chunked similarity computation avoid a full dropped-by-kept allocation.
    """
    if image_embeds.ndim != 2 or not image_embeds.is_floating_point() or not image_embeds.numel():
        raise ValueError("image_embeds must be a non-empty floating tensor [tokens, hidden].")
    if not torch.isfinite(image_embeds).all():
        raise ValueError("Visual features must be finite.")
    if not math.isfinite(scaling) or scaling <= 0 or chunk_size < 1:
        raise ValueError("scaling and chunk_size must be positive.")
    indices = torch.as_tensor(keep_indices, device=image_embeds.device)
    if indices.ndim != 1 or not indices.numel() or indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("keep_indices must be a non-empty integer vector.")
    if indices.min() < 0 or indices.max() >= len(image_embeds) or indices.unique().numel() != indices.numel():
        raise ValueError("Keep indices must be unique and within the original sequence.")
    indices = indices.long().sort().values
    mask = torch.ones(len(image_embeds), dtype=torch.bool, device=image_embeds.device)
    mask[indices] = False
    kept = image_embeds[indices]
    if not mask.any():
        return kept.clone()
    others = image_embeds[mask].float()
    kept_norm = F.normalize(kept.float(), dim=1)
    sums = kept.float() * scaling
    counts = torch.full((len(kept),), scaling, device=kept.device, dtype=torch.float32)
    for chunk in others.split(chunk_size):
        nearest = (F.normalize(chunk, dim=1) @ kept_norm.T).argmax(dim=1)
        sums.index_add_(0, nearest, chunk)
        counts.index_add_(0, nearest, torch.ones(len(chunk), device=kept.device))
    return (sums / counts[:, None]).to(image_embeds.dtype)

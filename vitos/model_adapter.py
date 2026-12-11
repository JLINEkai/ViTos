# Copyright 2026 ViToS contributors
# SPDX-License-Identifier: Apache-2.0
"""Instance-scoped cached-feature adapter for Transformers 4.52.3 Qwen2.5-VL.

The native model still performs image-token insertion, multimodal RoPE, and
autoregressive decoding. Only the visual encoder call is replaced temporarily.
This context is intended for sequential inference, not concurrent use of a model.
"""

from contextlib import contextmanager
from types import MethodType

import torch

from .grounding import validate_grid


def get_visual_encoder(model):
    if getattr(model.config, "model_type", None) != "qwen2_5_vl":
        raise ValueError("This adapter supports Qwen2.5-VL models only.")
    visual = getattr(getattr(model, "model", None), "visual", None)
    if visual is None:
        raise ValueError("Expected the Transformers 4.52.3 model.model.visual interface.")
    return visual


def make_visual_inputs(input_ids, image_token_id, image_embeds, image_grid_thw, merge_size=2):
    """Replace a single contiguous image-token span with the sparse token count."""
    mh, mw = validate_grid(image_grid_thw, merge_size)
    if image_embeds.ndim != 2 or len(image_embeds) != mh * mw:
        raise ValueError("Feature count does not match the compact image grid.")
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError("Inference supports batch size one.")
    positions = (input_ids[0] == image_token_id).nonzero().flatten()
    if not len(positions) or positions[-1] - positions[0] + 1 != len(positions):
        raise ValueError("Expected exactly one contiguous image-token span.")
    start, end = int(positions[0]), int(positions[-1]) + 1
    ids = torch.cat((input_ids[:, :start], input_ids.new_full((1, len(image_embeds)), image_token_id),
                     input_ids[:, end:]), dim=1)
    # A sentinel enables the native multimodal branch; the adapter consumes
    # cached embeddings and never interprets these values as image patches.
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids),
            "pixel_values": image_embeds.new_zeros((1, 1)),
            "image_grid_thw": torch.as_tensor(image_grid_thw, device=ids.device).long()}


@contextmanager
def cached_visual_features(model, image_embeds, image_grid_thw):
    """Supply cached post-merger features and restore the encoder even on failure."""
    visual = get_visual_encoder(model)
    merge_size = model.config.vision_config.spatial_merge_size
    mh, mw = validate_grid(image_grid_thw, merge_size)
    hidden = model.get_input_embeddings().weight.shape[1]
    if image_embeds.shape != (mh * mw, hidden) or not torch.isfinite(image_embeds).all():
        raise ValueError("Cached feature shape or values are invalid for this model/grid.")
    previous = visual.__dict__.get("forward")
    had_override = "forward" in visual.__dict__
    calls = {"count": 0}

    def forward(_self, hidden_states, grid_thw, **kwargs):
        expected = torch.as_tensor(image_grid_thw, device=grid_thw.device)
        if not torch.equal(grid_thw, expected):
            raise ValueError("The generation grid differs from the cached-feature grid.")
        calls["count"] += 1
        return image_embeds

    visual.forward = MethodType(forward, visual)
    try:
        yield calls
    finally:
        if had_override:
            visual.forward = previous
        else:
            del visual.forward

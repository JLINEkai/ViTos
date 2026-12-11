# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2026 ViToS contributors
# SPDX-License-Identifier: Apache-2.0
"""Grounding utilities extracted and adapted from the ViToS research implementation."""

import json
import math
import re

import torch


def validate_box(box):
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise ValueError("A box must contain four normalized coordinates.")
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in box):
        raise ValueError("Box coordinates must be numbers.")
    box = [float(x) for x in box]
    if not all(math.isfinite(x) and 0 <= x <= 1 for x in box):
        raise ValueError("Box coordinates must be finite and in [0, 1].")
    x1, y1, x2, y2 = box
    if x1 >= x2 or y1 >= y2:
        raise ValueError("A box must have positive width and height.")
    return box


def extract_bboxes(text):
    """Parse exactly one <bbox> JSON block; return [] for malformed output.

    Multiple valid boxes are returned in their original order. Selection uses
    the first box, matching the current research inference path.
    """
    blocks = re.findall(r"<bbox>(.*?)</bbox>", text, flags=re.DOTALL)
    if len(blocks) != 1:
        return []
    try:
        boxes = json.loads(blocks[0])
        if not isinstance(boxes, list) or not boxes:
            return []
        return [validate_box(box) for box in boxes]
    except (ValueError, TypeError):
        return []


def validate_grid(image_grid_thw, merge_size=2):
    grid = torch.as_tensor(image_grid_thw)
    if merge_size < 1 or grid.shape != (1, 3):
        raise ValueError("Expected one image grid of shape [1, 3] and a positive merge size.")
    if not torch.isfinite(grid).all() or not torch.equal(grid, grid.long()):
        raise ValueError("Grid dimensions must be finite integers.")
    t, h, w = grid[0].tolist()
    if t != 1 or h <= 0 or w <= 0 or h % merge_size or w % merge_size:
        raise ValueError("Only a single still image with divisible spatial dimensions is supported.")
    return int(h) // merge_size, int(w) // merge_size


def map_bbox_to_tokens(box, image_grid_thw, min_token_count=400, expand_margin=8, merge_size=2):
    """Select an inclusive rectangle on the post-merger visual grid.

    If its token count is below the threshold, expand each edge once by
    expand_margin tokens, clipping to the image. This is a trigger, not a
    guarantee that at least min_token_count tokens will remain. The output
    grid represents the compact rectangle; indices retain row-major order.
    """
    if min_token_count < 0 or expand_margin < 0:
        raise ValueError("Expansion settings must be non-negative.")
    x1, y1, x2, y2 = validate_box(box)
    mh, mw = validate_grid(image_grid_thw, merge_size)
    left, top = min(int(x1 * mw), mw - 1), min(int(y1 * mh), mh - 1)
    right, bottom = min(int(x2 * mw), mw - 1), min(int(y2 * mh), mh - 1)
    if (right - left + 1) * (bottom - top + 1) < min_token_count:
        left, top = max(0, left - expand_margin), max(0, top - expand_margin)
        right, bottom = min(mw - 1, right + expand_margin), min(mh - 1, bottom + expand_margin)
    indices = torch.tensor([y * mw + x for y in range(top, bottom + 1)
                            for x in range(left, right + 1)], dtype=torch.long)
    grid = torch.tensor([[1, (bottom - top + 1) * merge_size,
                          (right - left + 1) * merge_size]], dtype=torch.long)
    return indices, grid

# Copyright 2026 ViToS contributors
# SPDX-License-Identifier: Apache-2.0
"""Sequential full-image localization followed by token-sparse reasoning."""

from importlib.resources import files

import torch

from .grounding import extract_bboxes, map_bbox_to_tokens, validate_grid
from .model_adapter import cached_visual_features, get_visual_encoder, make_visual_inputs
from .token_merging import token_merging


def format_question(question, options):
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string.")
    if (not isinstance(options, list) or not 2 <= len(options) <= 26
            or any(not isinstance(x, str) or not x.strip() for x in options)):
        raise ValueError("options must contain 2–26 non-empty strings.")
    return question.strip() + "\n" + "\n".join(f"{chr(65 + i)}. {text}" for i, text in enumerate(options))


def render_prompt(kind, question):
    if kind not in ("localization", "reasoning"):
        raise ValueError("Unknown prompt kind.")
    return files("vitos").joinpath("prompts", f"{kind}.txt").read_text(encoding="utf-8").format(question=question)


class ViToSInference:
    def __init__(self, model_path, device="cuda", dtype="bfloat16", min_pixels=262144,
                 max_pixels=4194304, min_token_count=400, expand_margin=8, max_new_tokens=1024):
        import transformers
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        if transformers.__version__ != "4.52.3":
            raise RuntimeError("This release targets transformers==4.52.3; install the pinned requirements.")
        if min_pixels <= 0 or max_pixels < min_pixels or min_token_count < 0 or expand_margin < 0 or max_new_tokens < 1:
            raise ValueError("Invalid image, expansion, or generation limits.")
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; use --device cpu --dtype float32 for small models.")
        self.processor = AutoProcessor.from_pretrained(model_path, min_pixels=min_pixels, max_pixels=max_pixels)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path, torch_dtype=getattr(torch, dtype), attn_implementation="sdpa"
        ).to(self.device).eval()
        get_visual_encoder(self.model)
        self.merge_size = int(self.model.config.vision_config.spatial_merge_size)
        self.min_token_count = min_token_count
        self.expand_margin = expand_margin
        self.max_new_tokens = max_new_tokens

    def _chat(self, kind, question):
        return self.processor.apply_chat_template([
            {"role": "user", "content": [{"type": "image"},
             {"type": "text", "text": render_prompt(kind, question)}]}
        ], tokenize=False, add_generation_prompt=True)

    @torch.inference_mode()
    def _generate(self, prompt_ids, embeds, grid):
        inputs = make_visual_inputs(prompt_ids, self.model.config.image_token_id, embeds, grid, self.merge_size)
        with cached_visual_features(self.model, embeds, grid) as state:
            generated = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                            do_sample=False, num_beams=1, num_return_sequences=1,
                                            use_cache=True, return_dict_in_generate=False)
            if state["count"] != 1:
                raise RuntimeError("Expected one cached-feature insertion during generation prefill.")
        response_ids = generated[0, inputs["input_ids"].shape[1]:]
        return self.processor.tokenizer.decode(response_ids, skip_special_tokens=True)

    @torch.inference_mode()
    def predict(self, image, question, options):
        """Run one localization and one reasoning response; never uses a gold bbox/answer."""
        question_text = format_question(question, options)
        prepared = self.processor(text=[self._chat("localization", question_text)],
                                  images=[image.convert("RGB")], return_tensors="pt").to(self.device)
        grid = prepared["image_grid_thw"]
        mh, mw = validate_grid(grid, self.merge_size)
        visual = get_visual_encoder(self.model)
        features = visual(prepared["pixel_values"].to(dtype=visual.dtype), grid_thw=grid)
        if features.ndim != 2 or len(features) != mh * mw:
            raise ValueError("Encoder feature count differs from the processor grid.")
        localization = self._generate(prepared["input_ids"], features, grid)
        boxes = extract_bboxes(localization)
        fallback = None
        if boxes:
            indices, sparse_grid = map_bbox_to_tokens(boxes[0], grid, self.min_token_count,
                                                      self.expand_margin, self.merge_size)
            sparse_features = token_merging(features, indices)
        else:
            sparse_features, sparse_grid = features, grid
            fallback = "missing_or_invalid_bbox"
        reasoning_ids = self.processor.tokenizer(self._chat("reasoning", question_text),
                                                  return_tensors="pt")["input_ids"].to(self.device)
        response = self._generate(reasoning_ids, sparse_features, sparse_grid)
        return {"localization_response": localization, "response": response,
                "bboxes": boxes, "selected_bbox": boxes[0] if boxes else None,
                "fallback_reason": fallback,
                "original_visual_tokens": len(features), "retained_visual_tokens": len(sparse_features),
                "retained_fraction": len(sparse_features) / len(features),
                "sparse_grid_thw": torch.as_tensor(sparse_grid).tolist()}

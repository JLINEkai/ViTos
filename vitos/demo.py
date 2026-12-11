"""Run two-pass inference on a JSON list of single-image multiple-choice questions."""

import argparse
import json
from pathlib import Path

from PIL import Image

from .inference import ViToSInference, format_question


def load_samples(path):
    path = Path(path)
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("Input must be a non-empty JSON list.")
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"] or row["id"] in seen:
            raise ValueError("Every sample must have a unique non-empty string id.")
        seen.add(row["id"])
        format_question(row["question"], row["options"])
        if not isinstance(row.get("image"), str) or not row["image"]:
            raise ValueError("image must be a local file path relative to the input JSON.")
        if not (path.parent / row["image"]).is_file():
            raise FileNotFoundError(path.parent / row["image"])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local Hugging Face model directory or model ID.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New JSONL output file; existing files are not overwritten.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16")
    parser.add_argument("--min-pixels", type=int, default=262144)
    parser.add_argument("--max-pixels", type=int, default=4194304)
    parser.add_argument("--min-token-count", type=int, default=400)
    parser.add_argument("--expand-margin", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    args = parser.parse_args()
    rows = load_samples(args.input)
    if args.output.exists():
        raise FileExistsError(args.output)
    engine = ViToSInference(args.model, args.device, args.dtype, args.min_pixels, args.max_pixels,
                            args.min_token_count, args.expand_margin, args.max_new_tokens)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        for row in rows:
            with Image.open(args.input.parent / row["image"]) as image:
                result = engine.predict(image, row["question"], row["options"])
            result.update({"id": row["id"], "dataset": row.get("dataset", "default"),
                           "options": row["options"]})
            result["settings"] = {"model": args.model, "min_pixels": args.min_pixels,
                                  "max_pixels": args.max_pixels, "min_token_count": args.min_token_count,
                                  "expand_margin": args.expand_margin, "max_new_tokens": args.max_new_tokens,
                                  "decoding": "greedy", "localization_responses": 1, "reasoning_responses": 1}
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            handle.flush()
            print(f"{row['id']}: visual tokens {result['original_visual_tokens']} -> {result['retained_visual_tokens']}")


if __name__ == "__main__":
    main()

"""Convert downloaded ViTAR-16K Parquet shards into the inference manifest."""

import argparse
import hashlib
import io
import json
import re
import tempfile
from pathlib import Path

from PIL import Image


DATASET_URL = "https://huggingface.co/datasets/jline/ViTAR-16K"


def split_question_options(text):
    """Separate the dataset's inline A) ... B) ... options without reordering."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Expected a non-empty question string.")
    text = text.strip().removeprefix("<image>").strip()
    markers = list(re.finditer(r"(?<!\S)([A-Z])\)\s*", text))
    labels = [marker[1] for marker in markers]
    if not 2 <= len(labels) <= 26 or labels != [chr(65 + i) for i in range(len(labels))]:
        raise ValueError("Expected consecutive option labels A), B), ... in the question.")
    question = text[:markers[0].start()].strip()
    options = [text[marker.end():markers[i + 1].start() if i + 1 < len(markers) else len(text)].strip()
               for i, marker in enumerate(markers)]
    if not question or any(not option for option in options):
        raise ValueError("Question and option texts must not be empty.")
    return question, options


def export_parquet(input_dir, output_dir, max_samples=0):
    """Export embedded images and MCQs without answer or bbox annotations.

    A new output directory is published only after conversion succeeds.
    Invalid rows fail with their source location instead of being skipped.
    """
    import pyarrow.parquet as pq

    if max_samples < 0:
        raise ValueError("max_samples must be non-negative; zero means all rows.")
    paths = sorted(Path(input_dir).glob("train-*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No train-*.parquet shards found in {input_dir}.")
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".vitar-", dir=output_dir.parent) as tmp:
        staging = Path(tmp) / "export"
        (staging / "images").mkdir(parents=True)
        records, images, source_shards = [], {}, []
        for path in paths:
            parquet = pq.ParquetFile(path)
            required = {"image", "question"}
            if not required.issubset(parquet.schema_arrow.names):
                raise ValueError(f"{path.name}: missing required columns {sorted(required)}.")
            source_shards.append(path.name)
            row_index = 0
            for batch in parquet.iter_batches(batch_size=64, columns=sorted(required)):
                for row in batch.to_pylist():
                    location = f"{path.name}, row {row_index}"
                    try:
                        question, options = split_question_options(row["question"])
                        image = row["image"]
                        raw = image.get("bytes") if isinstance(image, dict) else None
                        if not isinstance(raw, bytes) or not raw:
                            raise ValueError("Expected embedded image bytes from the Hugging Face shards.")
                        digest = hashlib.sha256(raw).hexdigest()
                        if digest not in images:
                            with Image.open(io.BytesIO(raw)) as decoded:
                                image_format = decoded.format.lower()
                                decoded.verify()
                            suffix = "jpg" if image_format == "jpeg" else image_format
                            images[digest] = f"images/{digest}.{suffix}"
                            (staging / images[digest]).write_bytes(raw)
                        records.append({
                            "id": f"vitar-16k-{path.stem}-{row_index:06d}",
                            "dataset": "ViTAR-16K", "image": images[digest],
                            "question": question, "options": options,
                            "source": {"dataset": "jline/ViTAR-16K", "split": "train",
                                       "shard": path.name, "row": row_index},
                        })
                    except (ValueError, TypeError, OSError) as exc:
                        raise ValueError(f"{location}: {exc}") from exc
                    row_index += 1
                    if max_samples and len(records) >= max_samples:
                        break
                if max_samples and len(records) >= max_samples:
                    break
            if max_samples and len(records) >= max_samples:
                break
        if not records:
            raise ValueError("The input shards contain no samples.")
        (staging / "samples.json").write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        summary = {"dataset": DATASET_URL, "split": "train", "samples": len(records),
                   "unique_images": len(images), "shards": source_shards,
                   "max_samples": max_samples, "gold_bboxes_exported": False,
                   "gold_answers_exported": False}
        (staging / "source.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        staging.rename(output_dir)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory containing downloaded train-*.parquet shards.")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for samples.json and extracted images.")
    parser.add_argument("--max-samples", type=int, default=0, help="Export the first N rows in shard order; 0 exports all rows.")
    args = parser.parse_args()
    summary = export_parquet(args.input_dir, args.output_dir, args.max_samples)
    print(json.dumps(summary, indent=2))
    print(f"Inference manifest: {args.output_dir / 'samples.json'}")


if __name__ == "__main__":
    main()

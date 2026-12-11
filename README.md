# 🩺 Token-Sparse Medical Multimodal Reasoning via Dual-Stream Reinforcement Learning

<div align="center">

### 🧠 ViToS: Visual Token-Sparse Reasoning for Medical Multimodal Models

[![ICML 2026](https://img.shields.io/badge/ICML-2026-0D5C9B?logo=icml&logoColor=white)](https://icml.cc/)
[![Paper](https://img.shields.io/badge/arXiv-2606.31599-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2606.31599)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-ViTAR--16K-FFD21E)](https://huggingface.co/datasets/jline/ViTAR-16K)

**ViToS** (**Vi**sual **To**ken-**S**parse reasoning) is a dual-stream reinforcement learning framework for efficient and evidence-grounded medical multimodal reasoning.

</div>

> 📦 **Public release:** Visual token pruning, token merging, and two-stage inference. Training workflows, offline visual-token precomputation, evaluation scripts, and model weights are not included.

<a id="overview"></a>

## 🔍 Overview

Medical vision-language models commonly process all visual tokens throughout reasoning, even when only a small image region is relevant to the clinical question. This introduces redundant computation and can distract the model from diagnostically important evidence.

ViToS reformulates visual token pruning (VTP) as a **policy-guided evidence selection process** and optimizes evidence localization and token-sparse reasoning end to end. A single shared policy is trained through two cascaded branches:

1. **Localization branch** — predicts spatial grounding for the evidence relevant to the question.
2. **Token-sparse reasoning branch** — converts the predicted grounding into a compact visual-token representation and performs complete medical reasoning using the selected evidence.

This repository exposes the inference components of ViToS. At inference time, the localization branch identifies relevant evidence, and the reasoning branch answers the question using a compact visual-token representation. Both stages use the same model checkpoint.

## 🧠 Method overview

### ✨ Key features

- **Evidence localization:** generate normalized bounding boxes for the image region relevant to the question.
- **Grounding-aware token pruning:** map the predicted region to the visual-token grid and select its tokens.
- **Similarity-based token merging:** aggregate the remaining visual tokens into the selected tokens using cosine similarity.
- **Two-stage inference:** reuse the encoded image features for localization and sparse reasoning.
- **Standalone implementation:** run with Hugging Face Transformers and a Qwen2.5-VL-compatible checkpoint, such as Lingshu-7B.

## 🗂️ Repository layout

```text
ViToS/
├── vitos/
│   ├── grounding.py       # Bbox parsing and token selection
│   ├── token_merging.py   # Cosine assignment and feature aggregation
│   ├── model_adapter.py   # Cached features for native Qwen2.5-VL
│   ├── inference.py       # Two-stage inference
│   ├── demo.py            # Inference CLI
│   ├── prepare_data.py    # Parquet to inference inputs
│   └── prompts/          # Localization and reasoning templates
├── examples/             # Example input, image, and attribution
├── tests/                # Implementation correctness tests
├── pyproject.toml
├── requirements.txt
├── LICENSE
└── NOTICE
```

<a id="installation"></a>

## ⚙️ Installation

### 🧩 Requirements

- Python 3.10 or newer.
- Matching PyTorch and torchvision builds within the ranges in [requirements.txt](requirements.txt).
- **Transformers 4.52.3**, pinned to the model adapter's interface.
- A GPU with sufficient memory to load the complete 7B checkpoint on one device.

### 🚀 Set up the environment

```bash
git clone https://github.com/JLINEkai/ViToS.git
cd ViToS

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install matching PyTorch and torchvision builds for your device, then install the public package from the directory containing `pyproject.toml`:

```bash
python -m pip install -e .
```

The inference implementation uses PyTorch SDPA and Hugging Face Transformers. FlashAttention, vLLM, and Ray are not required.

### 🩺 Model

The examples use [**lingshu-medical-mllm/Lingshu-7B**](https://huggingface.co/lingshu-medical-mllm/Lingshu-7B). Its Qwen2.5-VL architecture matches the model family supported by this adapter. Pass the Hugging Face model ID directly to `--model`, or provide a local Hugging Face-format checkpoint directory.

The public Lingshu-7B weights are a base model for running this interface; they are not a released ViToS checkpoint. The checkpoint must emit the expected normalized bbox format to activate token pruning. If localization fails, the second stage uses full-image features and records the fallback. Architecture compatibility alone does not establish localization quality or reproduce the paper's results.

<a id="data-preparation"></a>

## 🗃️ Data preparation

This step prepares **inference inputs only**: images, questions, and answer options. Visual features are computed once per image during inference and reused in memory across both stages. No offline feature files are needed.

### 🧾 Input format

Use a JSON list with a unique `id`, a local `image` path, a `question`, and 2–26 ordered `options`. Image paths resolve relative to the JSON file. `dataset` is optional metadata.

The bundled [example](examples/sample.json) can be used immediately:

```json
[
  {
    "id": "vitar-example-001",
    "image": "vitar-16k-000000.jpg",
    "question": "What is the type of tumor at image coordinates (0.4, 0.55)?",
    "options": ["Glioma", "Meningioma", "Pituitary", "Other normal area"]
  }
]
```

Answer and bbox annotations are not needed. Additional input fields are ignored by inference and are not copied to the output.

### 🤗 ViTAR-16K dataset (optional)

The dataset is available at [**jline/ViTAR-16K**](https://huggingface.co/datasets/jline/ViTAR-16K). See the dataset card for usage and license information. The bundled image and question are attributed in [examples/SOURCE.md](examples/SOURCE.md).

<p align="center">
  <img src="examples/vitar-16k-000000.jpg" alt="Bundled ViTAR-16K example" width="224">
</p>

To prepare more inputs, download the Parquet shards and export images and questions:

```bash
python -m pip install -e ".[data]"

hf download jline/ViTAR-16K \
  --repo-type dataset \
  --include "data/*.parquet" "README.md" \
  --local-dir data/vitar-hf

python -m vitos.prepare_data \
  --input-dir data/vitar-hf/data \
  --output-dir data/vitar \
  --max-samples 100
```

The converter extracts and deduplicates images, separates the inline options, and writes `samples.json` plus source metadata. It does not read or export answer or bbox annotations. Use `--max-samples 0` to export all rows, and choose a new output directory for each conversion.

```text
data/vitar/
├── samples.json        # Inference input manifest
├── source.json         # Dataset provenance
└── images/             # Extracted images
```

<a id="running"></a>

## 🚀 Running

### Single-example inference

Run both stages using Lingshu-7B and the bundled example:

```bash
python -m vitos.demo \
  --model lingshu-medical-mllm/Lingshu-7B \
  --input examples/sample.json \
  --output outputs/example.jsonl
```

The model and processor are downloaded on first use through Hugging Face. To use an existing local checkpoint, replace the model ID with its directory:

```bash
python -m vitos.demo \
  --model /path/to/Lingshu-7B \
  --input examples/sample.json \
  --output outputs/local_example.jsonl
```

### Inference on prepared inputs

After the optional dataset conversion:

```bash
python -m vitos.demo \
  --model lingshu-medical-mllm/Lingshu-7B \
  --input data/vitar/samples.json \
  --output outputs/predictions.jsonl
```

The equivalent installed command is `vitos-demo`. Defaults use `--device cuda --dtype bfloat16`, greedy decoding, and one response per stage. The interface processes one image at a time on a single device. For small-model CPU checks, use `--device cpu --dtype float32`.

<a id="inference-implementation"></a>

## 🧩 Inference implementation

### 📍 Stage 1: evidence localization

[`ViToSInference.predict`](vitos/inference.py) processes the image and extracts its full visual features once. It generates a localization response using these features and the [localization prompt](vitos/prompts/localization.txt). [`extract_bboxes`](vitos/grounding.py) parses the expected format:

```text
<bbox>[[x1, y1, x2, y2]]</bbox>
```

Coordinates lie in `[0, 1]`, with `x1 < x2` and `y1 < y2`. A valid block may contain multiple boxes; the first is used for token selection. Missing or invalid boxes trigger full-image features for the second stage.

### 🧠 Stage 2: token-sparse reasoning

[`map_bbox_to_tokens`](vitos/grounding.py) selects a rectangle on the post-merger visual grid. [`token_merging`](vitos/token_merging.py) assigns each dropped token to its nearest retained token by cosine similarity and averages the assigned features.

The [model adapter](vitos/model_adapter.py) replaces the image-token span with the compact token count and supplies the cached features to the native Qwen2.5-VL decoder. The original question and options are rendered with the [reasoning prompt](vitos/prompts/reasoning.txt). The first stage's generated answer and reasoning text are not passed to this stage.

The visual encoder runs once. Pruning reduces the visual sequence used by the second language-model pass; it does not reduce the initial visual encoding work. Model instances are intended for sequential use, with one still image per sample.

## 🩹 Troubleshooting

### Missing or invalid bbox

Inspect `localization_response` and `fallback_reason`. The parser expects a single `<bbox>...</bbox>` block containing a JSON list of normalized boxes. Lingshu-7B may need a suitable checkpoint to follow this format consistently; an invalid box keeps full-image features for the second stage.

### CUDA out of memory

The complete model must fit on one device. Reduce `--max-pixels` to limit visual tokens and `--max-new-tokens` to limit generation length. Keep `--max-pixels` at least as large as `--min-pixels`. This implementation does not shard the model across devices.

### Transformers interface mismatch

Use the pinned `transformers==4.52.3`. The cached-feature adapter depends on that version's Qwen2.5-VL model interface.

### Output file already exists

Choose a new `--output` filename. Completed rows are written incrementally; an interrupted file may contain only part of the input manifest.

## 🧑‍💻 Development

Run the implementation correctness tests:

```bash
python -m unittest discover -s tests -v
```

The model adapter tests use a tiny randomly initialized Qwen2.5-VL model and require no checkpoint download. Parquet conversion tests require the optional `data` dependencies. These tests check code behavior, including feature reuse and the handoff between stages.

## 📚 Citation

If you find ViToS useful, please cite:

```bibtex
@article{chen2026token,
  title={Token-Sparse Medical Multimodal Reasoning via Dual-Stream Reinforcement Learning},
  author={Chen, Kaitao and Zhao, Weiqian and Wu, Jiamin and Zheng, Qihao and Sun, Shangquan and Song, Chunfeng and Wang, Xiaosong and Zhou, Mu and Liu, Mianxin},
  journal={arXiv preprint arXiv:2606.31599},
  year={2026}
}
```

## 🙏 Acknowledgements

This release builds on PyTorch, Hugging Face Transformers, Qwen2.5-VL, and [Lingshu](https://huggingface.co/lingshu-medical-mllm/Lingshu-7B). The grounding and token-merging utilities are adapted from the ViToS research implementation. Source files derived from upstream projects retain their original copyright and license notices; see [NOTICE](NOTICE).

Code is distributed under [Apache-2.0](LICENSE). Dependencies and model weights retain their respective licenses. The bundled ViTAR-16K example is separately covered by **CC BY-NC 4.0**; see [example attribution](examples/SOURCE.md).

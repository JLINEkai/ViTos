# ViTAR-16K example attribution

`sample.json` and `vitar-16k-000000.jpg` contain a real example from
[jline/ViTAR-16K on Hugging Face](https://huggingface.co/datasets/jline/ViTAR-16K),
published by jline. The dataset card identifies the data license as
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
This example is subject to that data license, not the code's Apache-2.0 license.
Consult the dataset card for dataset provenance, terms, and citation.

- Split: `train`.
- Source: `data/train-00000-of-00003.parquet`, zero-based row `0`.
- [Source shard](https://huggingface.co/datasets/jline/ViTAR-16K/blob/dc6d3e8/data/train-00000-of-00003.parquet).
- Shard SHA-256: `073d2d266bf80a3a13f41307113e30113000a01e84357b1a51a1fa9a859fe60d`.
- Original image filename: `2754.jpg`.
- Image SHA-256: `e778f5a96731436899cd93edd3d5a94d8c041add7b032800767b3b37618cbe41`.

The JPEG bytes are unchanged. The inline choices were separated from the question
into an ordered `options` list. The source answer and `bbox` annotations were
omitted. This sample demonstrates the inference interface.

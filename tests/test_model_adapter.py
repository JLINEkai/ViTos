import unittest
import tempfile
from unittest.mock import patch

import torch
from PIL import Image
from transformers import BatchFeature, Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

from vitos.inference import ViToSInference
from vitos.model_adapter import cached_visual_features, make_visual_inputs


def tiny_model():
    config = Qwen2_5_VLConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, image_token_id=3, video_token_id=4,
        vision_start_token_id=5, vision_end_token_id=6, pad_token_id=0, bos_token_id=1, eos_token_id=2,
        rope_scaling={"type": "mrope", "mrope_section": [2, 1, 1]},
        vision_config={"depth": 1, "hidden_size": 16, "intermediate_size": 32, "num_heads": 2,
                       "out_hidden_size": 16, "patch_size": 2, "spatial_merge_size": 2,
                       "temporal_patch_size": 2, "fullatt_block_indexes": [0]},
    )
    config._attn_implementation = 'eager'
    return Qwen2_5_VLForConditionalGeneration(config).eval()


class ModelAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(7)
        self.model = tiny_model()
        self.features = torch.randn(2, 16)
        self.grid = torch.tensor([[1, 2, 4]])
        self.inputs = make_visual_inputs(torch.tensor([[1, 5, 3, 6, 7]]), 3, self.features, self.grid)

    def test_real_model_inserts_exact_features_and_visual_changes_logits(self):
        captured = []
        hook = self.model.model.language_model.register_forward_pre_hook(
            lambda module, args, kwargs: captured.append(kwargs['inputs_embeds'].detach().clone()), with_kwargs=True)
        try:
            with torch.no_grad(), patch.object(self.model.model.visual, 'forward', side_effect=AssertionError('encoder called')):
                with cached_visual_features(self.model, self.features, self.grid):
                    first = self.model(**self.inputs, use_cache=False).logits
                with cached_visual_features(self.model, -self.features, self.grid):
                    second = self.model(**self.inputs, use_cache=False).logits
            positions = self.inputs['input_ids'][0] == 3
            torch.testing.assert_close(captured[0][0, positions], self.features)
            self.assertGreater((first[:, -1] - second[:, -1]).abs().max().item(), 1e-6)
        finally:
            hook.remove()

    def test_real_generate_prefills_once_and_restores_encoder(self):
        visual = self.model.model.visual
        self.assertNotIn('forward', visual.__dict__)
        with torch.no_grad(), cached_visual_features(self.model, self.features, self.grid) as state:
            output = self.model.generate(**self.inputs, max_new_tokens=2, min_new_tokens=2,
                                         do_sample=False, suppress_tokens=[3, 4, 5, 6])
        self.assertEqual(output.shape[1], self.inputs['input_ids'].shape[1] + 2)
        self.assertEqual(state['count'], 1)
        self.assertNotIn('forward', visual.__dict__)

    def test_context_restores_on_error_and_rejects_wrong_grid(self):
        visual = self.model.model.visual
        with self.assertRaises(ValueError):
            with cached_visual_features(self.model, self.features, self.grid):
                visual(torch.zeros(1, 1), grid_thw=torch.tensor([[1, 4, 4]]))
        self.assertNotIn('forward', visual.__dict__)
        with self.assertRaises(ValueError):
            with cached_visual_features(self.model, torch.ones(3, 16), self.grid):
                pass

    def _run_pipeline(self, first_response):
        # Deterministic localization and preprocessing isolate the handoff to
        # the real Qwen decoder. No pretrained checkpoint is downloaded.
        class Tokenizer:
            def __call__(self, text, return_tensors):
                return {"input_ids": torch.tensor([[1, 5, 3, 6, 7]])}

            def decode(self, ids, skip_special_tokens):
                return ' '.join(str(i) for i in ids.tolist())

        class Processor:
            tokenizer = Tokenizer()

            def apply_chat_template(self, messages, **kwargs):
                return messages[0]['content'][1]['text']

            def __call__(self, **kwargs):
                return BatchFeature({"input_ids": torch.tensor([[1, 5] + [3] * 16 + [6, 7]]),
                                     "image_grid_thw": torch.tensor([[1, 8, 8]]),
                                     "pixel_values": torch.zeros(64, 24)})

        engine = object.__new__(ViToSInference)
        engine.model, engine.processor, engine.device = self.model, Processor(), torch.device('cpu')
        engine.merge_size, engine.min_token_count, engine.expand_margin, engine.max_new_tokens = 2, 0, 0, 2
        native_generate = engine._generate
        calls = []

        def generate(ids, features, grid):
            calls.append((features.clone(), grid.clone()))
            if len(calls) == 1:
                return first_response
            return native_generate(ids, features, grid)

        with patch.object(self.model.model.visual, 'forward', return_value=torch.randn(16, 16)) as encoder:
            with patch.object(engine, '_generate', side_effect=generate):
                result = engine.predict(Image.new('RGB', (16, 16)), 'Which shape?', ['Rectangle', 'Circle'])
            # Only initial extraction invokes the actual encoder method; the
            # second generation uses the cached-feature adapter.
            self.assertEqual(encoder.call_count, 1)
        return result, calls

    def test_two_pass_pipeline_reduces_second_decoder_input(self):
        result, calls = self._run_pipeline('<bbox>[[0.25,0.25,0.5,0.5],[0,0,1,1]]</bbox>')
        self.assertEqual([len(features) for features, _ in calls], [16, 4])
        self.assertEqual(result['sparse_grid_thw'], [[1, 4, 4]])
        self.assertEqual(result['retained_fraction'], .25)
        self.assertIsNone(result['fallback_reason'])

    def test_two_pass_pipeline_records_invalid_bbox_fallback(self):
        result, calls = self._run_pipeline('No valid localization')
        self.assertEqual([len(features) for features, _ in calls], [16, 16])
        torch.testing.assert_close(calls[0][0], calls[1][0])
        self.assertEqual(result['fallback_reason'], 'missing_or_invalid_bbox')

    def test_saved_checkpoint_processor_and_two_native_generations(self):
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import Qwen2TokenizerFast, Qwen2VLImageProcessor, Qwen2_5_VLProcessor
        from transformers.models.qwen2_vl.video_processing_qwen2_vl import Qwen2VLVideoProcessor

        names = ['<pad>', '<bos>', '<eos>', '<|image_pad|>', '<|video_pad|>',
                 '<|vision_start|>', '<|vision_end|>', '<unk>']
        backend = Tokenizer(models.WordLevel(dict(zip(names, range(len(names)))), unk_token='<unk>'))
        backend.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer = Qwen2TokenizerFast(tokenizer_object=backend, unk_token='<unk>', pad_token='<pad>',
                                      bos_token='<bos>', eos_token='<eos>', additional_special_tokens=names[3:7])
        processor = Qwen2_5_VLProcessor(
            image_processor=Qwen2VLImageProcessor(min_pixels=64, max_pixels=64, patch_size=2,
                                                  merge_size=2, temporal_patch_size=2),
            tokenizer=tokenizer, video_processor=Qwen2VLVideoProcessor(),
            chat_template=("{% for message in messages %}{% for item in message['content'] %}"
                           "{% if item['type'] == 'image' %}<|vision_start|><|image_pad|><|vision_end|>"
                           "{% else %} {{ item['text'] }}{% endif %}{% endfor %}{% endfor %}"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            self.model.save_pretrained(tmp)
            processor.save_pretrained(tmp)
            engine = ViToSInference(tmp, device='cpu', dtype='float32', min_pixels=64, max_pixels=64,
                                     min_token_count=0, expand_margin=0, max_new_tokens=2)
            native = engine._generate
            calls = []

            def generate(ids, features, grid):
                calls.append(len(features))
                response = native(ids, features, grid)
                # A random checkpoint cannot localize. Override only its text
                # after executing the real first generation to test pruning.
                return '<bbox>[[0,0,0.1,0.1]]</bbox>' if len(calls) == 1 else response

            visual = engine.model.model.visual
            with patch.object(visual, 'forward', wraps=visual.forward) as encoder:
                with patch.object(engine, '_generate', side_effect=generate):
                    result = engine.predict(Image.new('RGB', (8, 8)), 'Which shape?', ['Rectangle', 'Circle'])
                self.assertEqual(encoder.call_count, 1)
            self.assertEqual(calls, [4, 1])
            self.assertEqual(result['retained_fraction'], .25)


if __name__ == '__main__':
    unittest.main()

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

from vitos.demo import load_samples, main
from vitos.grounding import extract_bboxes, map_bbox_to_tokens, validate_grid
from vitos.model_adapter import make_visual_inputs
from vitos.token_merging import token_merging


class CoreTests(unittest.TestCase):
    def test_bbox_parser_rejects_malformed_and_unsafe_values(self):
        self.assertEqual(extract_bboxes('<bbox>[[0, 0, 1, 1]]</bbox>'), [[0., 0., 1., 1.]])
        for text in ['<bbox>[[1,0,0,1]]</bbox>', '<bbox>[[0,0,NaN,1]]</bbox>',
                     '<bbox>[[0,0,2,1]]</bbox>', '<bbox>[[true,0,1,1]]</bbox>',
                     '<bbox>__import__("os")</bbox>', '[0,0,1,1]',
                     '<bbox>[[0,0,1,1]]</bbox><bbox>[[0,0,1,1]]</bbox>']:
            with self.subTest(text=text):
                self.assertEqual(extract_bboxes(text), [])

    def test_rectangle_indices_and_inclusive_endpoints(self):
        ids, grid = map_bbox_to_tokens([.25, .25, .5, .5], [[1, 8, 8]], min_token_count=0)
        self.assertEqual(ids.tolist(), [5, 6, 9, 10])
        self.assertEqual(grid.tolist(), [[1, 4, 4]])

    def test_expansion_clips_and_is_not_a_minimum_guarantee(self):
        ids, grid = map_bbox_to_tokens([0, 0, .01, .01], [[1, 8, 8]], min_token_count=400, expand_margin=1)
        self.assertEqual(ids.tolist(), [0, 1, 4, 5])
        self.assertEqual(grid.prod().item() // 4, len(ids))
        for bad in [[[2, 8, 8]], [[1, 7, 8]], [[1, 0, 8]], [[1, 8.5, 8]]]:
            with self.assertRaises(ValueError):
                validate_grid(bad)

    def test_merging_matches_hand_computed_means_and_chunk_sizes(self):
        features = torch.tensor([[1., 0.], [0., 1.], [2., 0.], [0., 3.]])
        expected = torch.tensor([[1.5, 0.], [0., 2.]])
        for chunk_size in (1, 2, 1024):
            result = token_merging(features, torch.tensor([1, 0]), chunk_size=chunk_size)
            torch.testing.assert_close(result, expected)
        weighted = token_merging(features, torch.tensor([0, 1]), scaling=2.)
        torch.testing.assert_close(weighted, torch.tensor([[4 / 3, 0.], [0., 5 / 3]]))
        torch.testing.assert_close(token_merging(features, torch.arange(4)), features)

    def test_merging_validates_indices(self):
        features = torch.ones(4, 2)
        for indices in [torch.tensor([], dtype=torch.long), torch.tensor([0, 0]),
                        torch.tensor([4]), torch.tensor([.5])]:
            with self.assertRaises(ValueError):
                token_merging(features, indices)

    def test_sparse_inputs_preserve_text_and_replace_image_span(self):
        inputs = make_visual_inputs(torch.tensor([[1, 5, 3, 3, 3, 6, 7]]), 3,
                                    torch.ones(2, 16), [[1, 2, 4]])
        self.assertEqual(inputs['input_ids'].tolist(), [[1, 5, 3, 3, 6, 7]])
        with self.assertRaises(ValueError):
            make_visual_inputs(torch.tensor([[1, 3, 7, 3]]), 3, torch.ones(2, 16), [[1, 2, 4]])
        with self.assertRaises(ValueError):
            make_visual_inputs(torch.tensor([[1, 3, 7]]), 3, torch.ones(3, 16), [[1, 2, 4]])

    def test_sample_paths_resolve_relative_to_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / 'image.png').touch()
            manifest = path / 'samples.json'
            manifest.write_text(json.dumps([{"id": "one", "image": "image.png", "question": "Shape?",
                                              "options": ["A shape", "B shape"]}]))
            self.assertEqual(load_samples(manifest)[0]['id'], 'one')

    def test_cli_ignores_annotations_and_writes_only_inference_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            Image.new('RGB', (8, 8)).save(path / 'image.png')
            manifest, output = path / 'samples.json', path / 'predictions.jsonl'
            manifest.write_text(json.dumps([{
                'id': 'one', 'image': 'image.png', 'question': 'Shape?',
                'options': ['Circle', 'Square'], 'answer': 'unused annotation',
                'bbox': [[0, 0, 1, 1]], 'private_metadata': 'not for output',
            }]))
            argv = ['vitos-demo', '--model', 'test-model', '--input', str(manifest),
                    '--output', str(output)]
            with patch('sys.argv', argv), patch('vitos.demo.ViToSInference') as factory:
                factory.return_value.predict.return_value = {
                    'response': 'Generated response',
                    'original_visual_tokens': 16, 'retained_visual_tokens': 4,
                }
                main()
                args = factory.return_value.predict.call_args.args
                self.assertEqual(args[1:], ('Shape?', ['Circle', 'Square']))
                row = json.loads(output.read_text())
                self.assertEqual(row['id'], 'one')
                self.assertEqual(row['response'], 'Generated response')
                for key in ('answer', 'bbox', 'private_metadata'):
                    self.assertNotIn(key, row)
                with self.assertRaises(FileExistsError):
                    main()


if __name__ == '__main__':
    unittest.main()

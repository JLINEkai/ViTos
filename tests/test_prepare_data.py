import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from vitos.prepare_data import export_parquet, split_question_options


class QuestionParsingTests(unittest.TestCase):
    def test_options_preserve_coordinates_punctuation_and_order(self):
        question, options = split_question_options(
            '<image>Which region? A) [0.1, 0.2, 0.3, 0.4]\nB) None, including (a) and (b).')
        self.assertEqual(question, 'Which region?')
        self.assertEqual(options, ['[0.1, 0.2, 0.3, 0.4]', 'None, including (a) and (b).'])

    def test_ambiguous_or_incomplete_labels_fail(self):
        for text in ['Question?', 'Q? A) yes C) no', 'Q? B) yes A) no',
                     'Q? A) yes B)', 'A) yes B) no', 'Q? A) yes A) maybe B) no']:
            with self.subTest(text=text), self.assertRaises(ValueError):
                split_question_options(text)


@unittest.skipUnless(importlib.util.find_spec('pyarrow'), 'Install the data extra for Parquet tests.')
class DatasetExportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / 'source'
        self.source.mkdir()
        buffer = io.BytesIO()
        Image.new('RGB', (8, 8), 'blue').save(buffer, format='PNG')
        self.raw = buffer.getvalue()

    def write_shard(self, questions=None, include_annotations=True):
        import pyarrow as pa
        import pyarrow.parquet as pq
        if questions is None:
            questions = ['Which color? A) Blue B) Red'] * 2
        rows = [{'image': {'bytes': self.raw, 'path': f'{i}.png'},
                 'question': question} for i, question in enumerate(questions)]
        if include_annotations:
            for row in rows:
                row.update(answer='A', bbox=[[0., 0., 1., 1.]])
        pq.write_table(pa.Table.from_pylist(rows), self.source / 'train-00000-of-00001.parquet')

    def test_export_preserves_images_and_omits_annotations(self):
        self.write_shard()
        output = self.root / 'export'
        summary = export_parquet(self.source, output)
        rows = json.loads((output / 'samples.json').read_text())
        self.assertEqual(summary['samples'], 2)
        self.assertEqual(summary['unique_images'], 1)
        self.assertFalse(summary['gold_answers_exported'])
        self.assertFalse(summary['gold_bboxes_exported'])
        self.assertEqual(len({row['id'] for row in rows}), 2)
        for index, row in enumerate(rows):
            self.assertEqual(row['options'], ['Blue', 'Red'])
            self.assertEqual(row['source']['row'], index)
            self.assertNotIn('bbox', row)
            self.assertNotIn('answer', row)
            self.assertEqual((output / row['image']).read_bytes(), self.raw)
        with self.assertRaises(FileExistsError):
            export_parquet(self.source, output)
        self.assertEqual(json.loads((output / 'samples.json').read_text()), rows)

    def test_export_accepts_shards_without_annotations(self):
        self.write_shard(include_annotations=False)
        summary = export_parquet(self.source, self.root / 'export')
        self.assertEqual(summary['samples'], 2)

    def test_limit_and_invalid_rows_leave_no_partial_export(self):
        self.write_shard(['Which color? A) Blue B) Red', 'Missing options'])
        summary = export_parquet(self.source, self.root / 'one', max_samples=1)
        self.assertEqual(summary['samples'], 1)
        output = self.root / 'all'
        with self.assertRaisesRegex(ValueError, 'row 1'):
            export_parquet(self.source, output)
        self.assertFalse(output.exists())
        self.assertEqual(list(self.root.glob('.vitar-*')), [])

    def test_missing_shards_fail(self):
        with self.assertRaises(FileNotFoundError):
            export_parquet(self.source, self.root / 'export')


if __name__ == '__main__':
    unittest.main()

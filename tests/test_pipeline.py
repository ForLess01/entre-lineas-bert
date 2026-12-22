"""Deterministic public-interface tests without downloading a pretrained model."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class PipelineTests(unittest.TestCase):
    def test_context_is_optional_and_only_inputs_are_used(self):
        from entre_lineas.data import model_texts
        row = {'instruction': 'Compare ambos resultados.', 'context': 'Use la tabla 1.',
               'rationale': 'SECRET GOLD EXPLANATION', 'label': 'ambiguous'}
        self.assertEqual(model_texts(row, True), ('Compare ambos resultados.', 'Use la tabla 1.'))
        self.assertEqual(model_texts(row, False), ('Compare ambos resultados.', ''))

    def test_group_leakage_is_rejected(self):
        from entre_lineas.data import validate_rows
        rows = [dict(id='a', group_id='g', split='train', instruction='A', context='', label='clear'),
                dict(id='b', group_id='g', split='test', instruction='B', context='', label='clear')]
        with self.assertRaisesRegex(ValueError, 'group'):
            validate_rows(rows)

    def test_duplicate_inputs_are_rejected(self):
        from entre_lineas.data import validate_rows
        rows = [dict(id=x, group_id=x, split='train', instruction='A', context='', label='clear')
                for x in ['a', 'b']]
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            validate_rows(rows)

    def test_blind_ceiling_uses_instruction_not_context(self):
        from entre_lineas.data import instruction_ceiling
        rows = [dict(instruction='Same', label=label) for label in ['clear', 'ambiguous', 'incomplete']]
        self.assertAlmostEqual(instruction_ceiling(rows), 1 / 3)

    def test_cli_help(self):
        p = subprocess.run([sys.executable, '-m', 'entre_lineas', '--help'], cwd=ROOT,
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        for command in ['train', 'predict', 'audit']:
            self.assertIn(command, p.stdout)

    def test_audit_cli_rejects_bad_input_without_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'bad.jsonl'
            source.write_text(json.dumps(dict(id='a', group_id='g', split='train',
                                               instruction='A', context='', label='wrong')) + '\n')
            p = subprocess.run([sys.executable, '-m', 'entre_lineas', 'audit', '--data', str(source)],
                               cwd=ROOT, capture_output=True, text=True)
            self.assertNotEqual(p.returncode, 0)
            self.assertIn('label', p.stderr)


if __name__ == '__main__':
    unittest.main()

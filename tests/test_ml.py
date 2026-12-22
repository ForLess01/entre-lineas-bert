"""Offline integration: tiny RANDOM BERT fixture, never experimental BETO evidence."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

try:
    import torch
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast
    HAS_ML = True
except ImportError:
    HAS_ML = False


@unittest.skipUnless(HAS_ML, 'Install requirements.txt for offline BERT integration test')
class ModelIntegrationTests(unittest.TestCase):
    def test_remote_revision_is_pinned_before_ablation(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from entre_lineas.ml import pin_source_revision
        args = SimpleNamespace(model='dccuchile/bert-base-spanish-wwm-cased', revision='main',
                               offline=True, train_layers=2, max_length=128)
        config = SimpleNamespace(model_type='bert', num_hidden_layers=12,
                                 max_position_embeddings=512, _commit_hash='a' * 40)
        with patch('entre_lineas.ml.AutoConfig.from_pretrained', return_value=config) as loader:
            identity = pin_source_revision(args)
        self.assertEqual(args.revision, 'a' * 40)
        self.assertEqual(identity['requested_revision'], 'main')
        self.assertEqual(identity['resolved_revision'], 'a' * 40)
        self.assertIs(loader.call_args.kwargs['token'], False)

    def test_train_save_reload_predict_public_cli(self):
        with tempfile.TemporaryDirectory(prefix='entre-lineas-test-') as tmp:
            tmp = Path(tmp)
            base = tmp / 'random_bert_fixture'
            base.mkdir()
            vocabulary = ['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]', 'compare', 'el',
                          'informe', 'contexto', 'uno', 'dos', '.', 'revise', 'modelo']
            (base / 'vocab.txt').write_text('\n'.join(vocabulary)+'\n')
            tokenizer = BertTokenizerFast(vocab_file=str(base / 'vocab.txt'), do_lower_case=True)
            tokenizer.save_pretrained(base)
            torch.manual_seed(1)
            model = BertForSequenceClassification(BertConfig(vocab_size=len(vocabulary), hidden_size=16,
                    num_hidden_layers=1, num_attention_heads=2, intermediate_size=32,
                    max_position_embeddings=64, num_labels=3))
            model.save_pretrained(base)
            source = tmp / 'corpus.jsonl'
            rows = []
            for split in ('train', 'validation', 'test'):
                for i, label in enumerate(('clear', 'ambiguous', 'incomplete')):
                    rows.append(dict(id=f'{split}-{i}', group_id=split, split=split,
                                     instruction=f'Compare el informe {split} {i}.',
                                     context=f'Contexto modelo {i}.', label=label))
            source.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            output = tmp / 'run'
            env = os.environ | {'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false'}
            command = [sys.executable, '-m', 'entre_lineas', 'train', '--data', str(source),
                       '--output', str(output), '--model', str(base), '--offline', '--epochs', '1',
                       '--train-layers', '1', '--max-length', '32', '--batch-size', '3', '--device', 'cpu']
            trained = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
            self.assertEqual(trained.returncode, 0, trained.stderr[-3000:])
            summary = json.loads((output / 'summary.json').read_text())
            self.assertEqual(summary['status'], 'completed')
            self.assertEqual(set(summary['bert']), {'with_context', 'without_context'})
            for condition in summary['bert'].values():
                self.assertEqual(condition['best_epoch'], 1)
                self.assertEqual(condition['test']['per_class']['macro avg']['support'], 3)
            prediction = subprocess.run([sys.executable, '-m', 'entre_lineas', 'predict',
                    '--checkpoint', str(output / 'with_context/checkpoint'), '--instruction', 'Compare el informe.',
                    '--context', 'Contexto uno.', '--device', 'cpu', '--explain'],
                    cwd=ROOT, env=env, capture_output=True, text=True, timeout=90)
            self.assertEqual(prediction.returncode, 0, prediction.stderr)
            value = json.loads(prediction.stdout)
            self.assertEqual(set(value['probabilities']), {'clear', 'ambiguous', 'incomplete'})
            self.assertAlmostEqual(sum(value['probabilities'].values()), 1, places=5)
            self.assertTrue(value['context_used'])
            before = (output / 'summary.json').read_bytes()
            rejected = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, timeout=90)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn('output already exists', rejected.stderr)
            self.assertEqual((output / 'summary.json').read_bytes(), before)
            oversized = subprocess.run([sys.executable, '-m', 'entre_lineas', 'predict',
                    '--checkpoint', str(output / 'with_context/checkpoint'), '--instruction', 'informe '*100,
                    '--device', 'cpu'], cwd=ROOT, env=env, capture_output=True, text=True, timeout=90)
            self.assertNotEqual(oversized.returncode, 0)
            self.assertIn('exceeds training length', oversized.stderr)


if __name__ == '__main__':
    unittest.main()

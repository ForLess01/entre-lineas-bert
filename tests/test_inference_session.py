"""Reusable inference must preserve the public prediction contract."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


class SessionTests(unittest.TestCase):
    def test_cached_session_matches_public_predict_and_does_not_reload(self):
        import torch
        from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast
        from entre_lineas.ml import InferenceSession, predict, AutoModelForSequenceClassification
        with tempfile.TemporaryDirectory(prefix='entre-lineas-session-', dir='/private/tmp') as tmp:
            path = Path(tmp)
            vocabulary = ['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]', 'compare', 'el', 'informe', '.', 'uno', 'dos']
            (path/'vocab.txt').write_text('\n'.join(vocabulary)+'\n')
            BertTokenizerFast(vocab_file=str(path/'vocab.txt')).save_pretrained(path)
            torch.manual_seed(4)
            BertForSequenceClassification(BertConfig(vocab_size=len(vocabulary), hidden_size=16,
                num_hidden_layers=1, num_attention_heads=2, intermediate_size=32,
                num_labels=3, max_position_embeddings=64)).save_pretrained(path)
            (path/'experiment.json').write_text(json.dumps(dict(condition='with_context', max_length=32)))
            args = SimpleNamespace(checkpoint=path, device='cpu', instruction='Compare el informe.', context='Uno dos.', explain=True)
            original = predict(args)
            loader = AutoModelForSequenceClassification.from_pretrained
            with patch('entre_lineas.ml.AutoModelForSequenceClassification.from_pretrained', wraps=loader) as spy:
                session = InferenceSession(path, 'cpu')
                self.assertEqual(session.predict(args.instruction, args.context, True), original)
                self.assertEqual(session.predict(args.instruction, args.context, True), original)
                self.assertEqual(spy.call_count, 1)
                with self.assertRaisesRegex(ValueError, 'exceeds training length'):
                    session.predict('informe '*100, '')


if __name__ == '__main__':
    unittest.main()

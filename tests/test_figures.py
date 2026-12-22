"""Reproducible figure analytics: explicit tiny fixtures, no model inference."""
import copy
import hashlib
import tempfile
import unittest
from pathlib import Path


def examples():
    rows = [dict(id='a', group_id='G1', split='test', label='clear'),
            dict(id='b', group_id='G1', split='test', label='ambiguous'),
            dict(id='c', group_id='G2', split='test', label='incomplete')]
    probabilities = [[.8, .1, .1], [.2, .2, .6], [.05, .05, .9]]
    labels = ['clear', 'ambiguous', 'incomplete']
    predictions = [dict(id=row['id'], group_id=row['group_id'], gold=row['label'],
                        predicted=labels[max(range(3), key=lambda j: prob[j])],
                        probabilities=dict(zip(labels, prob))) for row, prob in zip(rows, probabilities)]
    return rows, predictions


class FigureAnalyticsTests(unittest.TestCase):
    def test_recomputes_confusion_f1_and_groups(self):
        from scripts.build_figures import compute_diagnostics
        rows, predictions = examples()
        value = compute_diagnostics(rows, predictions)
        self.assertEqual(value['confusion_matrix'], [[1, 0, 0], [0, 0, 1], [0, 0, 1]])
        self.assertAlmostEqual(value['accuracy'], 2 / 3)
        self.assertAlmostEqual(value['macro_f1'], 5 / 9)
        self.assertEqual([(g['id'], g['n'], g['correct']) for g in value['groups']], [('G1', 2, 1), ('G2', 1, 1)])

    def test_multiclass_brier_and_fixed_bin_ece_definitions(self):
        from scripts.build_figures import compute_diagnostics
        value = compute_diagnostics(*examples(), bins=5)
        self.assertAlmostEqual(value['brier'], (0.06 + 1.04 + 0.015) / 3)
        self.assertAlmostEqual(value['ece'], .3)
        self.assertEqual(sum(b['n'] for b in value['bins']), 3)
        self.assertEqual(value['bin_count'], 5)

    def test_bad_probability_sum_is_rejected(self):
        from scripts.build_figures import compute_diagnostics
        rows, predictions = examples()
        predictions[0]['probabilities']['clear'] = .5
        with self.assertRaisesRegex(ValueError, 'probabilit'):
            compute_diagnostics(rows, predictions)

    def test_missing_prediction_is_rejected(self):
        from scripts.build_figures import compute_diagnostics
        rows, predictions = examples()
        with self.assertRaisesRegex(ValueError, 'prediction'):
            compute_diagnostics(rows, predictions[:-1])

    def test_wrong_reference_or_group_is_rejected(self):
        from scripts.build_figures import compute_diagnostics
        rows, predictions = examples()
        predictions[0]['gold'] = 'ambiguous'
        with self.assertRaisesRegex(ValueError, 'reference'):
            compute_diagnostics(rows, predictions)

    def test_three_vector_preview_formats_are_written_without_changing_input(self):
        from scripts.build_figures import configure_style, render_model_comparison
        summary = {'bert': {'with_context': {'test': {'accuracy': .8, 'macro_f1': .75}},
                            'without_context': {'test': {'accuracy': .5, 'macro_f1': .4}}},
                   'baseline': {'with_context': {'accuracy': .7, 'macro_f1': .65},
                                'without_context': {'accuracy': .4, 'macro_f1': .3}}}
        before = copy.deepcopy(summary)
        with tempfile.TemporaryDirectory(prefix='entre-lineas-figures-') as tmp:
            configure_style()
            render_model_comparison(summary, Path(tmp))
            for extension in ['pdf', 'svg', 'png']:
                artifact = Path(tmp) / f'model_comparison.{extension}'
                self.assertGreater(artifact.stat().st_size, 1000)
        self.assertEqual(summary, before)


if __name__ == '__main__':
    unittest.main()

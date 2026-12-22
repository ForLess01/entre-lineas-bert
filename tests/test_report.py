"""Report integrity gates, independent of model downloads or LaTeX."""
import subprocess
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def fixture():
    model = dict(base_model='dccuchile/bert-base-spanish-wwm-cased', resolved_revision='a'*40)
    return dict(status='completed', corpus_sha256='b'*64,
                bert={'with_context': model.copy(), 'without_context': model.copy()})


class ReportIntegrityTests(unittest.TestCase):
    def test_matching_model_and_corpus_are_accepted(self):
        from scripts.build_report import validate_summary
        validate_summary(fixture(), 'b'*64)

    def test_stale_corpus_is_rejected(self):
        from scripts.build_report import validate_summary
        with self.assertRaisesRegex(ValueError, 'corpus'):
            validate_summary(fixture(), 'c'*64)

    def test_different_source_revisions_are_rejected(self):
        from scripts.build_report import validate_summary
        summary = fixture()
        summary['bert']['without_context']['resolved_revision'] = 'd'*40
        with self.assertRaisesRegex(ValueError, 'revision'):
            validate_summary(summary, 'b'*64)

    def test_random_smoke_fixture_is_not_reported_as_beto(self):
        from scripts.build_report import validate_summary
        summary = fixture()
        summary['bert']['with_context']['base_model'] = '/tmp/random_bert_fixture'
        with self.assertRaisesRegex(ValueError, 'BETO'):
            validate_summary(summary, 'b'*64)

    def test_missing_summary_public_cli_preserves_existing_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            scratch = Path(tmp)
            (scratch/'scripts').mkdir()
            (scratch/'report').mkdir()
            shutil.copyfile(ROOT/'scripts/build_report.py', scratch/'scripts/build_report.py')
            pdf = scratch/'report/informe_entre_lineas_preliminar.pdf'
            before = b'%PDF-existing-artifact-must-stay-unchanged'
            pdf.write_bytes(before)
            result = subprocess.run([sys.executable, 'scripts/build_report.py', '--run', str(scratch/'missing-run')],
                                    cwd=scratch, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('No completed BETO summary', result.stderr)
            self.assertEqual(pdf.read_bytes(), before)



if __name__ == '__main__':
    unittest.main()

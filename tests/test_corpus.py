"""Public-CLI checks for the constructed corpus, without modifying project data."""
import collections
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class CorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="entre-lineas-corpus-")
        cls.output = Path(cls.temp.name) / "first"
        cls.result = subprocess.run(
            [sys.executable, str(ROOT / "scripts/build_corpus.py"),
             "--scenarios", str(ROOT / "data/scenarios.json"),
             "--output-dir", str(cls.output)],
            text=True, capture_output=True, check=True,
        )
        cls.raw = (cls.output / "corpus.jsonl").read_bytes()
        cls.rows = [json.loads(line) for line in cls.raw.decode().splitlines()]
        cls.manifest = json.loads((cls.output / "manifest.json").read_text())

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_public_cli_reports_success(self):
        self.assertIn("360 examples", self.result.stdout)
        self.assertEqual(self.result.stderr, "")

    def test_deterministic_rebuild(self):
        second = Path(self.temp.name) / "second"
        subprocess.run([sys.executable, str(ROOT / "scripts/build_corpus.py"),
                        "--scenarios", str(ROOT / "data/scenarios.json"),
                        "--output-dir", str(second)], check=True, capture_output=True)
        self.assertEqual(self.raw, (second / "corpus.jsonl").read_bytes())
        self.assertEqual(self.manifest, json.loads((second / "manifest.json").read_text()))

    def test_schema_ids_pairs_and_provenance(self):
        expected = {"id", "group_id", "split", "instruction", "context", "label",
                    "category", "target_span", "rationale", "correction", "provenance"}
        self.assertEqual(len(self.rows), 360)
        self.assertEqual(len({r["id"] for r in self.rows}), 360)
        self.assertEqual(len({(r["instruction"], r["context"]) for r in self.rows}), 360)
        for row in self.rows:
            self.assertEqual(set(row), expected)
            self.assertTrue(all(isinstance(value, str) for value in row.values()))
            self.assertEqual(row["provenance"], "constructed_ai_assisted")
            self.assertTrue(row["rationale"].strip())
            self.assertTrue(row["correction"].strip())
            if row["label"] == "clear":
                self.assertEqual(row["target_span"], "")
            else:
                self.assertTrue(row["target_span"])
                self.assertIn(row["target_span"], row["instruction"])

    def test_group_splits_and_balance(self):
        groups = collections.defaultdict(set)
        for row in self.rows:
            groups[row["group_id"]].add(row["split"])
        self.assertEqual(len(groups), 60)
        self.assertTrue(all(len(splits) == 1 for splits in groups.values()))
        self.assertEqual(collections.Counter(next(iter(v)) for v in groups.values()),
                         {"train": 40, "validation": 10, "test": 10})
        for split in ("train", "validation", "test"):
            counts = collections.Counter(r["label"] for r in self.rows if r["split"] == split)
            self.assertEqual(set(counts), {"clear", "ambiguous", "incomplete"})
            self.assertEqual(len(set(counts.values())), 1)

    def test_context_contrast_and_correction(self):
        for group in {r["group_id"] for r in self.rows}:
            rows = [r for r in self.rows if r["group_id"] == group]
            repeated = collections.defaultdict(set)
            for row in rows:
                repeated[row["instruction"]].add(row["label"])
            self.assertTrue(any(labels == {"clear", "ambiguous", "incomplete"}
                                for labels in repeated.values()))
            self.assertTrue(any(not r["context"] and r["label"] == "clear" for r in rows))

    def test_s001_context_supplies_competing_candidates(self):
        # Annotation fixture: guards the corrected authored example, not a
        # general-purpose semantic test of ambiguity.
        rows = [r for r in self.rows if r["group_id"] == "S001"]
        base = "Revise los archivos y corrija el documento indicado."
        incomplete = [r for r in rows if r["label"] == "incomplete"]
        self.assertTrue(all(r["instruction"] == base for r in incomplete))
        for row in incomplete:
            self.assertNotIn("el informe y el anexo", row["instruction"])
            self.assertNotIn("informe", row["context"])
            self.assertNotIn("anexo", row["context"])
        ambiguous = next(r for r in rows if r["label"] == "ambiguous")
        self.assertIn("informe", ambiguous["context"])
        self.assertIn("anexo", ambiguous["context"])
        resolved = next(r for r in rows if r["label"] == "clear" and r["context"])
        self.assertIn("únicamente al informe", resolved["context"])

    def test_manifest_hash_and_counts(self):
        self.assertEqual(self.manifest["sha256"], hashlib.sha256(self.raw).hexdigest())
        self.assertEqual(self.manifest["examples"], 360)
        self.assertEqual(self.manifest["groups"], 60)
        self.assertEqual(self.manifest["label_counts"],
                         {"clear": 120, "ambiguous": 120, "incomplete": 120})


if __name__ == "__main__":
    unittest.main()

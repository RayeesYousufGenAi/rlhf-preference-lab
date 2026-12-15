import json
import tempfile
import unittest
from pathlib import Path

from rlhf_lab.cli import load_preferences, main
from rlhf_lab.engine import PreferenceRecord, cohens_kappa, compute_elo_ratings, export_dpo_jsonl


class TestRlhfLab(unittest.TestCase):
    def test_elo_and_dpo_export(self):
        dataset = Path(__file__).resolve().parent.parent / "data" / "sample_preferences.jsonl"
        records = load_preferences(dataset)
        elo = compute_elo_ratings(records)
        self.assertGreater(elo["model-alpha"], elo["model-gamma"])

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "dpo.jsonl"
            count = export_dpo_jsonl(records, out)
            self.assertEqual(count, 3)  # 1 TIE excluded
            rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(rows[0]["annotation_source"], "human_preference")
            self.assertIn("chosen", rows[0])
            self.assertIn("rejected", rows[0])

    def test_cohens_kappa_and_validation(self):
        kappa = cohens_kappa(["A", "B", "A", "TIE", "B"], ["A", "B", "A", "A", "B"])
        self.assertGreater(kappa, 0.65)
        with self.assertRaises(ValueError):
            PreferenceRecord("x", "p", "m1", "m1", "r1", "r2", "A", "r").validate()
        with self.assertRaises(ValueError):
            cohens_kappa(["A"], ["A", "B"])

    def test_cli_runs(self):
        dataset = Path(__file__).resolve().parent.parent / "data" / "sample_preferences.jsonl"
        self.assertEqual(main(["--input", str(dataset)]), 0)


if __name__ == "__main__":
    unittest.main()

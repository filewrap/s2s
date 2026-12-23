import unittest
from unittest.mock import patch

from ops import clean_trial as t


class TrialTests(unittest.TestCase):
    def test_counts_and_duration(self):
        rows = [[g, "unused", "text", 225000] for g in t.GROUPS for _ in range(128)]
        self.assertTrue(t.coverage(rows)["coverage_ok"])
        self.assertFalse(t.coverage(rows[:-1])["coverage_ok"])
        rows[0][3] -= 1
        self.assertFalse(t.coverage(rows)["coverage_ok"])

    def test_endpoint(self):
        start = {g: {"cer": 0.3, "wer": 0.4} for g in t.GROUPS}
        end = {g: {"cer": 0.02, "wer": 0.1} for g in t.GROUPS}
        self.assertTrue(t.comparison(start, end)["cer_at_2"]["all"])
        end["en_us"]["cer"] = 0.25
        output = t.comparison(start, end)
        self.assertFalse(output["cer_at_2"]["all"])
        self.assertTrue(output["cer_at_25"]["all"])
        self.assertAlmostEqual(output["delta_from_source"]["en_us"]["cer"], -0.05)
        end["en_us"]["cer"] = 0.25001
        self.assertFalse(t.comparison(start, end)["cer_at_25"]["all"])
        end["hi_in"]["wer"] = float("nan")
        with self.assertRaises(ValueError):
            t.comparison(start, end)

    @patch("ops.clean_trial.run_pair")
    @patch("ops.clean_trial.inspect")
    def test_explicit_gates(self, inspect, run):
        args = ["--spec", "spec.json"]
        inspect.return_value = ({"coverage_ok": True},)
        t.main(args)
        with self.assertRaises(ValueError):
            t.main(args + ["--run"])
        inspect.return_value = ({"coverage_ok": False},)
        with self.assertRaises(ValueError):
            t.main(args + ["--run", "--sha256", "x", "--out", "tmp"])
        run.assert_not_called()

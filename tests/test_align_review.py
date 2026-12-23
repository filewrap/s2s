import itertools
import json
import unittest

import numpy as np

from voice.align_review import _viterbi, align
from voice.text import IDS, SYMBOLS, encode, greedy


def emissions(s):
    result = np.full((len(s), len(SYMBOLS)), -np.inf)
    for i, c in enumerate(s):
        result[i, IDS[c] if c != "_" else 0] = 0
    return result


class AlignmentTests(unittest.TestCase):
    def test_span_and_trailing_blank(self):
        scores = emissions("_aa_ b__")
        scores.setflags(write=False)
        result = align(scores, "a b", 8)
        self.assertEqual(result["flags"], [])
        self.assertEqual(result["confidence"], 1.0)
        self.assertEqual(
            [(w["word"], w["start_s"], w["end_s"]) for w in result["words"]],
            [("a", 1.0, 3.0), ("b", 5.0, 6.0)],
        )
        json.dumps(result, allow_nan=False)

    def test_repeated_label_requires_blank(self):
        self.assertEqual(align(emissions("a_a"), "aa", 3)["words"][0]["end_s"], 3)
        for value in ("aa", "aaa", "_a_"):
            with self.assertRaises(ValueError):
                align(emissions(value), "aa", 3)

    def test_indic_and_adjacent_distinct(self):
        label = "यह सही है"
        result = align(emissions(label), label, 0.9)
        self.assertEqual([w["word"] for w in result["words"]], label.split())
        self.assertEqual(result["weak_words"], 0)

    def test_weak_character(self):
        scores = emissions("text hi")
        scores[2, IDS["x"]] = np.log(0.001)
        scores[2, IDS["s"]] = np.log(0.999)
        result = align(scores, "text hi", 1)
        self.assertEqual(result["flags"], ["weak_word_support"])
        self.assertEqual(result["weak_words"], 1)
        self.assertTrue(result["words"][0]["weak"])
        self.assertFalse(result["words"][1]["weak"])
        self.assertAlmostEqual(result["confidence"], 0.001 ** (1 / 6))

    def test_matches_exhaustive_path_score(self):
        probs = np.random.default_rng(83).dirichlet(np.ones(3), size=6)
        scores = np.full((6, len(SYMBOLS)), -np.inf)
        symbols = [0, IDS["a"], IDS["b"]]
        scores[:, symbols] = np.log(probs)
        for ref in ["a", "ab", "aa", "aab", "aba", "bbb"]:
            best = max(
                sum(scores[i, c] for i, c in enumerate(path))
                for path in itertools.product(symbols, repeat=6)
                if greedy(path) == ref
            )
            labels = np.zeros(2 * len(ref) + 1, dtype=int)
            labels[1::2] = encode(ref)
            chosen = labels[_viterbi(scores, encode(ref))]
            self.assertEqual(greedy(chosen), ref)
            self.assertAlmostEqual(best, scores[np.arange(6), chosen].sum())

    def test_invalid(self):
        for label in ("", " ", "A"):
            with self.assertRaises(ValueError):
                align(emissions("a"), label, 1)
        for duration in (0, -1, float("nan")):
            with self.assertRaises(ValueError):
                align(emissions("a"), "a", duration)
        for x in (
            emissions("a")[:, 1:],
            emissions(""),
            emissions("a") + np.nan,
            np.zeros_like(emissions("a")),
        ):
            with self.assertRaises(ValueError):
                align(x, "a", 1)

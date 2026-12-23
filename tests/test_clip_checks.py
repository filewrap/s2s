import json
import unittest

import numpy as np

from voice.clip_checks import inspect_clip


class ClipChecks(unittest.TestCase):
    def setUp(self):
        self.tone = np.sin(2 * np.pi * np.arange(16000) / 40) * 0.25
        self.padded = np.pad(self.tone, 1600)

    def test_clean(self):
        self.padded.setflags(write=False)
        result = inspect_clip(self.padded, "साफ़ आवाज़", "साफ़ आवाज़")
        self.assertEqual(result["flags"], [])
        self.assertEqual(result["duration_s"], 1.2)
        json.dumps(result, allow_nan=False)

    def test_malformed(self):
        for bad in ([], [[0.0]], [1], [np.nan], [np.inf], [-1.2]):
            with self.assertRaises(ValueError):
                inspect_clip(bad, "", "")

    def test_silence_and_dc(self):
        for level in (0.0, 0.2):
            result = inspect_clip(np.full(16000, level), "शब्द", "")
            self.assertEqual(result["flags"], ["silence", "empty_hypothesis"])
            json.dumps(result, allow_nan=False)

    def test_quiet_and_clipped(self):
        self.assertIn("low_level", inspect_clip(self.padded * 0.03, "x", "x")["flags"])
        self.padded[2000:2100] = -1
        self.assertIn("clipping", inspect_clip(self.padded, "x", "x")["flags"])

    def test_boundary(self):
        for pad, flag in [((0, 1600), "start"), ((1600, 0), "end")]:
            result = inspect_clip(np.pad(self.tone, pad), "x", "x")
            self.assertEqual(result["flags"], [flag + "_truncation_risk"])

    def test_neighbors(self):
        result = inspect_clip(
            self.padded,
            "अब पढ़ें",
            "पहले लिखें। अब पढ़ें। फिर SAVE!",
            "आप पहले लिखें।",
            "फिर save करें",
        )
        self.assertEqual(result["previous_overlap_words"], 2)
        self.assertEqual(result["next_overlap_words"], 2)
        self.assertEqual(
            result["flags"], ["previous_text_overlap", "next_text_overlap"]
        )

    def test_repetition_and_short_match(self):
        result = inspect_clip(
            self.padded, "हम बोल रहे हैं", "हम बोल रहे हैं", "वहाँ हम", "रहे हैं कुछ"
        )
        self.assertEqual(result["flags"], [])

    def test_nasal_spelling_for_hints(self):
        result = inspect_clip(self.padded, "रखें", "रखें यहां पर", next_text="यहाँ पर देखें")
        self.assertEqual(result["next_overlap_words"], 2)

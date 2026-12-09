import unittest
from pathlib import Path

import cv2

from textocr.detector import Detection
from textocr.hybrid import _drop_substring_fragments, reading_order, recognize_hybrid, vote_words
from textocr.recognizer import configure_tesseract

ROOT = Path(__file__).resolve().parents[1]


def word(text, x=10, y=10, w=40, h=20, conf=90):
    return Detection((x, y, w, h), conf, text)


class VoteTests(unittest.TestCase):
    def test_word_read_by_a_single_pass_is_rejected(self):
        # Typical pictogram hallucination: one confident pass, nothing elsewhere.
        kept = vote_words({"a": [word("NO", conf=95)], "b": [], "c": []})
        self.assertEqual(kept, [])

    def test_unstable_readings_at_same_place_are_rejected(self):
        kept = vote_words({"a": [word("NO")], "b": [word("N0")], "c": [word("MO")]})
        self.assertEqual(kept, [])

    def test_same_text_from_two_passes_is_kept_once(self):
        kept = vote_words({"a": [word("Hello", conf=80)], "b": [word("hello", x=12, conf=92)]})
        self.assertEqual([(d.text, d.score) for d in kept], [("hello", 92)])

    def test_two_detections_from_one_pass_do_not_count_as_agreement(self):
        kept = vote_words({"a": [word("wall"), word("wall", x=11)]})
        self.assertEqual(kept, [])

    def test_accented_spelling_is_preferred_when_two_passes_give_it(self):
        kept = vote_words({
            "eng6": [word("deja", conf=95)], "eng11": [word("deja", conf=95)],
            "fra11_1x": [word("déjà", conf=90)], "fra11_2x": [word("déjà", conf=91)],
        })
        self.assertEqual([d.text for d in kept], ["déjà"])

    def test_fragment_inside_longer_word_is_dropped(self):
        kept = _drop_substring_fragments([word("MARKET", x=482, w=172),
                                          word("KET", x=568, w=87), word("SQUARE", x=686, w=168)])
        self.assertEqual([d.text for d in kept], ["MARKET", "SQUARE"])

    def test_reading_order_is_line_by_line(self):
        ordered = reading_order([word("DETECTION", x=200, y=12), word("TEXT", x=10, y=14),
                                 word("LINE", x=150, y=80), word("SECOND", x=10, y=81)])
        self.assertEqual([d.text for d in ordered], ["TEXT", "DETECTION", "SECOND", "LINE"])


class HybridControlTests(unittest.TestCase):
    """Synthetic controls with real Tesseract; they do not measure real-photo accuracy."""

    @classmethod
    def setUpClass(cls):
        configure_tesseract()

    def read(self, relative):
        detections, diagnostics = recognize_hybrid(cv2.imread(str(ROOT / relative)))
        self.assertIn("page_passes", diagnostics)
        return [d.text for d in detections]

    def test_demo_sign(self):
        self.assertEqual(self.read("data/demo/demo_sign.png"), ["HELLO", "TEXT"])

    def test_french_accents_are_kept(self):
        self.assertEqual(self.read("data/ocr_quality_samples/french_accents.png"),
                         ["École", "française", "déjà", "vue"])

    def test_no_text_control_returns_nothing(self):
        self.assertEqual(self.read("data/ocr_quality_samples/no_text.png"), [])


if __name__ == "__main__":
    unittest.main()

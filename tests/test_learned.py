import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from textocr import learned
from textocr.detector import Detection
from textocr.recognizer import configure_tesseract

ROOT = Path(__file__).resolve().parents[1]


def word(text, conf=80.0):
    return Detection((0, 0, 10, 10), conf, text)


class FilterTests(unittest.TestCase):
    def test_short_word_kept_next_to_real_word(self):
        kept = learned.filter_line([word("live"), word("in"), word("the"), word("moment")])
        self.assertEqual([w.text for w in kept], ["live", "in", "the", "moment"])

    def test_line_of_short_fragments_is_dropped(self):
        self.assertEqual(learned.filter_line([word("NO"), word("4")]), [])

    def test_symbol_only_words_are_dropped(self):
        kept = learned.filter_line([word("©..."), word("Hello")])
        self.assertEqual([w.text for w in kept], ["Hello"])

    def test_network_input_size_is_bounded_multiple_of_32(self):
        for shape in ((300, 400), (720, 1280), (3000, 4000)):
            side = learned.network_long_side(np.zeros(shape + (3,), dtype=np.uint8))
            self.assertEqual(side % 32, 0)
            self.assertTrue(1280 <= side <= 1920)

    def test_rectified_box_maps_back_inside_image(self):
        image = np.full((100, 200, 3), 255, dtype=np.uint8)
        quad = np.array([[20, 30], [120, 30], [120, 60], [20, 60]], dtype=np.float32)
        crop, inverse = learned.rectify(image, quad)
        self.assertGreaterEqual(crop.shape[0], 30)
        x, y, w, h = learned.map_box(inverse, (0, 0, crop.shape[1], crop.shape[0]), image.shape)
        self.assertTrue(abs(x - 20) <= 2 and abs(y - 30) <= 2 and abs(w - 100) <= 3 and abs(h - 30) <= 3)

    def test_degenerate_region_is_skipped(self):
        image = np.full((100, 200, 3), 255, dtype=np.uint8)
        quad = np.array([[20, 30], [120, 30], [70, 30], [20, 30.5]], dtype=np.float32)
        self.assertEqual(learned.rectify(image, quad), (None, None))

    def test_missing_model_gives_clear_error(self):
        learned._model.cache_clear()
        with patch.object(learned, "MODEL_PATH", ROOT / "models" / "absent.onnx"):
            with self.assertRaises(RuntimeError) as ctx:
                learned.detect_regions(np.zeros((64, 64, 3), dtype=np.uint8))
        learned._model.cache_clear()
        self.assertIn("README", str(ctx.exception))


class LearnedControlTests(unittest.TestCase):
    """Synthetic controls with the real model and Tesseract; not a measure of real-photo accuracy."""

    @classmethod
    def setUpClass(cls):
        configure_tesseract()

    def read(self, relative):
        detections, diagnostics = learned.recognize_learned(cv2.imread(str(ROOT / relative)))
        self.assertIn("regions", diagnostics)
        return [d.text for d in detections]

    def test_demo_sign(self):
        self.assertEqual(self.read("data/demo/demo_sign.png"), ["HELLO", "TEXT"])

    def test_french_accents(self):
        self.assertEqual(self.read("data/ocr_quality_samples/french_accents.png"),
                         ["École", "française", "déjà", "vue"])

    def test_multiline_reading_order(self):
        self.assertEqual(self.read("data/ocr_quality_samples/multiline_text.png"),
                         ["TEXT", "DETECTION", "SECOND", "LINE"])

    def test_no_text_control(self):
        self.assertEqual(self.read("data/ocr_quality_samples/no_text.png"), [])


if __name__ == "__main__":
    unittest.main()

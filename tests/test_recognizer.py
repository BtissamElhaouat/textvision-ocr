import unittest
from unittest.mock import patch

import numpy as np

from textocr.recognizer import recognize_page, recognize_page_auto


def fake_tesseract_data(words, confidences):
    count = len(words)
    return {
        "level": [5] * count,
        "text": words,
        "conf": [str(value) for value in confidences],
        "left": [10 + index * 35 for index in range(count)],
        "top": [20] * count,
        "width": [30] * count,
        "height": [20] * count,
    }


class PageRecognitionTests(unittest.TestCase):
    def test_symbol_only_fragments_are_not_returned_as_words(self):
        image = np.full((100, 160, 3), 255, dtype=np.uint8)
        with patch("textocr.recognizer.pytesseract.image_to_data",
                   return_value=fake_tesseract_data(["©..."], [70])):
            detections = recognize_page(
                image, lang="eng", psm=6, ignore_symbol_only=True,
            )
        self.assertEqual(detections, [])

    def test_auto_selector_rejects_symbol_fragment_in_favor_of_words(self):
        image = np.full((100, 160, 3), 255, dtype=np.uint8)
        outputs = [
            fake_tesseract_data(["©..."], [70]),
            fake_tesseract_data(["Hello!", "Hola!"], [92, 94]),
        ]
        with patch("textocr.recognizer.pytesseract.image_to_data", side_effect=outputs):
            detections, psm, _language, candidates = recognize_page_auto(image, lang="eng")
        self.assertEqual(psm, 11)
        self.assertEqual([d.text for d in detections], ["Hello!", "Hola!"])
        self.assertEqual([item["word_count"] for item in candidates], [0, 2])

    def test_auto_selector_rejects_candidates_made_only_of_short_fragments(self):
        image = np.full((100, 160, 3), 255, dtype=np.uint8)
        outputs = [
            fake_tesseract_data(["Eh", '"4'], [80, 63]),
            fake_tesseract_data(["Eh", '"4'], [80, 63]),
        ]
        with patch("textocr.recognizer.pytesseract.image_to_data", side_effect=outputs):
            detections, _psm, _language, candidates = recognize_page_auto(
                image, lang="eng",
            )
        self.assertEqual(detections, [])
        self.assertEqual([item["word_count"] for item in candidates], [0, 0])

    def test_auto_selector_filters_low_confidence_scene_fragments(self):
        image = np.full((100, 160, 3), 255, dtype=np.uint8)
        outputs = [
            fake_tesseract_data(
                ["live", "(n", "the", "moment", "se", "AA", "if", "4K", "ee"],
                [91, 62, 91, 95, 14, 27, 31, 0, 35],
            ),
            fake_tesseract_data([], []),
        ]
        with patch("textocr.recognizer.pytesseract.image_to_data", side_effect=outputs):
            detections, psm, _language, _candidates = recognize_page_auto(
                image, lang="eng",
            )
        self.assertEqual(psm, 6)
        self.assertEqual([d.text for d in detections], ["live", "(n", "the", "moment"])


if __name__ == "__main__":
    unittest.main()

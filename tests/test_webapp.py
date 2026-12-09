import io
import json
import re
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from textocr.webapp import app


class WebAppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        app.config.update(TESTING=True)
        cls.demo_bytes = (Path(__file__).resolve().parents[1] / "data" / "demo" / "demo_sign.png").read_bytes()

    def setUp(self):
        self.client = app.test_client()

    def post_image(self, content, filename="sample.png", extra=None):
        data = {"image": (io.BytesIO(content), filename, "image/png"),
                "detector": "mser_grouped", "psm": "8", "language": "eng+fra"}
        if extra:
            data.update(extra)
        return self.client.post("/analyze", data=data, content_type="multipart/form-data")

    def test_home_page_has_upload_controls(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Choisir une image", response.data)
        self.assertIn(b"Analyser l\xe2\x80\x99image", response.data)
        self.assertIn(b"connected_components", response.data)
        self.assertIn(b"tesseract_page", response.data)
        self.assertIn(b"value=\"auto\" selected", response.data)
        self.assertIn(b"value=\"learned\" selected", response.data)
        self.assertIn(b"Options avanc", response.data)
        self.assertIn(b"fra", response.data)

    def test_text_image_renders_predictions_and_downloads(self):
        response = self.post_image(self.demo_bytes, "demo.png", {"language": "auto"})
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Image originale charg\xc3\xa9e", response.data)
        self.assertIn(b"Image annot\xc3\xa9e avec bo\xc3\xaetes de texte", response.data)
        self.assertIn(b"HELLO", response.data)
        self.assertIn(b"TEXT", response.data)
        self.assertIn("confiance fournie par Tesseract".encode("utf-8"), response.data)

        download_match = re.search(rb'href="(/download/[^/]+/json)"', response.data)
        self.assertIsNotNone(download_match)
        base_path = download_match.group(1).decode("ascii").rsplit("/", 1)[0]
        json_response = self.client.get(base_path + "/json")
        text_response = self.client.get(base_path + "/text")
        image_response = self.client.get(base_path + "/annotated")
        self.assertEqual(json_response.status_code, 200)
        self.assertEqual(text_response.status_code, 200)
        self.assertEqual(image_response.status_code, 200)
        payload = json.loads(json_response.data.decode("utf-8"))
        self.assertEqual(payload["image"], "demo.png")
        self.assertGreaterEqual(payload["count"], 1)
        self.assertIn(b"HELLO", text_response.data)
        self.assertTrue(image_response.data.startswith(b"\xff\xd8"))
        self.assertIn("attachment;", image_response.headers["Content-Disposition"])

    def test_jpeg_image_is_accepted(self):
        jpeg = io.BytesIO()
        with Image.open(io.BytesIO(self.demo_bytes)) as source:
            source.convert("RGB").save(jpeg, format="JPEG", quality=95)
        response = self.post_image(jpeg.getvalue(), "demo.jpeg")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"HELLO", response.data)
        self.assertIn(b"TEXT", response.data)

    def test_tesseract_page_uses_a_full_page_psm_and_downloads_text(self):
        response = self.post_image(self.demo_bytes, "demo.png",
                                   {"detector": "tesseract_page", "psm": "8"})
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"HELLO", response.data)
        self.assertIn(b"TEXT", response.data)
        download_match = re.search(rb'href="(/download/[^/]+/json)"', response.data)
        self.assertIsNotNone(download_match)
        base_path = download_match.group(1).decode("ascii").rsplit("/", 1)[0]
        payload = json.loads(self.client.get(base_path + "/json").data.decode("utf-8"))
        self.assertEqual(payload["psm"], 11)
        self.assertEqual(payload["detector"], "tesseract_page")

    def test_automatic_mode_compares_page_segmentation_without_user_choice(self):
        response = self.post_image(
            self.demo_bytes, "demo.png",
            {"detector": "auto", "psm": "auto", "language": "auto"},
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"choisi automatiquement", response.data)
        self.assertIn(b"HELLO", response.data)
        self.assertIn(b"TEXT", response.data)
        download_match = re.search(rb'href="(/download/[^/]+/json)"', response.data)
        self.assertIsNotNone(download_match)
        base_path = download_match.group(1).decode("ascii").rsplit("/", 1)[0]
        payload = json.loads(self.client.get(base_path + "/json").data.decode("utf-8"))
        self.assertEqual(payload["requested_detector"], "auto")
        self.assertEqual(payload["requested_psm"], "auto")
        self.assertIn(payload["psm"], (6, 11))
        self.assertEqual(
            [(item["language"], item["psm"]) for item in payload["psm_candidates"]],
            [("eng", 6), ("eng", 11), ("fra", 6), ("fra", 11)],
        )

    def test_automatic_mode_selects_french_for_accented_control(self):
        project = Path(__file__).resolve().parents[1]
        image = (project / "data" / "ocr_quality_samples" / "french_accents.png").read_bytes()
        response = self.post_image(
            image, "french_accents.png",
            {"detector": "auto", "psm": "auto", "language": "auto"},
        )
        self.assertEqual(response.status_code, 200)
        for word in ("École", "française", "déjà", "vue"):
            self.assertIn(word.encode("utf-8"), response.data)
        download_match = re.search(rb'href="(/download/[^/]+/json)"', response.data)
        self.assertIsNotNone(download_match)
        base_path = download_match.group(1).decode("ascii").rsplit("/", 1)[0]
        payload = json.loads(self.client.get(base_path + "/json").data.decode("utf-8"))
        self.assertEqual(payload["language"], "fra")

    def test_french_language_model_recognizes_accents_on_page(self):
        project = Path(__file__).resolve().parents[1]
        image = (project / "data" / "ocr_quality_samples" / "french_accents.png").read_bytes()
        response = self.post_image(image, "french_accents.png",
                                   {"detector": "tesseract_page", "psm": "6", "language": "fra"})
        self.assertEqual(response.status_code, 200)
        for word in ("École", "française", "déjà", "vue"):
            self.assertIn(word.encode("utf-8"), response.data)

    def test_blank_image_displays_no_text_message(self):
        blank = np.full((240, 400, 3), 255, dtype=np.uint8)
        ok, encoded = cv2.imencode(".png", blank)
        self.assertTrue(ok)
        response = self.post_image(encoded.tobytes(), "blank.png")
        self.assertEqual(response.status_code, 200)
        self.assertIn("Aucune zone de texte n’a été détectée".encode("utf-8"), response.data)
        self.assertIn(b"0 zone", response.data)

    def test_automatic_mode_does_not_report_blank_image_as_text(self):
        blank = np.full((240, 400, 3), 255, dtype=np.uint8)
        ok, encoded = cv2.imencode(".png", blank)
        self.assertTrue(ok)
        response = self.post_image(
            encoded.tobytes(), "blank.png",
            {"detector": "auto", "psm": "auto", "language": "auto"},
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn("Aucune zone de texte n’a été détectée".encode("utf-8"), response.data)
        self.assertIn(b"0 zone", response.data)

    def test_hybrid_mode_reads_demo_and_reports_vote_diagnostics(self):
        response = self.post_image(self.demo_bytes, "demo.png",
                                   {"detector": "hybrid", "psm": "auto", "language": "auto"})
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"HELLO", response.data)
        self.assertIn(b"TEXT", response.data)
        match = re.search(rb'href="(/download/[^/]+)/json"', response.data)
        self.assertIsNotNone(match)
        base = match.group(1).decode("ascii")
        payload = json.loads(self.client.get(base + "/json").data.decode("utf-8"))
        self.assertEqual(payload["detector"], "hybrid")
        self.assertEqual(len(payload["hybrid_diagnostics"]["page_passes"]), 6)
        report = self.client.get(base + "/text").data.decode("utf-8")
        self.assertIn("Hybride v2", report)

    def test_corrupt_image_displays_clear_validation_error(self):
        response = self.post_image(b"not an image", "broken.jpg")
        self.assertEqual(response.status_code, 200)
        self.assertIn("ne contient pas une image JPG".encode("utf-8"), response.data)

    def test_unsupported_extension_displays_clear_validation_error(self):
        response = self.post_image(b"image", "photo.gif")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Format non accept", response.data)

    def test_missing_tesseract_displays_setup_error(self):
        with patch("textocr.webapp.configure_tesseract", side_effect=RuntimeError("Tesseract introuvable.")):
            response = self.post_image(self.demo_bytes, "demo.png")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Installe Tesseract OCR", response.data)


if __name__ == "__main__":
    unittest.main()

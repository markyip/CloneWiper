"""SSCD copy-detection accepts real copies and rejects a recolor or a different picture."""
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.engine import (
    EMBEDDING_INPUT_SIZE,
    EMBEDDING_MODEL_FILENAME,
    ScanEngine,
    is_embedding_model_downloaded,
)


def _engine() -> ScanEngine:
    engine = ScanEngine()
    engine.phash_cache_enabled = False
    engine.md5_cache_enabled = False
    return engine


def _picture(fill_swap: bool = False) -> Image.Image:
    image = Image.new("RGB", (1200, 800), (230, 220, 200))
    draw = ImageDraw.Draw(image)
    draw.rectangle((80, 60, 700, 500), fill=(20, 90, 160))
    draw.ellipse((760, 120, 1120, 620), fill=(180, 40, 40))
    draw.polygon([(100, 700), (400, 520), (700, 740)], fill=(40, 140, 70))
    if fill_swap:
        red, green, blue = image.split()
        image = Image.merge("RGB", (blue, green, red))
    return image


class EmbeddingVerificationTests(unittest.TestCase):
    def test_model_constants_match_the_sscd_file(self):
        self.assertEqual(EMBEDDING_MODEL_FILENAME, "sscd_disc_mixup.onnx")
        self.assertEqual(EMBEDDING_INPUT_SIZE, 320)

    @unittest.skipUnless(is_embedding_model_downloaded(), "SSCD model is not in the local cache")
    def test_copies_pass_and_recolor_or_unrelated_fail(self):
        engine = _engine()
        with tempfile.TemporaryDirectory() as folder:
            base_path = Path(folder) / "base.jpg"
            copy_path = Path(folder) / "copy.jpg"
            other_path = Path(folder) / "other.jpg"
            recolor_path = Path(folder) / "recolor.jpg"
            base = _picture()
            base.save(base_path, quality=95)
            buffer = io.BytesIO()
            base.save(buffer, format="JPEG", quality=60)
            Image.open(buffer).convert("RGB").save(copy_path, quality=90)
            _picture(fill_swap=True).save(recolor_path, quality=95)
            other = Image.new("RGB", (1200, 800), (8, 8, 8))
            ImageDraw.Draw(other).rectangle((200, 200, 900, 600), fill=(250, 250, 250))
            other.save(other_path, quality=95)

            self.assertTrue(engine._verify_similarity_embedding(str(base_path), str(copy_path)))
            self.assertFalse(engine._verify_similarity_embedding(str(base_path), str(other_path)))
            self.assertFalse(engine._verify_similarity_embedding(str(base_path), str(recolor_path)))
            self.assertIn(
                engine._embedding_provider,
                {"CPUExecutionProvider", "DmlExecutionProvider", "CUDAExecutionProvider"},
            )


if __name__ == "__main__":
    unittest.main()

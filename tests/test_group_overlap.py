"""One photo must land in one group, and lookalikes must not be grouped."""
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from core.engine import ScanEngine


def _photo(seed: int, size=(900, 600)) -> Image.Image:
    """Smooth random scene with enough structure for stable hashes."""
    rng = np.random.default_rng(seed)
    small = Image.fromarray(rng.integers(0, 255, (9, 13, 3), dtype=np.uint8))
    return small.resize(size, Image.Resampling.BICUBIC).filter(ImageFilter.GaussianBlur(3))


def _scan(folders, **modes):
    engine = ScanEngine()
    engine.phash_cache_enabled = False
    engine.md5_cache_enabled = False
    found = []
    engine.results_callback = found.append
    engine.scan_duplicate_files([str(folder) for folder in folders], **modes)
    return [sorted(os.path.basename(path) for path in files) for files in found[-1].values()], found[-1]


SIMILAR = dict(use_imagehash=True, use_multi_hash=True)
SINGLE = dict(use_imagehash=True, use_multi_hash=False)
EXACT = dict(use_imagehash=False, use_multi_hash=False)
ORB = dict(use_imagehash=True, use_multi_hash=True, use_orb_verification=True)


class GroupOverlapTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, True)

    def test_largest_image_is_the_group_reference(self):
        """A thumbnail listed first must not split the full-size copies apart."""
        paths = {}
        for name, size in (("a_tiny", (90, 60)), ("b_mid", (450, 300)), ("c_full", (900, 600))):
            paths[name] = str(self.root / f"{name}.jpg")
            _photo(1, size).save(paths[name])
        too_far_apart = {paths["a_tiny"], paths["c_full"]}
        groups = ScanEngine()._split_unconfirmed(
            {"img_1": list(paths.values())},
            lambda first, second: {first, second} != too_far_apart, 1, lambda done, total: None,
        )
        self.assertEqual(list(groups.values()), [[paths["c_full"], paths["b_mid"]]])

    def test_a_second_split_does_not_overwrite_a_group(self):
        """The ORB and AI checks split groups that were already split once."""
        groups = ScanEngine()._split_unconfirmed(
            {"img_1": ["a1", "a2", "b1", "b2"], "img_1_split": ["c1", "c2"]},
            lambda first, second: first[0] == second[0], 1, lambda done, total: None,
        )
        self.assertEqual(sorted(groups.values()), [["a1", "a2"], ["b1", "b2"], ["c1", "c2"]])

    def test_every_copy_of_a_photo_is_in_one_group(self):
        """Exact twins (same name and time) plus renamed and resized copies."""
        (self.root / "a").mkdir()
        (self.root / "b").mkdir()
        image = _photo(1)
        first = self.root / "a" / "shot.jpg"
        image.save(first, quality=92)
        shutil.copy2(first, self.root / "b" / "shot.jpg")
        shutil.copyfile(first, self.root / "renamed.jpg")
        small = image.resize((450, 300), Image.Resampling.LANCZOS)
        small.save(self.root / "small1.jpg", quality=80)
        shutil.copyfile(self.root / "small1.jpg", self.root / "small2.jpg")
        _photo(2).save(self.root / "other.jpg")
        expected = [["renamed.jpg", "shot.jpg", "shot.jpg", "small1.jpg", "small2.jpg"]]
        for name, mode in (("similar", SIMILAR), ("single", SINGLE), ("orb", ORB)):
            with self.subTest(name):
                self.assertEqual(_scan([self.root], **mode)[0], expected)
        with self.subTest("exact"):
            groups = sorted(_scan([self.root], **EXACT)[0])
            self.assertEqual(groups, [["renamed.jpg", "shot.jpg", "shot.jpg"], ["small1.jpg", "small2.jpg"]])

    def test_overlapping_folders_do_not_match_a_file_with_itself(self):
        inner = self.root / "inner"
        inner.mkdir()
        _photo(3).save(inner / "only.jpg")
        (inner / "song.mp3").write_bytes(b"x" * 5000)
        for mode in (EXACT, SIMILAR, SINGLE):
            self.assertEqual(_scan([self.root, inner], **mode)[0], [])

    def test_identical_documents_survive_visual_verification(self):
        (self.root / "one.pdf").write_bytes(b"%PDF" + b"x" * 5000)
        (self.root / "two.pdf").write_bytes(b"%PDF" + b"x" * 5000)
        self.assertEqual(_scan([self.root], **ORB)[0], [["one.pdf", "two.pdf"]])

    def test_same_layout_with_a_different_part_is_not_a_duplicate(self):
        """The hashes are greyscale and tiny, so a swapped colour looks the same to them."""
        for name, color in (("red", (200, 60, 60)), ("green", (30, 135, 30))):
            image = Image.new("RGB", (800, 800), "white")
            draw = ImageDraw.Draw(image)
            draw.rounded_rectangle((150, 200, 650, 700), 60, fill=(60, 60, 70))
            draw.ellipse((300, 350, 500, 550), fill=color)
            image.save(self.root / f"{name}.png")
        for mode in (SIMILAR, SINGLE, ORB):
            self.assertEqual(_scan([self.root], **mode)[0], [])

    def test_recompressed_and_resized_copies_still_match(self):
        for seed in range(10, 16):
            folder = self.root / str(seed)
            folder.mkdir()
            image = _photo(seed)
            image.save(folder / "full.png")
            image.save(folder / "q35.jpg", quality=35)
            image.resize((240, 160), Image.Resampling.BILINEAR).save(folder / "tiny.webp", quality=70)
        for name, mode in (("similar", SIMILAR), ("single", SINGLE)):
            with self.subTest(name):
                groups = _scan([self.root], **mode)[0]
                self.assertEqual(groups, [["full.png", "q35.jpg", "tiny.webp"]] * 6)

    def test_prescreen_threads_do_not_switch_the_hash_mode(self):
        """The one-hash pre-check used to leave the recommended mode turned off."""
        for index in range(24):
            _photo(index // 2, (300, 200)).save(self.root / f"{index}.png")
        engine = ScanEngine()
        engine.phash_cache_enabled = False
        engine.md5_cache_enabled = False
        seen = []
        original = engine._group_by_similarity_multi_hash

        def capture(groups, **options):
            seen.extend(groups)
            return original(groups, **options)

        engine._group_by_similarity_multi_hash = capture
        engine.scan_duplicate_files([str(self.root)], **SIMILAR)
        self.assertTrue(engine.use_multi_hash)
        self.assertEqual(len(seen), 12)
        self.assertTrue(all(engine._parse_multi_hash_parts(key) for key in seen))

    def test_one_hash_value_cached_as_four_is_recalculated(self):
        engine = ScanEngine()
        engine._phash_db_path = str(self.root / "cache.sqlite3")
        engine._ensure_phash_db()
        engine._phash_cache_put("a.jpg", 1, 1, "multi_hash", "ffee")
        engine._phash_cache_put("b.jpg", 1, 1, "multi_hash", "1_2_3_4")
        engine._flush_cache_writes()
        self.assertIsNone(engine._phash_cache_get("a.jpg", 1, 1, "multi_hash"))
        self.assertEqual(engine._phash_cache_get("b.jpg", 1, 1, "multi_hash"), "1_2_3_4")
        engine._close_phash_db()


if __name__ == "__main__":
    unittest.main()

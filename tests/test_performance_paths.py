"""Performance-path checks: hash size, stat cache, and JPEG thumbnail cache."""
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import Image
from PySide6.QtCore import QPoint
from PySide6.QtWidgets import QApplication

from core.engine import ScanEngine
from core.thumbnail_cache import PersistentThumbnailCache
import tests.isolated_store  # noqa: F401  keeps the real review history untouched
from qt_app import BACKGROUND_FILE_LIMIT, CloneWiperApp, ThumbnailWorker


def _app():
    existing = QApplication.instance()
    return existing if existing is not None else QApplication([])


def _engine() -> ScanEngine:
    engine = ScanEngine()
    engine.phash_cache_enabled = False
    engine.md5_cache_enabled = False
    engine.use_imagehash = True
    engine.use_multi_hash = True
    return engine


class PerformancePathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = _app()

    def test_hash_edge_is_256_and_one_image_feeds_four_hashes(self):
        engine = _engine()
        self.assertEqual(engine.hash_image_size, 256)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "wide.jpg"
            Image.new("RGB", (800, 400), (20, 80, 140)).save(path, quality=85)
            digest = engine.calculate_file_hash(str(path))
        self.assertIsNotNone(digest)
        self.assertTrue(digest.startswith("img_"))
        parts = digest[4:].split("_")
        self.assertEqual(len(parts), 4)
        self.assertTrue(all(parts))

    def test_sorting_reuses_file_stats(self):
        engine = _engine()
        with tempfile.TemporaryDirectory() as folder:
            older = Path(folder) / "older.txt"
            newer = Path(folder) / "newer.txt"
            older.write_bytes(b"aa")
            time.sleep(0.02)
            newer.write_bytes(b"bbb")
            groups = {"small": [str(older)], "large": [str(newer)]}
            first = engine.apply_sorting(groups, "Size (High-Low)")
            self.assertEqual(list(first), ["large", "small"])

            def fail_stat(_path):
                raise AssertionError("stat should be cached")

            original = os.stat
            os.stat = fail_stat
            try:
                second = engine.apply_sorting(groups, "Size (High-Low)")
            finally:
                os.stat = original
            self.assertEqual(list(second), ["large", "small"])

    def test_photo_thumbnails_are_not_stored_on_disk(self):
        self.assertNotIn(".jpg", ThumbnailWorker.PERSISTENT_CACHE_EXTS)
        self.assertNotIn(".cr2", ThumbnailWorker.PERSISTENT_CACHE_EXTS)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            path = Path(folder) / "photo.jpg"
            Image.new("RGB", (320, 180), (10, 20, 30)).save(path, quality=85)
            db_path = Path(folder) / "thumbs.db"
            cache = PersistentThumbnailCache(str(db_path))
            stat = path.stat()
            cache.put(str(path), stat.st_mtime_ns, stat.st_size, 320, 180, b"jpeg-bytes")
            cache.restrict_to_extensions(ThumbnailWorker.PERSISTENT_CACHE_EXTS)
            self.assertIsNone(cache.get_entry(str(path), stat.st_mtime_ns, stat.st_size))

            worker = ThumbnailWorker(str(path), 216, 0.0, cache)
            ready = []
            worker.signals.thumb_ready.connect(lambda *args: ready.append(args))
            worker.run()
            self.assertEqual(len(ready), 1)
            self.assertIsNone(cache.get_entry(str(path), stat.st_mtime_ns, stat.st_size))
            del worker
            del cache

    def test_thumbnail_cache_is_removed_on_clear(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            db_path = Path(folder) / "thumbs.db"
            cache = PersistentThumbnailCache(str(db_path))
            cache.put(r"C:\clips\film.mp4", 1, 2, 16, 9, b"thumb")
            self.assertIsNotNone(cache.get(r"C:\clips\film.mp4", 1, 2))
            cache.clear()
            self.assertFalse(db_path.exists())
            cache.put(r"C:\clips\film.mp4", 1, 2, 16, 9, b"thumb")
            self.assertIsNone(cache.get(r"C:\clips\film.mp4", 1, 2))
            del cache

    def test_smallest_file_uses_size_without_decoding(self):
        engine = _engine()

        def fail_decode(*_args, **_kwargs):
            raise AssertionError("smallest file should not open the image")

        engine._read_image_pixel_dimensions = fail_decode
        with tempfile.TemporaryDirectory() as folder:
            small = Path(folder) / "small.jpg"
            large = Path(folder) / "large.jpg"
            small.write_bytes(b"x" * 10)
            large.write_bytes(b"x" * 1000)
            decisions = engine.compute_quick_select_decisions(
                {"g": [str(large), str(small)]},
                "keep_smallest",
                True,
            )
            self.assertFalse(decisions[str(small)])
            self.assertTrue(decisions[str(large)])

    def test_keep_rule_follows_onto_the_next_page(self):
        window = CloneWiperApp()
        window.resize(1100, 760)
        window.show()
        self.app.processEvents()
        try:
            with tempfile.TemporaryDirectory() as folder:
                groups = {}
                for index in range(120):
                    older = Path(folder) / f"{index:03d}_old.txt"
                    newer = Path(folder) / f"{index:03d}_new.txt"
                    older.write_bytes(b"a")
                    newer.write_bytes(b"bb")
                    os.utime(older, (1_700_000_000, 1_700_000_000))
                    os.utime(newer, (1_700_000_100, 1_700_000_100))
                    groups[f"{index:03d}"] = [str(older), str(newer)]
                window.file_groups = groups
                window.file_groups_raw = dict(groups)
                window._results_summary = "120 groups"
                window.scope_toggle.setChecked(False)
                window._render_page(0)
                self.app.processEvents()
                window._quick_select("newest")
                self.assertEqual(window._quick_select_mode, "newest")
                self.assertFalse(window.selection_state[groups["000"][1]])
                self.assertTrue(window.selection_state[groups["000"][0]])
                self.assertNotIn(groups["110"][0], window.selection_state)
                window._render_page(1)
                self.app.processEvents()
                self.assertFalse(window.selection_state[groups["110"][1]])
                self.assertTrue(window.selection_state[groups["110"][0]])
                self.assertIn("Keeping newest", window.status_label.text())
                page_widget = next(iter(window._group_widgets.values()))
                self.assertEqual(page_widget.model.rowCount(), 2)
        finally:
            window.close()

    def test_same_date_and_size_still_marks_the_other_copies(self):
        engine = _engine()
        with tempfile.TemporaryDirectory() as folder:
            first = Path(folder) / "a.jpg"
            second = Path(folder) / "b.jpg"
            Image.new("RGB", (16, 16), "red").save(first)
            Image.new("RGB", (16, 16), "red").save(second)
            stamp = 1_700_000_000.0
            for path in (first, second):
                os.utime(path, (stamp, stamp))
                engine._file_stat_cache[str(path)] = (path.stat().st_size, stamp, stamp)
            groups = {"g": [str(first), str(second)]}
            for mode in ("newest", "oldest", "keep_smallest", "best_res"):
                decisions = engine.compute_quick_select_decisions(groups, mode, True)
                self.assertEqual(sum(1 for marked in decisions.values() if marked), 1, mode)
                self.assertFalse(decisions[str(first)], mode)
                self.assertTrue(decisions[str(second)], mode)

            size = engine._file_stat_cache[str(second)][0]
            engine._file_stat_cache[str(second)] = (size, stamp, stamp + 50)
            newest = engine.compute_quick_select_decisions(groups, "newest", True)
            self.assertFalse(newest[str(second)])
            self.assertTrue(newest[str(first)])

            original = Path(folder) / "shot.jpg"
            numbered = Path(folder) / "shot (1).jpg"
            translated = Path(folder) / "shot - 複製.jpg"
            for path in (original, numbered, translated):
                Image.new("RGB", (16, 16), "red").save(path)
                os.utime(path, (stamp, stamp))
                engine._file_stat_cache[str(path)] = (path.stat().st_size, stamp, stamp)
            copies = {"g": [str(numbered), str(translated), str(original)]}
            for mode in ("newest", "oldest", "keep_smallest", "best_res"):
                decisions = engine.compute_quick_select_decisions(copies, mode, True)
                self.assertFalse(decisions[str(original)], mode)
                self.assertTrue(decisions[str(numbered)], mode)
                self.assertTrue(decisions[str(translated)], mode)

    def test_keep_buttons_mark_the_visible_groups(self):
        window = CloneWiperApp()
        window.resize(1400, 850)
        window.show()
        self.app.processEvents()
        try:
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
                older = Path(folder) / "old.jpg"
                newer = Path(folder) / "new.jpg"
                Image.new("RGB", (8, 8), "red").save(older)
                Image.new("RGB", (12, 10), "blue").save(newer)
                os.utime(older, (1_700_000_000, 1_700_000_000))
                os.utime(newer, (1_700_000_100, 1_700_000_100))
                window.file_groups = {"g": [str(older), str(newer)]}
                window.file_groups_raw = dict(window.file_groups)
                window._results_summary = "1 group"
                window.footer.setVisible(True)
                window._render_page(0)
                window._update_image_button_visibility()
                self.app.processEvents()
                window.keep_newest_btn.click()
                self.app.processEvents()
                self.assertFalse(window.selection_state[str(newer)])
                self.assertTrue(window.selection_state[str(older)])
                self.assertTrue(window.delete_btn.isEnabled())
                group = next(iter(window._group_widgets.values()))
                self.assertTrue(group.delegate.selection_state[str(older)])
                self.assertFalse(group.delegate.selection_state[str(newer)])
                self.assertEqual(group.model.paths(), [str(older), str(newer)])
                self.assertIn("files marked", window.status_label.text())

                center = window.keep_oldest_btn.mapTo(window, window.keep_oldest_btn.rect().center())
                self.assertEqual(
                    window._native_hit_test(center, window.mapToGlobal(center)),
                    window._win_ht_values["HTCLIENT"],
                )
                edge = QPoint(center.x(), window.height() - 2)
                self.assertEqual(
                    window._native_hit_test(edge, window.mapToGlobal(edge)),
                    window._win_ht_values["HTBOTTOM"],
                )
                window.close()
                self.app.processEvents()
        finally:
            window.close()

    def test_same_date_click_marks_the_copy_and_leaves_both_visible(self):
        window = CloneWiperApp()
        window.resize(1400, 850)
        window.show()
        self.app.processEvents()
        try:
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
                original = Path(folder) / "shot.jpg"
                copy = Path(folder) / "shot (1).jpg"
                Image.new("RGB", (16, 16), "red").save(original)
                Image.new("RGB", (16, 16), "red").save(copy)
                stamp = 1_700_000_000.0
                os.utime(original, (stamp, stamp))
                os.utime(copy, (stamp, stamp))
                for path in (original, copy):
                    window.engine._file_stat_cache[str(path)] = (path.stat().st_size, stamp, stamp)
                window.file_groups = {"g": [str(copy), str(original)]}
                window.file_groups_raw = dict(window.file_groups)
                window._results_summary = "1 group"
                window.footer.setVisible(True)
                window._render_page(0)
                window._update_image_button_visibility()
                self.app.processEvents()
                window.keep_newest_btn.click()
                self.app.processEvents()
                self.assertFalse(window.selection_state[str(original)])
                self.assertTrue(window.selection_state[str(copy)])
                group = next(iter(window._group_widgets.values()))
                self.assertEqual(group.model.paths(), [str(copy), str(original)])
                self.assertTrue(window.delete_btn.isEnabled())
                self.assertIn("files marked", window.status_label.text())
                window.clear_select_btn.click()
                self.app.processEvents()
                self.assertEqual(group.model.rowCount(), 2)
                self.assertFalse(window.delete_btn.isEnabled())
                window.close()
                self.app.processEvents()
        finally:
            window.close()

    def test_large_result_sort_finishes_on_the_ui_thread(self):
        window = CloneWiperApp()
        window.resize(1100, 760)
        window.show()
        self.app.processEvents()
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for index in range(BACKGROUND_FILE_LIMIT + 1):
                path = Path(folder) / f"{index}.bin"
                path.write_bytes(b"x" * (index % 7 + 1))
                paths.append(str(path))
            groups = {"g": paths}
            window._reviewed_groups = set()
            window._display_results(groups)
            deadline = time.time() + 8
            while time.time() < deadline and not window.file_groups:
                self.app.processEvents()
                time.sleep(0.02)
            self.assertIsNotNone(window.file_groups)
            self.assertEqual(len(window.file_groups["g"]), len(paths))
            self.assertIn("group", window.status_label.text())
        window.close()


if __name__ == "__main__":
    unittest.main()

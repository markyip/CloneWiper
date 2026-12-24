"""Cancelled scans must not paint results, and hidden groups can be restored."""
import os
import sys
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6.QtWidgets import QApplication

import tests.isolated_store  # noqa: F401  keeps the real review history untouched
from qt_app import CloneWiperApp


def _app():
    existing = QApplication.instance()
    return existing if existing is not None else QApplication([])


class ScanSessionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = _app()

    def test_stale_results_are_ignored(self):
        window = CloneWiperApp()
        window.show()
        self.app.processEvents()
        window._scan_generation = 2
        window._scan_active = False
        window._on_results_slot(1, {"g1": [r"C:\a.jpg", r"C:\b.jpg"]})
        self.app.processEvents()
        self.assertFalse(window.file_groups)
        window._scan_generation = 3
        window._scan_active = True
        window._on_results_slot(3, {"g1": [r"C:\a.jpg", r"C:\b.jpg"]})
        self.app.processEvents()
        self.assertIn("g1", window.file_groups)
        self.assertFalse(window._scan_active)
        window.close()

    def test_undo_hide_restores_the_group(self):
        window = CloneWiperApp()
        window.show()
        self.app.processEvents()
        window.file_groups = {"g1": [r"C:\a.jpg", r"C:\b.jpg"]}
        window.file_groups_raw = dict(window.file_groups)
        window._render_page(0)
        window._mark_group_not_duplicates("g1")
        self.assertNotIn("g1", window.file_groups or {})
        window._undo_last_hidden_group()
        self.assertIn("g1", window.file_groups)
        window.close()


if __name__ == "__main__":
    unittest.main()

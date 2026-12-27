"""The results footer can change how many duplicate groups sit on one page."""
import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

import tests.isolated_store  # noqa: F401  keeps the real review history untouched
from PySide6.QtCore import QSettings
from qt_app import CloneWiperApp, PAGE_SIZE_OPTIONS


def _files(name):
    return [rf"C:\__cwtest__\{name}_a.jpg", rf"C:\__cwtest__\{name}_b.jpg"]


class PageSizeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        QSettings("CloneWiper", "CloneWiper").remove("groups_per_page")
        self.window = CloneWiperApp()
        self.window.show()
        self.addCleanup(self.window.close)

    def test_default_page_holds_one_hundred_groups(self):
        self.assertEqual(self.window.groups_per_page, 100)
        self.assertEqual(self.window.page_size_combo.currentText(), "100 / page")

    def test_choosing_a_smaller_page_rebuilds_the_results(self):
        groups = {f"g{index}": _files(index) for index in range(60)}
        self.window.file_groups = groups
        self.window.file_groups_raw = dict(groups)
        self.window._render_page(0)
        self.app.processEvents()
        self.assertEqual(len(self.window._page_group_items), 60)

        smaller = PAGE_SIZE_OPTIONS.index(25)
        self.window.page_size_combo.setCurrentIndex(smaller)
        self.app.processEvents()

        self.assertEqual(self.window.groups_per_page, 25)
        self.assertEqual(len(self.window._page_group_items), 25)
        self.assertEqual(self.window._page_count(), 3)
        self.assertEqual(int(self.window.settings.value("groups_per_page")), 25)

        self.window.page_size_combo.setCurrentIndex(PAGE_SIZE_OPTIONS.index(50))
        self.app.processEvents()
        self.assertEqual(self.window.current_page, 0)
        self.assertEqual(len(self.window._page_group_items), 50)


if __name__ == "__main__":
    unittest.main()

"""The window must fit Windows Snap zones and toggle maximize both ways."""
import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

import tests.isolated_store  # noqa: F401  keeps the real review history untouched
from qt_app import CloneWiperApp


class WindowSnapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = CloneWiperApp()
        self.window.show()
        self.addCleanup(self.window.close)

    def test_controls_fit_small_snap_zones(self):
        self.window._set_scan_controls_compact(True)
        for size in ((1536, 408), (768, 408), (640, 400)):
            self.window.resize(*size)
            self.app.processEvents()
            self.assertEqual((self.window.width(), self.window.height()), size)
            button = self.window.scan_btn
            right = button.mapTo(self.window, button.rect().topRight()).x()
            self.assertLess(right, size[0])

    def test_maximize_button_restores_the_window(self):
        toggle = self.window.custom_title_bar._toggle_maximize
        toggle()
        self.app.processEvents()
        self.assertTrue(self.window.isMaximized())
        toggle()
        self.app.processEvents()
        self.assertFalse(self.window.isMaximized())

    def test_add_folder_button_keeps_its_label_whole(self):
        button = self.window.add_btn
        button.setFocus()
        self.app.processEvents()
        needed = button.fontMetrics().horizontalAdvance(button.text()) + 36
        self.assertGreaterEqual(button.width(), needed)
        self.assertGreaterEqual(button.minimumWidth(), needed)


if __name__ == "__main__":
    unittest.main()

"""A result page shows every group, so the comparison gallery can size itself."""
import os
import sys
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6.QtWidgets import QApplication

import tests.isolated_store  # noqa: F401  keeps the real review history untouched
from qt_app import CloneWiperApp, GroupWidget


def _app():
    existing = QApplication.instance()
    return existing if existing is not None else QApplication([])


class GroupVirtualizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = _app()

    def test_every_group_on_the_page_stays_visible(self):
        window = CloneWiperApp()
        window.resize(1100, 760)
        window.show()
        self.app.processEvents()
        window.groups_per_page = 100
        window.file_groups = {
            f"g{index}": [rf"C:\__cwtest__\{index}a.jpg", rf"C:\__cwtest__\{index}b.jpg"]
            for index in range(40)
        }
        window.file_groups_raw = dict(window.file_groups)
        window.selection_state[rf"C:\__cwtest__\35a.jpg"] = True
        window._render_page(0)
        self.app.processEvents()

        self.assertEqual(len(window._page_group_items), 40)
        self.assertEqual(window.groups_layout.count(), 40)
        self.assertEqual(len(window._group_widgets), 40)
        self.assertTrue(all(isinstance(widget, GroupWidget) for widget in window._group_widgets.values()))
        widget = window._group_widgets["g35"]
        self.assertEqual(widget.model.rowCount(), 2)
        self.assertTrue(widget.delegate.selection_state.get(rf"C:\__cwtest__\35a.jpg"))
        self.assertTrue(widget.list_view.isWrapping())
        window.close()


if __name__ == "__main__":
    unittest.main()

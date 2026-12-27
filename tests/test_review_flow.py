"""Skipping groups, undoing it, and coming back to a page keep the user's decisions."""
import os
import time
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

import tests.isolated_store  # noqa: F401  keeps the real review history untouched
from core.reviewed_groups import load_reviewed_groups
from qt_app import CloneWiperApp


def _files(name, count=2):
    return [rf"C:\__cwtest__\{name}_{index}.jpg" for index in range(count)]


class ReviewFlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = CloneWiperApp()
        self.window._reviewed_groups.clear()
        self.window._save_reviewed()
        self.window.show()
        self.window.groups_per_page = 5
        self.addCleanup(self.window.close)

    def show(self, groups):
        self.window._scan_active = True
        self.window._display_results(groups)
        self.spin(0.05)

    def spin(self, seconds):
        end = time.time() + seconds
        while time.time() < end:
            self.app.processEvents()
            time.sleep(0.005)

    def on_page(self):
        return [group_id for group_id, _files_ in self.window._page_group_items]

    def test_hiding_one_group_pulls_the_next_one_up(self):
        self.show({f"g{index}": _files(index) for index in range(8)})
        before = self.on_page()
        kept = self.window._group_widgets[before[1]]
        self.window._mark_group_not_duplicates(before[0])
        self.assertEqual(len(self.on_page()), 5)
        self.assertEqual(self.on_page()[:4], before[1:])
        self.spin(0.4)
        self.assertIs(self.window._group_widgets[before[1]], kept)
        self.assertEqual(self.window.groups_layout.count(), 5)
        self.assertTrue(kept.title_label.text().startswith("Group 1 of 7"))

    def test_hidden_groups_never_come_back(self):
        groups = {f"g{index}": _files(index, 3) for index in range(12)}
        self.show(groups)
        first = self.on_page()
        self.window.selection_state[groups[first[0]][0]] = True
        undecided = [
            group_id for group_id in first
            if not any(self.window.selection_state.get(path) for path in groups[group_id])
        ]
        self.window._hide_groups(undecided)
        self.spin(0.3)
        self.assertEqual(set(self.on_page()) & set(first), {first[0]})
        self.assertEqual(len(load_reviewed_groups()), 4)
        # Next scan: same files under new ids, with one file of each set gone.
        self.show({f"new-{key}": files[:2] for key, files in groups.items()})
        self.assertEqual(len(self.window.file_groups), 8)

    def test_undo_restores_hidden_groups(self):
        self.show({f"g{index}": _files(index) for index in range(12)})
        self.window._hide_groups(self.on_page())
        self.window._undo_last_hidden_group()
        self.spin(0.3)
        self.assertEqual(len(self.window.file_groups), 12)
        self.assertEqual(load_reviewed_groups(), set())
        self.assertEqual(self.window._reviewed_skipped, 0)

    def test_returning_to_a_page_keeps_manual_choices(self):
        groups = {f"g{index}": _files(index) for index in range(10)}
        self.show(groups)
        self.window._quick_select("newest")
        marked = next(path for path, state in self.window.selection_state.items() if state)
        self.window._on_selection_changed(marked, False)
        self.window._next_page()
        self.window._prev_page()
        self.assertFalse(self.window.selection_state[marked])

    def test_late_keep_rule_does_not_mark_hidden_files(self):
        groups = {"a": _files("a"), "b": _files("b")}
        self.show(groups)
        self.window._mark_group_not_duplicates("a")
        late = {path: True for files in groups.values() for path in files[1:]}
        self.window._apply_quick_select_result("newest", late)
        self.assertNotIn(groups["a"][1], self.window.selection_state)
        self.assertTrue(self.window.selection_state[groups["b"][1]])

    def test_toast_stays_above_the_footer_after_resizing(self):
        self.show({f"g{index}": _files(index) for index in range(3)})
        self.window._mark_group_not_duplicates("g0")
        self.window.resize(970, 700)
        self.spin(0.3)
        toast = self.window.toast.geometry()
        self.assertLess(toast.bottom(), self.window.footer.geometry().top())

    def test_new_file_in_a_reviewed_set_is_called_out(self):
        self.show({"g": _files("x")})
        self.window._mark_group_not_duplicates("g")
        self.show({"g": _files("x", 3)})
        self.assertIn("1 new file", self.window._group_widgets["g"].title_label.text())


if __name__ == "__main__":
    unittest.main()

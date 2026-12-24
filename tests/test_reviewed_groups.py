"""Groups marked as not duplicates stay hidden on the next scan."""
import os
import tempfile
import unittest

from core.reviewed_groups import (
    ReviewIndex,
    filter_reviewed_groups,
    forget_group,
    group_key,
    load_reviewed_groups,
    remember_group,
    save_reviewed_groups,
)


class ReviewedGroupTests(unittest.TestCase):
    def test_same_files_match_across_case_and_slashes(self):
        first = group_key([r"C:\Photos\A.jpg", r"C:\Photos\B.jpg"])
        second = group_key(["C:/photos/b.jpg", "C:/photos/a.jpg"])
        self.assertEqual(first, second)

    def test_filter_hides_only_the_reviewed_set(self):
        remembered = set()
        self.assertTrue(remember_group(remembered, [r"C:\Photos\A.jpg", r"C:\Photos\B.jpg"]))
        self.assertFalse(remember_group(remembered, [r"C:/photos/a.jpg", r"C:/photos/b.jpg"]))
        groups = {
            "old": [r"C:\Photos\A.jpg", r"C:\Photos\B.jpg"],
            "grew": [r"C:\Photos\A.jpg", r"C:\Photos\B.jpg", r"C:\Photos\C.jpg"],
            "new": [r"C:\Photos\D.jpg", r"C:\Photos\E.jpg"],
        }
        visible, skipped = filter_reviewed_groups(groups, remembered)
        self.assertEqual(skipped, 1)
        self.assertNotIn("old", visible)
        self.assertEqual(set(visible), {"grew", "new"})

    def test_smaller_version_of_a_reviewed_set_stays_hidden(self):
        """Seven files were reviewed, one was deleted, and the other six came back."""
        files = [rf"C:\Photos\{index}.webp" for index in range(7)]
        remembered = {group_key(files)}
        groups = {"six": files[:6], "pair": files[2:4], "mixed": [files[0], r"C:\Photos\x.webp"]}
        visible, skipped = filter_reviewed_groups(groups, remembered)
        self.assertEqual(set(visible), {"mixed"})
        self.assertEqual(skipped, 2)

    def test_pairs_reviewed_separately_cover_the_whole_group(self):
        a, b, c = (rf"C:\Photos\{name}.jpg" for name in "abc")
        remembered = {group_key([a, b]), group_key([b, c])}
        self.assertFalse(ReviewIndex(remembered).is_reviewed([a, b, c]))
        remembered.add(group_key([a, c]))
        self.assertTrue(ReviewIndex(remembered).is_reviewed([a, b, c]))

    def test_new_file_in_a_reviewed_set_is_named(self):
        a, b, c = (rf"C:\Photos\{name}.jpg" for name in "abc")
        index = ReviewIndex({group_key([a, b])})
        self.assertEqual(index.new_files([a, b, c]), [c])
        self.assertEqual(index.new_files([a, c]), [])

    def test_forget_puts_a_group_back(self):
        remembered = set()
        files = [r"C:\Photos\A.jpg", r"C:\Photos\B.jpg"]
        remember_group(remembered, files)
        self.assertTrue(forget_group(remembered, [r"C:/photos/a.jpg", r"C:/photos/b.jpg"]))
        visible, skipped = filter_reviewed_groups({"old": files}, remembered)
        self.assertEqual(skipped, 0)
        self.assertIn("old", visible)

    def test_round_trip(self):
        remembered = set()
        remember_group(remembered, [r"D:\One\a.jpg", r"D:\One\b.jpg"])
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "reviewed_groups.json")
            save_reviewed_groups(remembered, path)
            loaded = load_reviewed_groups(path)
        self.assertEqual(loaded, remembered)


if __name__ == "__main__":
    unittest.main()

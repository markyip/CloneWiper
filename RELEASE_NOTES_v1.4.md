# CloneWiper v1.4 — Release notes

**Release date:** December 24, 2026

## Highlights

- **Fewer false matches**: similar images are now also compared on colour and layout.
- **Reviewed groups stay hidden**, even when some of their files are gone.
- **A file is never listed as a duplicate of itself.**
- **Windows Snap** works, and the window fits small snap zones.
- **Much faster grouping** on large libraries.

---

## Important fix

In earlier versions, scanning one folder with no subfolders, or folders that overlap, could list a file as a duplicate of itself. Deleting everything in such a group could remove the only copy. If you use an older version, please update.

---

## Duplicate detection

- The recommended mode could silently fall back to a single hash when files were processed in parallel. It now always uses all four, and affected cache entries are recalculated.
- All copies of a photo, exact and resized, now appear in one group instead of several.
- The largest image is each group's reference, so a thumbnail cannot split full-size copies apart.
- **Similar + AI** confirms matches with a copy-detection model, after a one-time 98 MB download.
- Resized and recompressed copies still match. Cropped, black-and-white or heavily edited versions may no longer match.

## Reviewing results

- **Not duplicates** hides a group, and **Skip page** hides every undecided group on the page.
- If a new file joins a hidden set, the set returns with that file labelled **New**.
- Undo from the pop-up message or with Ctrl+Z. Alt+Left and Alt+Right change page.
- Files marked for deletion carry a **Delete** label, and the confirmation warns when every copy in a group is marked.

## Interface

- Snap with Win+Arrow, by dragging to a screen edge, or from the Windows 11 maximize button.
- The restore button returns the window to its earlier size, and the window opens fully on screen.
- Hover, marking, folding, progress and messages are animated. This follows the Windows animation setting.

## Performance

- Grouping 30,000 image fingerprints took 0.25 s in our test, down from 27 s.
- Hiding a group on a full page took about 10 ms, down from about 470 ms.

---

## Upgrade notes

- The first scan after updating may be slower while older fingerprints are recalculated.
- The Windows executable is not code-signed, so SmartScreen may show a warning.

---

Thank you for using CloneWiper. Issues and PRs welcome on [GitHub](https://github.com/markyip/CloneWiper).

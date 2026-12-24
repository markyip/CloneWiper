"""Remember duplicate groups the user has already decided to keep."""
import json
import os
from typing import Dict, FrozenSet, Iterable, List, Set, Tuple


def group_key(files: Iterable[str]) -> FrozenSet[str]:
    """Identity of a group: the same files, ignoring path case and slash style."""
    return frozenset(
        os.path.normcase(os.path.normpath(path))
        for path in files
        if path
    )


def reviewed_store_path() -> str:
    """JSON file beside the other CloneWiper cache data."""
    try:
        if os.name == "nt":
            base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
            if base:
                cache_dir = os.path.join(base, "CloneWiper")
                os.makedirs(cache_dir, exist_ok=True)
                return os.path.join(cache_dir, "reviewed_groups.json")
        home = os.path.expanduser("~")
        cache_dir = os.path.join(home, ".CloneWiper")
        os.makedirs(cache_dir, exist_ok=True)
        return os.path.join(cache_dir, "reviewed_groups.json")
    except OSError:
        return "reviewed_groups.json"


def load_reviewed_groups(path: str = None) -> Set[FrozenSet[str]]:
    """Load remembered groups. A missing or unreadable file means nothing is hidden."""
    store = path or reviewed_store_path()
    try:
        with open(store, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return set()
    groups = payload.get("groups", []) if isinstance(payload, dict) else []
    remembered = set()
    if not isinstance(groups, list):
        return remembered
    for entry in groups:
        if not isinstance(entry, list):
            continue
        key = group_key(entry)
        if len(key) >= 2:
            remembered.add(key)
    return remembered


def save_reviewed_groups(remembered: Iterable[FrozenSet[str]], path: str = None) -> None:
    """Write the remembered groups. The previous file stays if the write fails."""
    store = path or reviewed_store_path()
    payload = {"groups": [sorted(group) for group in remembered]}
    temporary = store + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False)
    os.replace(temporary, store)


def remember_group(remembered: Set[FrozenSet[str]], files: Iterable[str]) -> bool:
    """Record a group. Returns False when it was already recorded or has one file."""
    key = group_key(files)
    if len(key) < 2 or key in remembered:
        return False
    remembered.add(key)
    return True


def forget_group(remembered: Set[FrozenSet[str]], files: Iterable[str]) -> bool:
    """Stop hiding a group. Returns False when it was not recorded."""
    key = group_key(files)
    if key not in remembered:
        return False
    remembered.discard(key)
    return True


class ReviewIndex:
    """Answers "has the user already said these files are different?"

    A decision covers every pair in the group, not only that exact list. A set
    that comes back with a file missing, or split in two, is still reviewed.
    """

    def __init__(self, remembered: Iterable[FrozenSet[str]]):
        self._groups = list(remembered)
        self._by_path: Dict[str, Set[int]] = {}
        for number, group in enumerate(self._groups):
            for path in group:
                self._by_path.setdefault(path, set()).add(number)

    def is_reviewed(self, files: Iterable[str]) -> bool:
        """True when each pair of these files was already marked as different."""
        members = [self._by_path.get(path) for path in group_key(files)]
        if len(members) < 2 or not all(members):
            return False
        if set.intersection(*members):
            return True
        return all(
            first & second
            for index, first in enumerate(members)
            for second in members[index + 1:]
        )

    def new_files(self, files: Iterable[str]) -> List[str]:
        """Files that joined a set reviewed earlier. Empty when nothing was reviewed."""
        files = list(files)
        keys = {path: os.path.normcase(os.path.normpath(path)) for path in files}
        overlap: Dict[int, int] = {}
        for key in set(keys.values()):
            for number in self._by_path.get(key, ()):
                overlap[number] = overlap.get(number, 0) + 1
        best = max(overlap, key=lambda number: overlap[number], default=None)
        if best is None or overlap[best] < 2:
            return []
        return [path for path in files if keys[path] not in self._groups[best]]


def filter_reviewed_groups(
    groups: Dict[str, List[str]],
    remembered: Iterable[FrozenSet[str]],
) -> Tuple[Dict[str, List[str]], int]:
    """Drop groups whose files were all marked as different from each other."""
    index = ReviewIndex(remembered)
    visible = {
        group_id: files for group_id, files in groups.items() if not index.is_reviewed(files)
    }
    return visible, len(groups) - len(visible)

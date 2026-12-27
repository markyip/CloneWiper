"""Point the review history and app settings at temporary files while tests run."""
import atexit
import os
import shutil
import tempfile

import core.reviewed_groups as reviewed
import PySide6.QtCore as qtcore

_folder = tempfile.mkdtemp(prefix="clonewiper-tests-")
atexit.register(shutil.rmtree, _folder, True)
reviewed.reviewed_store_path = lambda: os.path.join(_folder, "reviewed_groups.json")

_NativeSettings = qtcore.QSettings
_settings_path = os.path.join(_folder, "clonewiper.ini")


class _IsolatedSettings(_NativeSettings):
    """Windows QSettings(org, app) always opens the registry, so pin tests to an INI file."""

    def __init__(self, *args, **kwargs):
        super().__init__(_settings_path, _NativeSettings.Format.IniFormat)


qtcore.QSettings = _IsolatedSettings

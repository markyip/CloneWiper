"""Point the review history at a temporary file while tests run."""
import atexit
import os
import shutil
import tempfile

import core.reviewed_groups as reviewed

_folder = tempfile.mkdtemp(prefix="clonewiper-tests-")
atexit.register(shutil.rmtree, _folder, True)
reviewed.reviewed_store_path = lambda: os.path.join(_folder, "reviewed_groups.json")

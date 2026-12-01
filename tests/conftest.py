"""Unit tests run in-process with no services and no network.

The data directory is redirected to a temp folder before any aiplat module is
imported, so tests never touch the ledgers a running stack is using.
"""

import os
import tempfile

os.environ["AIPLAT_DATA_DIR"] = tempfile.mkdtemp(prefix="aiplat-test-")

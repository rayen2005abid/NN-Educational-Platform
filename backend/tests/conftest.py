import os
import tempfile

# Isolate the game progress file BEFORE the app modules are imported.
os.environ["FORGE_PROGRESS_FILE"] = os.path.join(tempfile.mkdtemp(prefix="forge_test_"), "progress.json")

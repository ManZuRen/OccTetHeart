"""Optionally preserve generated smoke-test artifacts outside the repository."""
from contextlib import contextmanager
import os
from pathlib import Path
import tempfile


@contextmanager
def artifact_dir(name):
    root = os.environ.get("OCC_TEST_OUTPUT_DIR")
    if root:
        destination = Path(root).expanduser().resolve()
        destination.mkdir(parents=True, exist_ok=True)
        # Unique subdirectory on every invocation, including repeated tests.
        path = tempfile.mkdtemp(prefix=f"{name}-", dir=destination)
        print(f"[test] preserving artifacts in {path}", flush=True)
        yield path
    else:
        with tempfile.TemporaryDirectory(prefix=f"{name}-") as path:
            yield path

"""Locations of the external SkyReels backend and the bundled runtime."""
import os
import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(os.environ.get(
    "SKYREELS_REPO",
    str(PACKAGE_ROOT / "third_party" / "FlowCache" / "FlowCache4SkyReels-V2"),
)).expanduser().resolve()
if not (REPO_ROOT / "skyreels_v2_infer").is_dir():
    raise RuntimeError("Set SKYREELS_REPO to the FlowCache4SkyReels-V2 backend directory.")
for directory in (REPO_ROOT, Path(__file__).resolve().parent):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

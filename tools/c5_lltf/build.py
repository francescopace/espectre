# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Build a USB-only C5 capture image without replacing Native artifacts."""

import os
from pathlib import Path

from src.python.espectre_cli.idf import resolve_idf_environment, run_in_idf_environment

APP = Path(__file__).resolve().parent / "firmware"
BUILD = APP.parents[2] / ".tmp" / "c5_lltf" / "build"


def main():
    BUILD.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("CCACHE_DIR", str(BUILD.parent / "ccache"))
    os.environ["IDF_COMPONENT_MANAGER"] = "0"
    run_in_idf_environment(
        ["idf.py", "-B", str(BUILD), "-DIDF_TARGET=esp32c5", f"-DSDKCONFIG={BUILD / 'sdkconfig'}", "build"],
        resolve_idf_environment(),
        cwd=APP,
    )


if __name__ == "__main__":
    main()

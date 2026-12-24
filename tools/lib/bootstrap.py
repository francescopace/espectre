# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""
ESPectre - Tools Bootstrap

Runtime bootstrap helpers for tool-side imports.

Author: Francesco Pace <francesco.pace@gmail.com>
"""

from __future__ import annotations

import sys

from .repo_paths import python_root_dir, python_src_dir, repo_root, tools_dir


def setup_paths() -> None:
    """
    Add repository-root-relative source directories to ``sys.path``.

    Safe to call multiple times.
    """
    src_path = str(python_src_dir())
    python_root_path = str(python_root_dir())
    current_tools_path = str(tools_dir())
    root_path = str(repo_root())

    if src_path not in sys.path:
        sys.path.insert(0, src_path)
    if python_root_path not in sys.path:
        sys.path.insert(0, python_root_path)
    if current_tools_path not in sys.path:
        sys.path.insert(0, current_tools_path)
    if root_path not in sys.path:
        sys.path.insert(0, root_path)


def use_report_defaults() -> None:
    """Block both optional device override imports before loading config.py."""
    sys.modules["src.config_local"] = None
    sys.modules["config_local"] = None


setup_paths()

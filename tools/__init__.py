# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""
ESPectre - Analysis Tools

Host-side analysis and tooling package.

Author: Francesco Pace <francesco.pace@gmail.com>
"""

from .lib import bootstrap as _bootstrap  # noqa: F401

__all__ = ['CSICollector', 'get_dataset_stats']


def __getattr__(name):
    """Let report commands select project defaults before importing detectors."""
    if name == "CSICollector":
        from .lib.csi_io import CSICollector

        return CSICollector
    if name == "get_dataset_stats":
        from .lib.dataset_metadata import get_dataset_stats

        return get_dataset_stats
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Causal HT40 amplitude realignment for projected detector replay."""

from collections import deque

import numpy as np

from .csi_io import (
    CSIPacket,
    ht_sig_smoothing,
    ht_smoothing_recommended,
    project_v9_ht40_pairs,
    project_v9_ht40_sums,
)
from .ml_feature_trackers import HT20_CSI_LEN, HT20_LIVE_BINS


_LIVE = np.asarray(HT20_LIVE_BINS)
_HISTORY = 150
_WINDOW = 25
_ANCHOR = 10
_SUM_BOUNDS = (-256, 254)
# L2 distances between unit-amplitude profiles, from the HT40 empty-room control.
_SCALE = 65535
_JUMP_SQ = (_SCALE * 0.1988763481) ** 2
_QUIET_SQ = (_WINDOW * _SCALE * 0.01387043808) ** 2


def _elapsed(now: int, then: int) -> int:
    """Match the receiver's wrapping microsecond clock."""
    return (now - then) & 0xFFFFFFFF


class Ht40Realigner:
    """Keep one instance per HT40 link and reset it on channel or source changes.

    Feed V9 HT40 packets to process_v9_sums in arrival order before temporal
    admission, with receiver timestamps in microseconds. Use process_v9 for
    rounded replay or process for grids with independently verified HT-SIG.
    """

    def __init__(self) -> None:
        self._history: deque[tuple[int, np.ndarray]] = deque(maxlen=_HISTORY)
        self.reset()

    def reset(self) -> None:
        self._history.clear()
        self._start_us = 0
        self._offset: np.ndarray | None = None
        self._dtype: np.dtype | None = None

    def _begin(self, now: int, live: np.ndarray) -> None:
        if (
            len(self._history) < _HISTORY
            or _elapsed(now, self._history[-1][0]) > 50_000
            or _elapsed(now, self._history[1][0]) > 2_000_000
        ):
            return

        # The latest 149 packets supply 100 comparisons of adjacent 25-packet windows.
        grid = np.stack([row for _, row in self._history] + [live])[1:]
        samples = grid.astype(np.float32)
        power = np.square(samples).sum(axis=2)
        magnitude = np.sqrt(power)
        norms = np.sqrt(power.sum(axis=1, keepdims=True))
        # Match the firmware's unsigned 16-bit history, including its rounding.
        unit = np.floor(magnitude * (_SCALE / norms) + 0.5).astype(np.int64)
        if np.square(unit[-1] - unit[-2]).sum() <= _JUMP_SQ:
            return
        sums = np.vstack((np.zeros_like(unit[0]), unit[:-1].cumsum(axis=0)))
        windows = sums[_WINDOW:] - sums[:-_WINDOW]
        if np.square(windows[_WINDOW:] - windows[:-_WINDOW]).sum(axis=1).max() > _QUIET_SQ:
            return
        # Reconstruct the prior amplitude reference from newest to oldest.
        recent = slice(-2, -2 - _ANCHOR, -1)
        previous = unit[recent].astype(np.float32) * (norms[recent] / _SCALE)
        self._start_us = now
        self._offset = previous.cumsum(axis=0)[-1] / _ANCHOR - magnitude[-1]

    def process_v9(self, packet: CSIPacket, timestamp_us: int) -> np.ndarray:
        """Realign the first estimate in rounded V8 units."""
        iq = project_v9_ht40_pairs(packet)
        return self.process_smoothing(iq, timestamp_us, self._smoothing(packet))

    def process_v9_sums(self, packet: CSIPacket, timestamp_us: int) -> np.ndarray:
        """Realign the first estimate in int16 pair-sum units."""
        iq = project_v9_ht40_sums(packet)
        return self.process_smoothing(iq, timestamp_us, self._smoothing(packet))

    @staticmethod
    def _smoothing(packet: CSIPacket) -> bool | None:
        """Accept only verified non-STBC HT40 AP frames after projection."""
        meta = packet.v9
        if (
            meta.source != 1 or meta.estimate_count != 1 or meta.layout == 10
            or meta.stbc != 1 or meta.stbc_raw != 0 or meta.mcs > 7
        ):
            return None
        return ht_smoothing_recommended(packet)

    def process(self, iq: np.ndarray, timestamp_us: int, sig1: int | None) -> np.ndarray:
        """Check the HT-SIG word before using its smoothing recommendation."""
        smoothing = None if sig1 is None or sig1 & (3 << 28) else ht_sig_smoothing(sig1, wide=True)
        return self.process_smoothing(iq, timestamp_us, smoothing)

    def process_smoothing(
        self, iq: np.ndarray, timestamp_us: int, smoothing: bool | None
    ) -> np.ndarray:
        """Preserve the input units and reset on unknown evidence or a change of precision."""
        if iq.dtype not in (np.int8, np.int16) or iq.shape != (HT20_CSI_LEN,):
            raise ValueError("Expected one projected HT40 detector grid")
        exact = iq.dtype == np.int16
        if exact and (iq.min() < _SUM_BOUNDS[0] or iq.max() > _SUM_BOUNDS[1]):
            raise ValueError("HT40 pair sums must be in [-256, 254]")
        now = int(timestamp_us)
        live = iq.reshape(-1, 2)[_LIVE]
        if smoothing is None or not live.any():
            self.reset()
            return iq
        if iq.dtype != self._dtype:
            self.reset()
            self._dtype = iq.dtype
        if smoothing:
            self._offset = None
            self._history.append((now, live))
            return iq

        # Decide once at the falling edge. A rejected or expired burst stays unmodified.
        if self._history:
            self._begin(now, live)
            self._history.clear()
        if self._offset is None or _elapsed(now, self._start_us) >= 1_000_000:
            self._offset = None
            return iq
        samples = live.astype(np.float32)
        magnitude = np.linalg.norm(samples, axis=1)
        target = np.maximum(0, magnitude + self._offset)
        samples[magnitude == 0] = (0, 1)
        samples *= (target / np.maximum(magnitude, 1))[:, None]
        result = iq.copy()
        bounds = _SUM_BOUNDS if exact else (-128, 127)
        result.reshape(-1, 2)[_LIVE] = np.clip(np.rint(samples), *bounds)
        return result

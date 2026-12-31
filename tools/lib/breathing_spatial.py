# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Causal second-rate recovery for the C5 VHT20 breathing display.

The shared tracker retains exclusive ownership of the original pair and the
primary. Recovery uses its current fits and the three Clocked amplitude modes.
A missing current observation always leaves the corresponding estimate blank.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from tools.analyze_breathing_tracks import (
    CONFIRMED_DB,
    HZ,
    MATCH_CPM,
    REACQUIRE_STEPS,
    STEP,
    WINDOW,
    basis,
    detrending,
    separated,
)

# Keep two extra bins on either side for local maxima at the band edges.
_GRID = np.arange(7, 37.01, 0.5)
_BAND = (_GRID >= 8) & (_GRID <= 36)
_WINDOWED = (
    np.exp(-2j * np.pi * _GRID[:, None] * np.arange(WINDOW) / (60 * HZ))
    * np.hanning(WINDOW)
) @ detrending(WINDOW)
_ANCHOR_UPDATES = 120 * HZ // STEP


def _pair(primary, other):
    return min(primary, other), max(primary, other)


def _close(pair, anchor):
    return bool(
        pair
        and anchor
        and max(abs(pair[0] - anchor[0]), abs(pair[1] - anchor[1])) <= MATCH_CPM
    )


def _other(primary, pair):
    if pair:
        first, second = sorted(pair, key=lambda x: abs(x - primary))
        if abs(first - primary) <= MATCH_CPM and separated(*_pair(primary, second)):
            return second
    return None


def _compact_support(views, primary, anchor):
    """Continue near an original pair or seek a repeatable two-view vote."""
    options = []
    for index, (_, fits) in enumerate(views):
        for a, b in fits:
            if a.accepted(True) and b.accepted(True):
                other = _other(primary, (a.rate, b.rate))
                if other:
                    options.append(
                        (
                            index,
                            other,
                            a.accepted(False) and b.accepted(False),
                            min(a.full, b.full),
                        )
                    )
    prior = _other(primary, anchor)
    warm = None
    if prior:
        matches = [option for option in options if abs(option[1] - prior) <= MATCH_CPM]
        if matches:
            rate = (prior + max(matches, key=lambda item: item[3])[1]) / 2
            if separated(*_pair(primary, rate)):
                warm = rate
    votes = []
    for _, rate, strong, _ in options:
        if strong:
            nearby = {k: v for k, v, _, _ in options if abs(v - rate) <= MATCH_CPM}
            if len(nearby) >= 2:
                votes.append(float(np.median(list(nearby.values()))))
    if not votes or max(votes) - min(votes) > MATCH_CPM:
        return warm, None
    return warm, float(np.median(votes))


@dataclass
class _Compact:
    anchor: tuple = ()
    age: int = 0
    previous: float | None = None
    hits: int = 0

    def advance(self, primary, original, views):
        self.age += 1
        if not views or self.age > _ANCHOR_UPDATES:
            self.anchor = ()
        if original and views:
            self.anchor = _pair(primary, original)
            self.age = 0
        if original or not primary or not views:
            self.previous, self.hits = None, 0
            return original
        warm, vote = _compact_support(views, primary, self.anchor)
        if vote and self.previous and abs(vote - self.previous) <= MATCH_CPM:
            self.hits += 1
        else:
            self.hits = int(bool(vote))
        self.previous = vote
        if self.hits >= 3 and separated(*_pair(primary, vote)):
            return warm or vote
        return warm


def _spectrum(samples):
    coefficients = _WINDOWED @ samples
    power = (abs(coefficients) ** 2).sum(axis=1)
    peaks = np.flatnonzero(
        _BAND & (power >= np.roll(power, 1)) & (power > np.roll(power, -1))
    )
    floor = max(np.median(power[_BAND]), 1e-16)
    return (
        coefficients,
        power,
        peaks[np.argsort(-power[peaks])],
        10 * np.log10(np.maximum(1e-12, power / floor)),
    )


@lru_cache(maxsize=256)
def _design(n, i, j):
    """Fit both rates and measure each component orthogonal to its partner."""
    a, b = basis(n, _GRID[i]), basis(n, _GRID[j])
    inverse = np.linalg.pinv(np.column_stack((a, b)))

    def unique(x, y):
        return np.linalg.qr(x - y @ (np.linalg.pinv(y) @ x))[0].T

    return inverse, np.vstack((unique(a, b), unique(b, a)))


def _evidence(samples, i, j):
    fit, unique = _design(len(samples), i, j)
    y = detrending(len(samples)) @ samples
    a = fit @ y
    powers = ((unique @ y) ** 2).reshape(2, -1).sum(axis=1) / max(1e-18, (y * y).sum())
    return a[0] + 1j * a[1], a[2] + 1j * a[3], powers


def _windows(y, i, j):
    return [_evidence(chunk, i, j) for chunk in (y, y[: WINDOW // 2], y[WINDOW // 2 :])]


def _similarity(a, b):
    return min(
        1.0,
        abs(np.vdot(a, b))
        / np.sqrt(max(1e-36, np.vdot(a, a).real * np.vdot(b, b).real)),
    )


@dataclass(frozen=True)
class _Support:
    peak_db: float
    residual_db: float
    full: tuple
    weaker_half: tuple
    similarity: tuple
    independence: float

    def passes(self, threshold):
        return (
            self.peak_db >= threshold.peak_db
            and self.residual_db >= threshold.residual_db
            and self.independence >= threshold.independence
            and all(
                x >= y
                for a, b in (
                    (self.full, threshold.full),
                    (self.weaker_half, threshold.weaker_half),
                    (self.similarity, threshold.similarity),
                )
                for x, y in zip(a, b, strict=True)
            )
        )

    def rank(self):
        return (
            min(self.full[1], self.weaker_half[1])
            * self.similarity[1]
            * self.similarity[2]
        )


# Triples list the primary, secondary, and secondary after spatial removal.
_START = _Support(
    7, 6, (0.10, 0.05, 0.06), (0.06, 0.04, 0.045), (0.75, 0.70, 0.65), 0.25
)
_CONTINUE = _Support(
    5, 4, (0.065, 0.03, 0.035), (0.04, 0.025, 0.025), (0.65, 0.55, 0.45), 0.18
)


def _spatial_candidates(samples, primary):
    coeff, power, peaks, db = _spectrum(samples)
    i = next(
        (k for k in peaks if abs(_GRID[k] - primary) <= MATCH_CPM and db[k] >= 4), None
    )
    if i is None or db[i] < _CONTINUE.peak_db:
        return
    # The dominant real axis of the primary's complex DCT vector is common
    # to the full window and both halves. Test the residual in that same basis.
    axes = np.stack((coeff[i].real, coeff[i].imag))
    direction = np.linalg.eigh(axes @ axes.T)[1][:, -1] @ axes
    direction /= max(np.linalg.norm(direction), 1e-15)
    residual = samples - (samples @ direction)[:, None] * direction
    _, rem, extra, level = _spectrum(residual)
    choices = []
    for indices, levels in ((peaks, db), (extra, level)):
        for j in indices[:5]:
            if (
                levels[j] >= 4
                and separated(*_pair(primary, _GRID[j]))
                and separated(*_pair(_GRID[i], _GRID[j]))
                and all(abs(_GRID[j] - _GRID[k]) >= 0.6 for k in choices)
            ):
                choices.append(j)
    # Bound joint fits after the cheap spectral checks, also on noisy inputs.
    fits = 0
    for j in choices[:8]:
        independence = rem[j] / max(power[j], 1e-18)
        if (
            db[j] < _CONTINUE.peak_db
            or level[j] < _CONTINUE.residual_db
            or independence < _CONTINUE.independence
        ):
            continue

        (_, _, full), (a, b, left), (c, d, right) = _windows(samples, i, j)
        (_, _, rest), (_, e, first), (_, f, last) = _windows(residual, i, j)
        support = _Support(
            min(db[i], db[j]),
            level[j],
            (*full, rest[1]),
            (*np.minimum(left, right), min(first[1], last[1])),
            (_similarity(a, c), _similarity(b, d), _similarity(e, f)),
            independence,
        )
        if support.passes(_CONTINUE):
            yield _GRID[j], support
        fits += 1
        if fits == 2:
            break


@dataclass
class _Spatial:
    anchor: tuple = ()
    age: int = 0
    seed: tuple = ()
    hits: int = 0

    def advance(self, primary, original, modes):
        self.age += 1
        if self.age > REACQUIRE_STEPS:
            self.anchor = ()
        start = None
        current = original
        if not original and primary and np.isfinite(modes).all():
            candidates = _spatial_candidates(modes, primary)
            for rate, support in sorted(
                candidates, key=lambda item: item[1].rank(), reverse=True
            ):
                if _close(_pair(primary, rate), self.anchor):
                    current = rate
                    break
                if start is None and support.passes(_START):
                    start = rate
        if current or not start:
            self.seed, self.hits = (), 0
        else:
            pair = _pair(primary, start)
            self.hits = self.hits + 1 if _close(pair, self.seed) else 1
            self.seed = pair
            if self.hits >= 3:
                current = start
        if current:
            self.anchor = _pair(primary, current)
            self.age = 0
        return current


def _guard(pair, previous, after_original, views):
    if previous and not _close(pair, previous):
        return False
    if after_original:
        # Keep the first gap open when two views could support an octave switch.
        for rate in pair:
            count = sum(
                any(
                    db >= CONFIRMED_DB
                    and min(abs(f - 2 * rate), abs(2 * f - rate)) <= MATCH_CPM
                    for f, db in peaks
                )
                for peaks, _ in views
            )
            if count >= 2:
                return False
    return True


class SecondaryRecovery:
    """One instance per continuous VHT20 link. No recovery updates the primary."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.compact = _Compact()
        self.spatial = _Spatial()
        self.merged = self.last = self.last_compact = ()
        self.after_original = False

    def advance(self, primary, original, views, modes):
        """Return the guarded compact control and the final secondary, in cpm."""
        if modes is None:
            self.reset()
            return original, original
        compact = self.compact.advance(primary, original, views)
        spatial = self.spatial.advance(primary, original, modes)
        merged = compact or spatial
        if compact and spatial and abs(compact - spatial) > MATCH_CPM:
            merged = None
        pair = _pair(primary, merged) if merged else ()
        # A compact-only addition needs a matching raw vote on the previous tick.
        # The continuity check below instead uses the last published estimate.
        confirmed = spatial or (merged if _close(pair, self.merged) else None)
        self.merged = pair
        displayed = _pair(primary, confirmed) if confirmed else ()
        if not original:
            if compact and not _guard(
                _pair(primary, compact), self.last_compact, self.after_original, views
            ):
                compact = None
            if confirmed and not _guard(
                displayed, self.last, self.after_original, views
            ):
                confirmed = None
        self.after_original = bool(original)
        self.last_compact = _pair(primary, compact) if compact else ()
        self.last = displayed if confirmed else ()
        return compact, confirmed

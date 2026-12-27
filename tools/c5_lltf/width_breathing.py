# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Offline comparison of spectral peaks on compact and full-width CSI.

Keep each tone or pool normalized magnitudes and slope-compensated phase
differences into 14 channels each. Solve a regularized generalized eigenproblem per window
to maximize respiratory-band power relative to high-frequency noise.
The zero-phase filters and persistence checks use future samples.
"""

import numpy as np
from scipy import linalg, signal

from tools.c5_lltf import track_breathing as tr

BP = signal.butter(2, [0.075, 0.95], btype="bandpass", fs=1 / tr.BIN_S, output="sos")
NOISE = signal.butter(2, [1.5, 4.5], btype="bandpass", fs=1 / tr.BIN_S, output="sos")
FREQ = tr.FREQ[:230]
IN_BAND = np.flatnonzero(tr.BAND[: len(FREQ)])


def pool(x, n):
    cuts = np.rint(np.linspace(0, x.shape[1], n + 1)).astype(int)
    return np.add.reduceat(x, cuts[:-1], axis=1) / np.diff(cuts)[None, :]


def features(t, iq, tones, duration):
    n = int(np.ceil(duration / tr.BIN_S))
    counts = np.zeros(n)
    left, right = tr._links(tones, 4)
    mag = np.zeros((n, len(tones)))
    phase = np.zeros((n, len(left)), complex)
    for start in range(0, len(t), 2048):
        sl = slice(start, start + 2048)
        slots = np.floor(t[sl] / tr.BIN_S).astype(int)
        z = iq[sl, :, 1] + 1j * iq[sl, :, 0]
        norm = np.linalg.norm(z, axis=1)
        use = (slots >= 0) & (slots < n) & (norm > 0)
        if not use.any():
            continue
        z = z[use] / norm[use, None]
        bins, starts, sizes = np.unique(
            slots[use], return_index=True, return_counts=True
        )
        amp = np.abs(z)
        cross = z[:, right] * z[:, left].conj()
        # At fixed separation, a packet-wide phase slope rotates every pair alike.
        cross *= np.exp(-1j * np.angle(cross.sum(axis=1)))[:, None]
        weight = amp[:, right] ** 2 + amp[:, left] ** 2 + 0.04 / len(tones)
        mag[bins] += np.add.reduceat(amp, starts, axis=0)
        phase[bins] += np.add.reduceat(2 * cross / weight, starts, axis=0)
        counts[bins] += sizes
    valid = counts > 0
    if not valid.any():
        raise ValueError("No nonzero CSI")
    for matrix in (mag, phase):
        matrix /= np.maximum(counts[:, None], 1)
        for col in matrix.T:
            col[~valid] = np.interp(
                np.flatnonzero(~valid), np.flatnonzero(valid), col[valid]
            )
    return mag, phase, valid


def pooled(mag, phase):
    """Match the two successive frequency projections used in the original trial."""
    return pool(pool(mag, 28), 14), pool(pool(phase, 28), 14)


def robust(x):
    norm = np.linalg.norm(x, axis=1)
    return x * np.minimum(1, 3 * np.median(norm) / np.maximum(norm, 1e-12))[:, None]


def power(x):
    tapered = (x - x.mean(0)) * np.hanning(len(x))[:, None]
    spec = np.fft.rfft(tapered, n=tr.NFFT, axis=0)[: len(FREQ)]
    p = np.sum(abs(spec) ** 2, axis=1)
    return p / max(np.median(p[IN_BAND]), 1e-14)


def peak(wave):
    p = power(wave)
    j = IN_BAND[p[IN_BAND].argmax()]
    if j in (IN_BAND[0], IN_BAND[-1]) or p[j] <= max(p[j - 1], p[j + 1]):
        return np.nan
    if p[j] < 10**0.8:
        return np.nan
    if p[abs(FREQ - FREQ[j]) <= 1].sum() < 0.25 * p[FREQ >= 4.5].sum():
        return np.nan
    for half in np.array_split(wave, 2):
        best = IN_BAND[power(half)[IN_BAND].argmax()]
        if abs(FREQ[best] - FREQ[j]) > 2:
            return np.nan
    return FREQ[j]


def persistent(rates):
    series = [[f] if np.isfinite(f) else [] for f in rates]
    return np.where([bool(v and v[0]) for v in tr._persistent(series)], rates, np.nan)


def project(x, windows):
    band = signal.sosfiltfilt(BP, x, axis=0)
    noise = signal.sosfiltfilt(NOISE, x, axis=0)
    choices, evidence = [], []
    for _, sl, _, _, valid in windows:
        if not valid:
            choices.append(np.nan)
            evidence.append(np.zeros(len(FREQ)))
            continue
        y, h = robust(band[sl]), robust(noise[sl])
        b = h.T @ h
        ridge = 0.01 * np.trace(b) / len(b) + 1e-14
        _, v = linalg.eigh(y.T @ y, b + ridge * np.eye(len(b)))
        choices.append(peak(y @ v[:, -1:]))
        evidence.append(10 * np.log10(1e-12 + power(y)))
    return persistent(choices), np.array(evidence)


def estimate(amp, phase, covered, duration):
    windows = list(tr.windows(covered, duration))
    a, sa = project(amp, windows)
    b, sb = project(np.c_[phase.real, phase.imag], windows)
    candidate = np.where(np.isfinite(a), a, b)
    for i, f in enumerate(candidate):
        if not np.isfinite(f):
            continue
        if np.isfinite(a[i]) and np.isfinite(b[i]):
            if abs(a[i] - b[i]) > 1.5:
                candidate[i] = np.nan
        else:
            other = sb if np.isfinite(a[i]) else sa
            if other[i, np.argmin(abs(FREQ - f))] < 3:
                candidate[i] = np.nan
    return persistent(candidate)

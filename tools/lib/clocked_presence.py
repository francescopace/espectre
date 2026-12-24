# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""B/BOTH with Clocked, the ESP32-C5 occupancy detector reference.

Each normalized signal and matched noise vector contains twelve neighborhood
amplitude shares, three cosine projections, and a complex phase closure.
All decisions use only completed bins. No empty-room profile is required.
"""

from functools import cache
from typing import NamedTuple

import numpy as np


def _joint_limit(trials, seconds):
    """Invert the decreasing joint score at table-generation time only."""
    low, high = 0.0, 1.0
    for _ in range(60):
        p = (low + high) / 2
        w = -(seconds - 2) * np.log(p)
        if trials * (1 + w) * np.exp(-w) <= 0.01:
            low = p
        else:
            high = p
    return low


@cache
def _tables():
    """Precompute the float64 reference projections and spectral thresholds."""
    d = {}
    basis = np.zeros((12, 5))
    basis[:4, 0] = basis[8:, 1] = 1
    basis[:, 2:] = (
        np.repeat([[1, 1, 1], [1, -1, -1], [-1, -1, 1], [-1, 1, -1]], 3, 0) * 0.5
    )
    d["basis"] = basis
    for n in (60, 70, 110):
        t = np.arange(n) - (n - 1) / 2
        d[n, "time"] = t
        d[n, "inv_t"] = 1 / (t @ t)
        sec = n // 2
        count = 1 + int(np.ceil(28 * sec * 4 / 60))
        f = np.linspace(8, 36, count)
        angle = f[:, None] * (np.pi / 60) * t
        c, s = np.cos(angle), np.sin(angle)
        d[n, "cos"] = c[:, sec:].copy()
        d[n, "sin"] = s[:, sec:].copy()
        if n == 60:
            # The 15 integer bins (4..18) are every fourth blend frequency.
            d["floor"] = np.sum(n - (s[::4] @ t) ** 2 / (t @ t)) / (n - 2)
            w = np.arange(3, 20)[:, None] * (2 * np.pi / n) * t
            d["hann"] = np.hanning(n)
            d["hc"] = np.cos(w)
            d["hs"] = np.sin(w)
        else:
            d[n, "ic"] = 1 / ((c * c).sum(1) - c.sum(1) ** 2 / n)
            d[n, "is"] = 1 / ((s * s).sum(1) - (s @ t) ** 2 / (t @ t))
            d[n, "f"] = f
            d[n, "a"] = 1 - (0.01 / (3 * count)) ** (1 / (sec - 2))
            d[n, "p"] = 1 - 0.05 ** (1 / (sec - 2))
            d[n, "pair"] = _joint_limit(3 * count**2, sec)
            d[n, "common"] = _joint_limit(3 * count, sec)
    for k, v in d.items():
        if isinstance(v, np.ndarray):
            d[k] = np.ascontiguousarray(v, dtype=np.float64)
            d[k].flags.writeable = False
        else:
            d[k] = np.float64(v)
    return d


def project_shares(shares, out=None):
    """Project amplitude shares or their matched noise onto the five spatial axes."""
    return np.matmul(shares, _tables()["basis"], out=out)


def _tail(ring, pos, out):
    """Gather exactly len(out) completed rows. pos points to the next write."""
    first = (pos - len(out)) % len(ring)
    m = min(len(out), len(ring) - first)
    out[:m] = ring[first : first + m]
    if m < len(out):
        out[m:] = ring[: len(out) - m]


def _qualifies(ratio, band, peak, near):
    return ratio > 2 and band > 2 / 3 and peak >= 0.22 and near >= 0.35


def _separated(lo, hi, resolution):
    return hi - lo > 2 * resolution and all(
        abs(hi - m * lo) > (1 + m) * resolution * 0.5 for m in (2, 3, 4)
    )


class _Memory:
    """Confirm entry, renew the profile, and expire unsupported occupancy."""

    def __init__(self):
        self.mean = np.zeros(12)
        self.reset()

    def reset(self):
        self.on = False
        self.age = 12
        self.n = self.outside = self.small = self.votes = self.support = 0
        self.scatter = 0.0
        self.mean.fill(0)

    def update(self, profile, uncertainty, motion, periodic, weak, small):
        if motion:
            self.n = 0
        dist2 = 0.0
        if self.n:
            delta = profile - self.mean
            dist2 = delta @ delta
        variance = max(self.scatter + uncertainty, 1e-24)
        near = self.n >= 3 and dist2 <= 9 * variance
        far = self.n > 0 and dist2 > 16 * variance
        # Recent weak support can keep occupancy active, but cannot start it.
        self.support = ((self.support << 1) | int(weak or small)) & 7
        self.small = min(3, self.small + 1) if small else 0
        self.votes = min(3, self.votes + 1) if periodic else 0
        anchor = (
            motion or (periodic and (self.on or self.votes >= 3)) or self.small >= 3
        )
        # Two grace ticks after an anchor, then at most nine supported holds.
        self.age = 0 if anchor else min(12, self.age + 1)
        self.on = bool(
            anchor
            or (self.on and self.age < 12 and (self.age < 3 or self.support or near))
        )
        if not self.on:
            self.n = 0
        # Resist replacing an established profile until six consecutive far ticks.
        self.outside = min(6, self.outside + 1) if self.n >= 2 and far else 0
        learn = anchor and not motion and self.outside in (0, 6)
        if learn:
            if not self.n or far:
                self.mean[:] = profile
                self.scatter = uncertainty
                self.n = 1
            else:
                self.n = min(self.n + 1, 12)
                alpha = 1.0 / self.n
                self.mean += alpha * delta
                self.scatter = (1 - alpha) * self.scatter + alpha * max(
                    uncertainty, dist2
                )
        return self.on


class _Detector:
    """Evidence from the last 5, 30, 35, and 55 seconds on one link."""

    def __init__(self, band):
        self.tab = _tables()
        self.memory = _Memory()
        self.aux = np.empty((110, 7))  # 3 signal modes and 2 complex pairs
        self.short = np.empty((60, 13))  # 3 noise modes + paired five-way projections
        self.profile = np.empty(12)
        # Reused work arrays. No copied stream or persistent feature log.
        self.buf = np.empty((110, 8))
        self.tmp = np.empty((110, 5))
        self.bank = np.empty(4 * 57 * 4)
        self.reset(band)

    def reset(self, band):
        if band not in ("2g", "5g"):
            raise ValueError("expected 2g or 5g")
        self.band = band
        self.memory.reset()
        self.aux_pos = self.short_pos = self.used = self.hits = 0
        self._reset_group()

    def _reset_group(self):
        self.profile.fill(0)
        self.m2 = self.noise = 0.0

    def add(self, signal, noise, slot):
        """Add a valid pair, or reject the group on missing or invalid data."""
        if signal is None or noise is None:
            return False
        x, y = np.asarray(signal), np.asarray(noise)
        if x.shape != (17,) or y.shape != (17,):
            raise ValueError("one pair of 17-column profiles required")
        # Invalid shares are missing evidence. Clipping would manufacture a profile.
        if (
            not (x.min() >= -64 and x.max() <= 64 and y.min() >= -64 and y.max() <= 64)
            or x[:12].min() < 0
            or abs(x[:12].sum() - 1) > 2e-5
        ):
            return False
        x, y = x.astype(np.float64, copy=False), y.astype(np.float64, copy=False)
        self.aux[self.aux_pos, :5] = x[12:]
        self.aux[self.aux_pos, 5:] = y[15:]
        self.short[self.short_pos, :3] = y[12:15]
        project_shares(x[:12], out=self.short[self.short_pos, 3:8])
        project_shares(y[:12], out=self.short[self.short_pos, 8:])
        self.aux_pos = (self.aux_pos + 1) % 110
        self.short_pos = (self.short_pos + 1) % 60
        self.used = min(self.used + 1, 110)
        # Welford over the current five-second group.
        delta, work = self.bank[:12], self.bank[12:24]
        np.subtract(x[:12], self.profile, out=delta)
        np.divide(delta, slot, out=work)
        self.profile += work
        np.subtract(x[:12], self.profile, out=work)
        self.m2 += delta @ work
        self.noise += y[:12] @ y[:12]
        return True

    def _squares(self, a):
        # Called on views into buf. tmp is free until the next projection.
        w = self.tmp[: len(a), : a.shape[1]]
        np.multiply(a, a, out=w)
        return w.sum(axis=0)

    def _center(self, a, linear=True):
        # Remove a local offset first to avoid subtracting two large raw moments.
        a -= a[0].copy()
        a -= a.sum(axis=0) / len(a)
        if linear:
            t = self.tab[len(a), "time"]
            slope = (t @ a) * self.tab[len(a), "inv_t"]
            for i in range(0, a.shape[1], 5):
                block = a[:, i : i + 5]
                scratch = self.tmp[: len(a), : block.shape[1]]
                np.multiply(t[:, None], slope[None, i : i + 5], out=scratch)
                block -= scratch

    def _views(self, n):
        """Materialize 4 signal + matched noise views, only phase noise after 30 s."""
        b = self.buf[:n]
        _tail(self.aux, self.aux_pos, b[:, :7])
        h = b[:, 3:5].sum(axis=0) / n
        # Tangents use the same local phasor for signal and noise.
        work = self.tmp[:n, 0]
        np.multiply(b[:, 6], h[0], out=b[:, 7])
        np.multiply(b[:, 5], h[1], out=work)
        b[:, 7] -= work
        np.multiply(b[:, 3], h[1], out=work)
        np.multiply(b[:, 4], h[0], out=b[:, 3])
        b[:, 3] -= work
        if n <= 60:
            _tail(self.short[:, :3], self.short_pos, b[:, 4:7])
            self._center(b[:, :8], linear=n != 10)
            return b[:, :4], b[:, 4:8]
        self._center(b[:, :4])
        self._center(b[:, 7:8])
        return b[:, :4], b[:, 7:8]

    def _small(self):
        """Require both 5 s amplitude and phase energy above their noise floors."""
        a, b = self._views(10)
        num, den = self._squares(a), self._squares(b)
        na, da = num[:3].sum(), den[:3].sum()
        amp = na / da if da > 1e-20 else 0.0
        phase = num[3] / den[3] if den[3] > 1e-20 else 0.0
        return bool(min(amp, phase) > 4)

    def _spatial(self):
        """Primary and Walsh tests on this 30 s window. No spatial residual."""
        # The 60 x 10 and 110 x 8 working sets have disjoint lifetimes.
        a = self.buf.reshape(-1)[:600].reshape(60, 10)
        _tail(self.short[:, 3:], self.short_pos, a)
        self._center(a)
        sig, noise = a[:, 2:5], a[:, 7:10]
        s, n = sig.T @ sig, noise.T @ noise
        trace = n.trace()
        axis = np.zeros(3)
        if trace > 1e-24 and s.trace() > 1e-24:
            # Independent positive scale factors cancel in direction selection.
            n /= trace
            s /= s.trace()
            n.flat[::4] += 0.25
            axis[(s.diagonal() / n.diagonal()).argmax()] = 1
            adj = np.empty_like(n)
            p, q, r = n[0]
            u, v, w = n[1, 1], n[1, 2], n[2, 2]
            adj[0, 0], adj[1, 1], adj[2, 2] = (
                u * w - v * v,
                p * w - r * r,
                p * u - q * q,
            )
            adj[0, 1] = adj[1, 0] = r * v - q * w
            adj[0, 2] = adj[2, 0] = q * v - r * u
            adj[1, 2] = adj[2, 1] = q * r - p * v
            for _ in range(2):
                vec = adj @ (s @ axis)
                top = np.max(np.abs(vec))
                if top > 0:
                    axis[:] = vec / top
        proj = self.tmp[:60, :3]
        proj[:, :2] = a[:, :2]
        v = self.tmp[:60, 3]
        np.matmul(sig, axis, out=proj[:, 2])
        np.matmul(noise, axis, out=v)
        pn = np.einsum("ij,ij->", a[:, 5:7], a[:, 5:7])
        an = v @ v
        pr = np.einsum("ij,ij->", proj[:, :2], proj[:, :2]) / pn if pn > 1e-24 else 0.0
        ar = (proj[:, 2] @ proj[:, 2]) / an if an > 1e-24 else 0.0
        proj *= self.tab["hann"][:, None]
        # Parseval with DC removed and half weight on Nyquist.
        np.square(proj, out=a[:, :3])
        energy = (60 * a[:, :3].sum(axis=0) - proj.sum(axis=0) ** 2) * 0.5
        ps = self.bank[:102].reshape(2, 17, 3)
        np.matmul(self.tab["hc"], proj, out=ps[0])
        np.matmul(self.tab["hs"], proj, out=ps[1])
        np.square(ps, out=ps)
        ps[0] += ps[1]
        h = ps[0]
        pb = h[1:-1, :2].sum() / max(energy[:2].sum(), 1e-24)
        f = max(energy[2], 1e-24)
        ab = h[1:-1, 2].sum() / f
        peak = int(h[1:-1, 2].argmax()) + 1
        ap = h[peak, 2] / f
        near = h[peak - 1 : peak + 2, 2].sum() / f
        adaptive = bool(_qualifies(ar, ab, ap, near))
        # A negative verdict needs measurable noise. Use the same detrended
        # projections and require spectral support for the adaptive fallback.
        defined = (pn > 1e-15 and np.isfinite(pn) and np.isfinite(pr)) or (
            adaptive
            and an > 1e-15
            and np.isfinite(an)
            and np.isfinite(ar)
            and energy[2] > 1e-15
        )
        return bool((pr > 2 and pb > 2 / 3) or adaptive), bool(pr > 8), bool(defined)

    def _line(self, n):
        """Test separated amplitude peaks and joint amplitude/phase fits."""
        a, b = self._views(n)
        half = n // 2
        t = self.tab
        k = len(t[n, "f"])
        real, imag = self.bank[: 8 * k].reshape(2, k, 4)
        work = self.tmp[:half, :4]
        np.add(a[half:], a[half - 1 :: -1], out=work)
        np.matmul(t[n, "cos"], work, out=real)
        np.subtract(a[half:], a[half - 1 :: -1], out=work)
        np.matmul(t[n, "sin"], work, out=imag)
        np.square(real, out=real)
        np.square(imag, out=imag)
        real *= t[n, "ic"][:, None]
        imag *= t[n, "is"][:, None]
        real += imag
        pnoise = b[:, 0] @ b[:, 0]
        snr = real[:, 3] * (n - 2) > 8 * pnoise
        total = self._squares(a)
        real /= np.maximum(total, 1e-25)
        real[:, total < 1e-25] = 0
        np.clip(real, 0, 1, out=real)
        pos = real[:, :3].argmax(axis=0)
        fits = real[pos, (0, 1, 2)]
        best = int(fits.argmax())
        j = pos[best]
        f = t[n, "f"][pos]
        pair = False
        for i, jj in ((0, 1), (0, 2), (1, 2)):
            lo, hi = sorted((f[i], f[jj]))
            if _separated(lo, hi, 60 / half):
                product = (1 - fits[i]) * (1 - fits[jj])
                pair |= bool(product <= t[n, "pair"])
        threshold = t[n, "p"]
        phase = fits[best] >= t[n, "a"] and real[j, 3] > threshold and snr[j]
        amp, product = self.tmp[:k, 0], self.tmp[:k, 1]
        real[:, :3].max(axis=1, out=amp)
        ph = real[:, 3]
        eligible = (amp > threshold) & (ph > threshold) & snr
        np.subtract(1, amp, out=amp)
        np.subtract(1, ph, out=product)
        product *= amp
        common = bool(np.any(eligible & (product <= t[n, "common"])))
        return bool(pair or phase), common

    def _energy(self):
        """Share the two 15 s halves of one 30 s detrend across both tests."""
        a, b = self._views(60)
        floor = np.maximum(self._squares(b) * self.tab["floor"], 1e-24)
        c, s = self.tab[60, "cos"], self.tab[60, "sin"]
        k = len(c)
        lc, ls, rc, rs = self.bank[: 16 * k].reshape(4, k, 4)
        np.matmul(c, a[29::-1], out=lc)
        np.matmul(s, a[29::-1], out=ls)
        np.matmul(c, a[30:], out=rc)
        np.matmul(s, a[30:], out=rs)
        # Left sine has opposite sign on the centered time axis.
        den = self._squares(a)
        common = self.tmp[:k, :4]
        np.multiply(lc, rc, out=common)
        # Input projections have now replaced the 30 s time series.
        np.multiply(ls, rs, out=a[:k])
        common -= a[:k]
        avg = common[:, :3].sum(1) / max(den[:3].sum(), 1e-23)
        avg += common[:, 3] / max(den[3], 1e-23)
        blend = avg.max() * (4 / 60)
        # The integer-frequency grid is every fourth entry of the blend grid.
        rc, rs = rc[::4], rs[::4]
        rc += lc[::4]
        rs -= ls[::4]
        np.square(rc, out=rc)
        np.square(rs, out=rs)
        rc += rs
        e = rc.sum(axis=0)
        amp = e[:3].sum() / floor[:3].sum()
        angle = e[3] / floor[3]
        return bool(max(amp, angle) > 8), bool(blend >= 0.15)

    def tick(self, motion):
        """Combine evidence after a complete group of ten consecutive bins."""
        small = self._small()
        entry = self.band == "2g" and not self.memory.on and not motion
        hit = periodic = temporal = defined = False
        if self.used >= 60:
            ordinary, strong, defined = self._spatial()
            line = common = False
            if self.used >= 70:
                line, common = self._line(110 if self.used == 110 else 70)
            strong_energy, agreement = self._energy()
            temporal = line or agreement
            hit = ordinary or line or common or (strong and strong_energy)
            self.hits = ((self.hits << 1) | int(hit)) & 63
            periodic = hit and (strong_energy or self.hits.bit_count() >= 4)
        # On 2.4 GHz, require a spectral line or coherent halves for both
        # entry paths. Once ON, the usual renewal and expiry rules apply.
        if entry and not temporal:
            periodic = small = False
        # Compare sample variance of the mean to the independent noise estimate.
        uncertainty = max(self.m2 / 90, self.noise / 100)
        on = self.memory.update(self.profile, uncertainty, motion, periodic, hit, small)
        self._reset_group()
        return on if on or defined else None


class Tick(NamedTuple):
    """One 5 s output. An incomplete group without motion has unknown state."""

    on: bool | None
    status: str
    valid_bins: int


class Clocked:
    """B/BOTH occupancy on a fixed 5 s clock, one instance per link.

    Push one signal/noise pair every 500 ms or (None, None) for a gap.
    A gap discards the entire ten-bin group and clears the detector state.
    Motion can still emit ON independently. A negative decision needs 30 s
    of valid bins with defined power. The caller also checks motion readiness.
    """

    def __init__(self, band: str):
        self.core = _Detector(band)
        self._start_group()

    def _start_group(self):
        self.slot = 0
        self.incomplete = self.moving = False

    def reset(self, band: str | None = None) -> None:
        """Clear all history at a link boundary, optionally changing band."""
        self.core.reset(self.core.band if band is None else band)
        self._start_group()

    def push(self, signal, noise, motion=False) -> Tick | None:
        """Return a tick every tenth bin, retaining the group motion flag."""
        if not self.incomplete:
            try:
                self.incomplete = not self.core.add(signal, noise, self.slot + 1)
            except ValueError:
                self.reset()
                raise
            if self.incomplete:
                self.core.reset(self.core.band)
        self.slot += 1
        self.moving |= bool(motion)
        if self.slot < 10:
            return None
        if self.incomplete:
            # No CSI decision. A separate motion flag remains authoritative.
            tick = Tick(
                True if self.moving else None, "motion" if self.moving else "missing", 0
            )
        else:
            result = self.core.tick(self.moving)
            n = self.core.used
            status = (
                "starting"
                if n < 60
                else "short"
                if n < 70
                else "line35"
                if n < 110
                else "line55"
            )
            tick = Tick(result, status, n)
        self._start_group()
        return tick

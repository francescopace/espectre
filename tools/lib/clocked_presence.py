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

    def update(
        self, profile, uncertainty, motion, periodic, weak, small, *, confirmed=True
    ):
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
        anchor = motion or (
            confirmed
            and ((periodic and (self.on or self.votes >= 3)) or self.small >= 3)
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


class _VHT20Entry:
    """C5 startup and quiet-room confirmation on a single five-second grid."""

    def __init__(self):
        self.ticks = self.mask = self.run = self.agreement = 0
        self.quiet = self.gaps = 0
        self.last_strong = self.armed = self.fast = False
        self.cold = True

    def observe(self, agreement):
        # Five consecutive half-second checks span two seconds.
        self.agreement = min(5, self.agreement + 1) if agreement else 0
        self.fast |= self.agreement == 5

    def prepare(self, memory, periodic, small, strong, energy, line):
        """Supply prior votes only when the current tick provides evidence."""
        self.gaps = 0
        self.run = min(self.run + 1, 6) if periodic else 0
        if self.cold and periodic and not small and not energy and self.run < 6:
            # A weak periodic cue may still acquire after one full 30 s run.
            memory.votes = min(memory.votes, 1)
        confirmed = line or self.fast
        if self.ticks < 11:
            self.mask = ((self.mask << 1) | int(small)) & 15
            if not self.armed and not memory.on:
                if small and (
                    self.mask.bit_count() >= 3 or (self.last_strong and strong)
                ):
                    memory.small = max(2, memory.small)
                if periodic and energy and confirmed:
                    memory.votes = max(2, memory.votes)
            self.last_strong = strong
            self.ticks += 1
        self.fast = False
        return not self.armed or memory.on or confirmed

    def finish(self, on, defined, weak, small):
        if on:
            self.cold = self.armed = False
            self.quiet = self.agreement = 0
        elif defined and not (weak or small):
            self.quiet = min(6, self.quiet + 1)
            if self.quiet == 6:
                self.armed = True
        else:
            self.quiet = 0


def _harmonic(a, b):
    lo, hi = sorted((a, b))
    return any(abs(hi - m * lo) <= 2 for m in (2, 3, 4))


def _spatial_rates(power, total):
    """Keep both Hann bins and refine the primary on the amplitude parabola."""
    if not np.isfinite(total) or total <= 1e-15:
        return None, None, None

    def peak(i, secondary=False):
        left, mid, right = power[i - 1 : i + 2]
        return (
            left < mid >= right
            and mid >= (0.14 if secondary else 0.22) * total
            and left + mid + right >= (0.25 if secondary else 0.35) * total
        )

    # The array contains DFT bins 3..19, including two out-of-band neighbors.
    search = range(1, len(power) - 1)
    first = max((i for i in search if peak(i)), key=power.__getitem__, default=None)
    if first is None:
        return None, None, None
    second = None
    for i in search:
        if abs(i - first) < 3 or not peak(i, secondary=True):
            continue
        if _harmonic(2 * (first + 3), 2 * (i + 3)):
            if i < first and peak(i):
                first, second = i, None
                break
        elif second is None or power[i] > power[second]:
            second = i
    left, mid, right = np.sqrt(power[first - 1 : first + 2])
    denominator = 2 * mid - left - right
    offset = (right - left) / denominator if denominator > 0 else 0
    primary = 2 * (first + 3)
    secondary = None if second is None else 2 * (second + 3)
    refined = primary + min(1, max(-1, offset))
    return primary, secondary, float(min(36, max(8, refined)))


class _Breathing:
    """Confirm a current estimate against either of the last two estimates."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.previous = self.older = None
        self.rates = (None, None)

    def _confirm(self, current):
        a, b = self.previous, self.older
        self.previous, self.older = current, a
        if current is None:
            return None
        near_a = a is not None and abs(a - current) <= 2
        near_b = b is not None and abs(b - current) <= 2
        if near_a and near_b:
            return sorted((a, b, current))[1]
        if near_a or near_b:
            return (current + (a if near_a else b)) / 2
        return None

    def update(self, current, secondary, *, spatial=None):
        primary = self._confirm(current)
        if spatial is not None:
            # HT20 keeps the measured pair even when the stronger peak changes.
            # The previous display only ranks current candidates.
            last = self.rates[0]
            if last is not None:
                if secondary is not None and abs(last - secondary) <= 2:
                    spatial, secondary = secondary, spatial
                elif (
                    secondary is None
                    and abs(last - spatial) > 2
                    and primary is not None
                    and abs(last - primary) <= 2
                ):
                    spatial = primary
            self.rates = (spatial, secondary)
            return
        # VHT20 and HT20 without a spatial peak require a confirmed estimate.
        if primary is None:
            self.rates = (None, None)
            return
        if secondary is not None and (
            abs(primary - secondary) < 6 or _harmonic(primary, secondary)
        ):
            secondary = None
        self.rates = (primary, secondary)


class _Detector:
    """Evidence from the last 5, 30, 35, and 55 seconds on one link."""

    def __init__(self, band, *, c5_vht20=False, c5_ht20=False):
        self.tab = _tables()
        self.memory = _Memory()
        self.breathing = _Breathing()
        self.aux = np.empty((110, 7))  # 3 signal modes and 2 complex pairs
        self.short = np.empty((60, 13))  # 3 noise modes + paired five-way projections
        self.profile = np.empty(12)
        # Reused work arrays. No copied stream or persistent feature log.
        self.buf = np.empty((110, 8))
        self.tmp = np.empty((110, 5))
        self.bank = np.empty(4 * 57 * 4)
        self.reset(band, c5_vht20=c5_vht20, c5_ht20=c5_ht20)

    def reset(self, band, *, gap=False, c5_vht20=None, c5_ht20=None):
        if band not in ("2g", "5g"):
            raise ValueError("expected 2g or 5g")
        if c5_vht20 and c5_ht20:
            raise ValueError("a link can have only one C5 capture profile")
        if c5_vht20 is not None or c5_ht20 is not None:
            self.c5_vht20, self.c5_ht20 = bool(c5_vht20), bool(c5_ht20)
        self.band = band
        self.memory.reset()
        self.balance = self.c5_ht20 and band == "2g"
        self.recovery = 0
        self.diffuse = False
        prior = self.entry if gap else None
        self.entry = _VHT20Entry() if self.c5_vht20 and band == "5g" else None
        if (
            prior is not None
            and self.entry is not None
            and prior.armed
            and prior.gaps < 10
        ):
            # A gap may retain the quiet-room guard, never a positive verdict.
            self.entry.gaps = prior.gaps + 1
            self.entry.armed = True
        self.breathing.clear()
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
        if slot < 10 and self._watch_startup():
            self.entry.observe(self._energy()[1])
        return True

    def _watch_startup(self):
        return (
            self.entry is not None
            and self.entry.ticks < 11
            and not self.memory.on
            and self.used >= 60
        )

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
        self.strong_small = min(amp, phase) > 8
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
        primary_valid = pn > 1e-15 and np.isfinite(pn) and np.isfinite(pr)
        adaptive_valid = (
            adaptive
            and an > 1e-15
            and np.isfinite(an)
            and np.isfinite(ar)
            and energy[2] > 1e-15
        )
        defined = primary_valid or adaptive_valid
        if self.entry is not None or self.balance:
            total = energy[:2].sum()
            if primary_valid and pr > 2 and (pr > 8 or (total > 1e-15 and pb > 2 / 3)):
                self.spatial_rates = _spatial_rates(h[:, :2].sum(1), total)
            elif adaptive_valid:
                self.spatial_rates = _spatial_rates(h[:, 2], energy[2])
            else:
                self.spatial_rates = (None, None, None)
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

    def _energy(self, *, spectrum=False, balance=False):
        """Share the two 15 s halves of one 30 s detrend across both tests."""
        a, b = self._views(60)
        noise = self._squares(b)
        floor = np.maximum(noise * self.tab["floor"], 1e-24)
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
        # Both the VHT20 rate and the HT20 entry check can use the fine grid.
        # The occupancy energy still sums every fourth bin.
        strong_phase = balance and den[3] >= 4 * max(noise[3], 1e-16)
        if not (spectrum or strong_phase):
            lc, ls, rc, rs = lc[::4], ls[::4], rc[::4], rs[::4]
        rc += lc
        rs -= ls
        np.square(rc, out=rc)
        np.square(rs, out=rs)
        rc += rs
        self.diffuse = False
        if spectrum or strong_phase:
            power = rc[:, :3].sum(1)
            best = int(power.argmax())
            amplitude = den[:3].sum()
            if strong_phase:
                self.diffuse = power[best] / 30 < 0.25 * max(amplitude, 1e-16)
            if spectrum:
                strength = power[best] / max(amplitude, 1e-23) / 30
            rc = rc[::4]
        e = rc.sum(axis=0)
        amp = e[:3].sum() / floor[:3].sum()
        angle = e[3] / floor[3]
        if spectrum:
            self.spectral_rate = (
                8.0 + best * 0.5 if amp > 8 and strength >= 0.25 else None
            )
        return bool(max(amp, angle) > 8), bool(blend >= 0.15)

    def tick(self, motion):
        """Combine evidence after a complete group of ten consecutive bins."""
        small = self._small()
        entry = self.band == "2g" and not (self.memory.on or motion or self.recovery)
        hit = periodic = temporal = defined = False
        line = strong_energy = False
        if self.used >= 60:
            ordinary, strong, defined = self._spatial()
            common = False
            if self.used >= 70:
                line, common = self._line(110 if self.used == 110 else 70)
            strong_energy, agreement = self._energy(
                spectrum=self.entry is not None or self.balance,
                balance=entry
                and self.balance
                and max(self.memory.votes, self.memory.small) >= 2,
            )
            if self._watch_startup():
                self.entry.observe(agreement)
            temporal = line or agreement
            hit = ordinary or line or common or (strong and strong_energy)
            self.hits = ((self.hits << 1) | int(hit)) & 63
            periodic = hit and (strong_energy or self.hits.bit_count() >= 4)
        # Require a spectral line or coherent halves at cold entry. For C5 HT20
        # a diffuse spectrum with strong phase motion postpones confirmation.
        if entry and not temporal:
            periodic = small = False
        elif (
            entry
            and self.diffuse
            and (
                (periodic and self.memory.votes >= 2)
                or (small and self.memory.small >= 2)
            )
        ):
            self.memory.votes = min(1, self.memory.votes)
            self.memory.small = min(1, self.memory.small)
        # Compare sample variance of the mean to the independent noise estimate.
        uncertainty = max(self.m2 / 90, self.noise / 100)
        confirmed = True
        if self.entry is not None:
            confirmed = self.entry.prepare(
                self.memory, periodic, small, self.strong_small, strong_energy, line
            )
        on = self.memory.update(
            self.profile, uncertainty, motion, periodic, hit, small, confirmed=confirmed
        )
        if self.balance:
            # Only a complete ON group grants a minute of relaxed re-entry.
            self.recovery = 12 if on else max(0, self.recovery - 1)
        if self.entry is not None:
            self.entry.finish(on, defined, hit, small)
        if self.entry is not None or self.balance:
            if on and defined:
                first, second, refined = self.spatial_rates
                self.breathing.update(
                    self.spectral_rate or refined, second, spatial=first if self.balance else None
                )
            else:
                self.breathing.clear()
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
    A gap discards the entire ten-bin group and clears positive evidence.
    Motion can still emit ON independently. A negative decision needs 30 s
    of valid bins with defined power. The caller also checks motion readiness.
    Set c5_ht20 for Balance and hybrid breathing rates on C5 HT20 at 2.4 GHz.
    Set c5_vht20 for C5 VHT20 entry and breathing estimates at 5 GHz.
    Leave both disabled for LLTF and for the historical Clocked reference.
    """

    def __init__(self, band: str, *, c5_vht20: bool = False, c5_ht20: bool = False):
        self.core = _Detector(band, c5_vht20=c5_vht20, c5_ht20=c5_ht20)
        self._start_group()

    @property
    def rates(self) -> tuple[float | None, float | None]:
        """Current primary and optional secondary in cycles per minute."""
        return self.core.breathing.rates

    @property
    def breathing_bpm(self) -> float | None:
        """Primary breathing rate at the last complete tick."""
        return self.rates[0]

    def _start_group(self):
        self.slot = 0
        self.incomplete = self.moving = False

    def reset(
        self,
        band: str | None = None,
        *,
        c5_vht20: bool | None = None,
        c5_ht20: bool | None = None,
    ) -> None:
        """Clear all history at a link boundary, optionally changing band or PHY."""
        self.core.reset(
            self.core.band if band is None else band, c5_vht20=c5_vht20, c5_ht20=c5_ht20
        )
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
                self.core.reset(self.core.band, gap=True)
        self.slot += 1
        self.moving |= bool(motion)
        if self.slot < 10:
            return None
        if self.incomplete:
            # No CSI decision. A separate motion flag remains authoritative.
            if self.moving and self.core.entry is not None:
                self.core.entry.armed = False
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

# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Historical stationary reference for frozen replays. Native uses clocked_presence."""

import math
from collections import deque
from collections.abc import Sequence

import numpy as np

_Direction = tuple[float, float, float]


class PresenceDetector:
    """Compare slow changes in the amplitude profile to interleaved packet noise.

    Feed admitted packets in order using one wrapping microsecond clock.
    Use amplitude_profile() and process_profile() for the adaptive check.
    A verdict requires 30 seconds of usable history and refreshes every five seconds.
    """

    BIN_US = 500_000
    WINDOW_BINS = 60
    STRIDE_BINS = 10
    MIN_PACKETS = 10
    GAP_US = 1_000_000
    THRESHOLD = 2.0
    STRONG_THRESHOLD = 8.0
    _POLARITY_BINS = 10  # Last five seconds of the current window.
    _MASK = (1 << 32) - 1
    _TIME_CENTER = (WINDOW_BINS - 1) / 2
    _TIME_ENERGY = WINDOW_BINS * (WINDOW_BINS**2 - 1) / 12

    def __init__(self) -> None:
        self._bins = deque(maxlen=self.WINDOW_BINS)
        self.reset()

    @staticmethod
    def amplitude_shares(aggregated_amplitudes: Sequence[float]) -> tuple[float, float] | None:
        """Return the low and high thirds' shares of the 12 ordered five-bin amplitudes."""
        profile = PresenceDetector.amplitude_profile(aggregated_amplitudes)
        return profile[:2] if profile is not None else None

    @staticmethod
    def amplitude_profile(aggregated_amplitudes: Sequence[float]) -> tuple[float, ...] | None:
        """Return the outer thirds and three signed contrasts of four amplitude quarters."""
        if len(aggregated_amplitudes) != 12 or any(
            not math.isfinite(v) or v < 0 for v in aggregated_amplitudes
        ):
            return None
        low = sum(aggregated_amplitudes[:4])
        middle = sum(aggregated_amplitudes[4:8])
        high = sum(aggregated_amplitudes[8:])
        total = low + middle + high
        if not math.isfinite(total) or total <= 0:
            return None
        # Compare halves, outer versus inner quarters, and alternating quarters.
        a, b, c, d = (sum(aggregated_amplitudes[i:i + 3]) for i in range(0, 12, 3))
        contrasts = (max(-0.5, min(0.5, 0.5 * (left - right) / total))
                     for left, right in ((a + b, c + d), (a + d, b + c), (a + c, b + d)))
        return low / total, high / total, *contrasts

    def reset(self) -> None:
        """Invalidate the verdict and start a new clock epoch at the next packet."""
        self.sequence = 0
        self._last_us = None
        self._last_packet_us = None
        self._start_us = None
        self._clear_history()
        self._clear_bin()

    @property
    def known(self) -> bool:
        return self.score is not None

    @property
    def warmup_s(self) -> int:
        """Seconds of usable CSI still needed, or zero before input or after a full window."""
        if not self._bins and not self._count:
            return 0
        pending_us = (self.WINDOW_BINS - len(self._bins)) * self.BIN_US
        return (pending_us + 999_999) // 1_000_000

    @property
    def presence(self) -> bool | None:
        """Return the spectrally checked decision, or None without a usable window."""
        return self._present if self.known else None

    def rate(self, index: int) -> float:
        """Return peak 0 or 1 in cycles per minute, or zero when absent."""
        return self._rates[index] if index in (0, 1) else 0.0

    def _clear_history(self) -> None:
        self._bins.clear()
        self._remaining = self.WINDOW_BINS
        self._profile_bins = 0
        self._clear_verdict()

    def _clear_verdict(self) -> None:
        self.score = None
        self._present = False
        self._axis: _Direction | None = None
        self.wave_valid = False
        self._wave_source: int | _Direction = 0
        self._wave_inverted = False
        self.wave = 0.0
        self.wave_filtered = 0.0
        self._rates = (0.0, 0.0)

    def _clear_bin(self) -> None:
        self._count = 0
        self._complete_profile = True
        self._sums = [[0.0] * 5 for _ in range(2)]

    def process(self, timestamp_us: int, low_share: float, high_share: float) -> None:
        """Supply the two shares alone. This skips the adaptive check for affected windows."""
        self._process(timestamp_us, (low_share, high_share), False)

    def process_profile(self, timestamp_us: int, profile: Sequence[float]) -> None:
        """Add one full packet profile from amplitude_profile() to the current half-open bin."""
        self._process(timestamp_us, profile, True)

    def _process(self, timestamp_us: int, profile: Sequence[float], full: bool) -> None:
        now = int(timestamp_us) & self._MASK
        if now == self._last_packet_us or not self._advance(now):
            return
        if (len(profile) != (5 if full else 2) or not all(map(math.isfinite, profile))
                or profile[0] < 0 or profile[1] < 0 or any(abs(v) > 0.5 for v in profile[2:])):
            self.reset()
            return
        if self._start_us is None:
            self._start_us = now
        self._last_packet_us = now
        group = self._sums[self._count & 1]
        for i, value in enumerate(profile):
            group[i] += value
        self._complete_profile &= full
        self._count += 1

    def advance(self, timestamp_us: int) -> None:
        """Close elapsed bins and expire stale results during a packet outage."""
        self._advance(int(timestamp_us) & self._MASK)

    def _advance(self, now: int) -> bool:
        if self._last_us is not None and ((now - self._last_us) & self._MASK) >= (1 << 31):
            return False
        if (self._last_packet_us is not None
                and ((now - self._last_packet_us) & self._MASK) >= self.GAP_US):
            self.reset()
        self._last_us = now
        if self._start_us is not None:
            while ((now - self._start_us) & self._MASK) >= self.BIN_US:
                self._close_bin()
                self._start_us = (self._start_us + self.BIN_US) & self._MASK
        return True

    def _close_bin(self) -> None:
        n = self._count
        if n < self.MIN_PACKETS:
            self._clear_history()
        else:
            a, b = (n + 1) // 2, n // 2
            # The scaled difference and the full mean have equal variance for
            # independent noise, including bins with an odd number of packets.
            scale = math.sqrt(a * b) / n
            mean = tuple((x + y) / n for x, y in zip(*self._sums, strict=True))
            noise = tuple((x / a - y / b) * scale for x, y in zip(*self._sums, strict=True))
            self._bins.append((mean, noise))
            if self._complete_profile:
                self._profile_bins = min(self._profile_bins + 1, self.WINDOW_BINS)
            else:
                self._profile_bins = 0
                if self._axis is not None:
                    self._clear_verdict()
            self.sequence = (self.sequence + 1) & self._MASK
            self._remaining -= 1
            if self._remaining == 0 or self._present:
                self._update(self._remaining == 0)
            if self._remaining == 0:
                self._remaining = self.STRIDE_BINS
        self._clear_bin()

    def _detrend(self, values: tuple[float, ...]) -> list[float]:
        """Remove the mean and linear trend within the completed window."""
        mean = sum(values) / self.WINDOW_BINS
        center = self._TIME_CENTER
        slope = sum((i - center) * value for i, value in enumerate(values)) / self._TIME_ENERGY
        return [value - mean - (i - center) * slope for i, value in enumerate(values)]

    @staticmethod
    def _energy(values: list[float]) -> float:
        return sum(value * value for value in values)

    @staticmethod
    def _bandpass(trace: list[float]) -> float:
        """Last causal sample of two Butterworth sections at 2 Hz, before scaling."""
        # scipy.signal.butter(2, [8/60, 36/60], btype="bandpass", fs=2, output="sos")
        # Start each complete window from zero, so a change of profile cannot mix the two.
        a = b = c = d = y = 0.0
        for value in trace:
            x = 0.262874029586 * value
            u = x + a
            a, b = 2 * x - 0.264813817360 * u + b, x - 0.291667102623 * u
            y = u + c
            c, d = -2 * u + 1.426628594749 * y + d, u - 0.597384284307 * y
        return y

    @staticmethod
    def _ratio(signal: float, noise: float) -> float | None:
        if not math.isfinite(noise) or noise <= 1e-15:
            return None
        ratio = signal / noise
        return ratio if math.isfinite(ratio) else None

    def _try_adaptive(self, signal: np.ndarray, noise: np.ndarray) -> None:
        """Fit and test the three-contrast direction on the same completed window."""
        cov = signal @ signal.T
        reg = noise @ noise.T
        trace = reg.trace()
        if not math.isfinite(trace) or trace <= 1e-15:
            return
        reg += np.eye(3) * (trace / 4)
        axis = np.eye(3)[np.argmax(cov.diagonal() / reg.diagonal())]
        for _ in range(2):
            step = np.linalg.solve(reg, cov @ axis)
            norm = np.max(np.abs(step))
            if norm == 0:
                return
            axis = step / norm

        # The ridge stabilizes the fit only. Test the actual projected noise.
        projected = (axis @ signal).tolist()
        score = self._ratio(self._energy(projected), self._energy((axis @ noise).tolist()))
        if score is None or score <= self.THRESHOLD:
            return
        power, total = self._spectrum(projected)
        peak = max(range(4, 19), key=power.__getitem__)
        if self._in_band(power, total) and self._concentrated(power, peak, total):
            self._axis = tuple(axis.tolist())
            self.score = score
            self._present = True
            self._rates = self._select_peaks(power, total)

    @staticmethod
    def _trace(signal: list[list[float]], source: int | _Direction) -> list[float]:
        if isinstance(source, int):
            return signal[source]
        return (np.asarray(source) @ signal[2:]).tolist()

    def _update(self, evaluate: bool) -> None:
        means, differences = zip(*self._bins, strict=True)
        signal = [self._detrend(row) for row in zip(*means, strict=True)]
        a, b = signal[:2]
        energy_a, energy_b = self._energy(a), self._energy(b)
        if evaluate:
            noise = [self._detrend(row) for row in zip(*differences, strict=True)]
            self.score = self._ratio(energy_a + energy_b, self._energy(noise[0]) + self._energy(noise[1]))
            self._axis = None
            self._present = False
            self._rates = (0.0, 0.0)
            if self.known and self.score > self.THRESHOLD:
                power, total = self._spectrum(a, b)
                self._present = self.score > self.STRONG_THRESHOLD or self._in_band(power, total)
                if self._present:
                    self._rates = self._select_peaks(power, total)
            if not self._present and self._profile_bins == self.WINDOW_BINS:
                self._try_adaptive(np.asarray(signal[2:]), np.asarray(noise[2:]))

        # Hold the adaptive axis between verdicts, while the primary shares
        # can switch every bin as their relative energy changes.
        source = self._axis if self._axis is not None else int(energy_b > energy_a)
        trace = self._trace(signal, source)
        energy = self._energy(trace)
        continuing = self.wave_valid
        self.wave_valid = bool(self.presence) and math.isfinite(energy) and energy > 1e-15
        self.wave = 0.0
        self.wave_filtered = 0.0
        if self.wave_valid:
            # Compare both sources on the same trailing window after a switch.
            if not continuing:
                self._wave_inverted = False
            elif source != self._wave_source:
                old = self._trace(signal, self._wave_source)
                dot = sum(old[i] * trace[i] for i in range(-self._POLARITY_BINS, 0))
                if dot < 0:
                    self._wave_inverted = not self._wave_inverted
            self._wave_source = source
            filtered = self._bandpass(trace)
            scale = 3.0 * math.sqrt(energy / self.WINDOW_BINS)
            if self._wave_inverted:
                scale = -scale
            self.wave = max(-1.0, min(1.0, trace[-1] / scale))
            self.wave_filtered = max(-1.0, min(1.0, filtered / scale))

    def _spectrum(self, *traces: list[float]) -> tuple[list[float], float]:
        """Combine Hann power on a 2 cycles/minute grid."""
        n = self.WINDOW_BINS
        power = [0.0] * 20
        total = 0.0
        for trace in traces:
            x = [v * (0.5 - 0.5 * math.cos(math.tau * i / (n - 1))) for i, v in enumerate(trace)]
            # Positive-frequency power by Parseval, excluding DC and halving Nyquist.
            total += 0.5 * (n * self._energy(x) - sum(x) ** 2)
            for k in range(3, 20):
                coeff = 2.0 * math.cos(math.tau * k / n)
                prev = older = 0.0
                for sample in x:
                    prev, older = sample + coeff * prev - older, prev
                power[k] += prev * prev + older * older - coeff * prev * older
        return power, total

    @staticmethod
    def _in_band(power: list[float], total: float) -> bool:
        """Require over two thirds of the combined power in 8–36 cycles/minute."""
        return math.isfinite(total) and total > 1e-15 and 3.0 * sum(power[4:19]) > 2.0 * total

    @staticmethod
    def _concentrated(power: list[float], k: int, total: float) -> bool:
        return power[k] >= 0.22 * total and sum(power[k - 1:k + 2]) >= 0.35 * total

    @classmethod
    def _select_peaks(cls, power: list[float], total: float) -> tuple[float, float]:
        """Select up to two independent peaks from the combined spectrum."""
        if not math.isfinite(total) or total <= 1e-15:
            return 0.0, 0.0
        peaks = [k for k in range(4, 19) if power[k - 1] < power[k] >= power[k + 1]]
        primary = [k for k in peaks if cls._concentrated(power, k, total)]
        if not primary:
            return 0.0, 0.0
        first = max(primary, key=power.__getitem__)
        second = 0
        for k in peaks:
            if abs(k - first) < 3 or power[k] < 0.14 * total or sum(power[k - 1:k + 2]) < 0.25 * total:
                continue
            low, high = sorted((k, first))
            if any(abs(high - harmonic * low) <= 1 for harmonic in (2, 3, 4)):
                if k < first and k in primary:
                    return 2.0 * k, 0.0
                continue
            if power[k] > power[second]:
                second = k
        return 2.0 * first, 2.0 * second

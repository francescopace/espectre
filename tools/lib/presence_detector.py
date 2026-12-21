# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Host reference for the experimental two-stream stationary presence detector."""

import math
from collections import deque
from collections.abc import Sequence


class PresenceDetector:
    """Compare slow changes in two amplitude shares to interleaved packet noise.

    Feed admitted packets in order using one wrapping microsecond clock and
    the shares from amplitude_shares(). A verdict requires 30 seconds of
    usable history and refreshes every five seconds.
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
        return low / total, high / total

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
        self.score = None
        self._present = False
        self.wave_valid = False
        self._wave_low = False
        self._wave_inverted = False
        self.wave = 0.0
        self.wave_filtered = 0.0
        self._rates = (0.0, 0.0)

    def _clear_bin(self) -> None:
        self._count = 0
        self._low = [0.0, 0.0]
        self._high = [0.0, 0.0]

    def process(self, timestamp_us: int, low_share: float, high_share: float) -> None:
        """Advance the clock, then include this packet in the current half-open bin."""
        now = int(timestamp_us) & self._MASK
        if now == self._last_packet_us or not self._advance(now):
            return
        if not (math.isfinite(low_share) and math.isfinite(high_share)
                and low_share >= 0 and high_share >= 0):
            self.reset()
            return
        if self._start_us is None:
            self._start_us = now
        self._last_packet_us = now
        group = self._count & 1
        self._low[group] += low_share
        self._high[group] += high_share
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
            low, high = self._low, self._high
            self._bins.append((
                (low[0] + low[1]) / n,
                (high[0] + high[1]) / n,
                (low[0] / a - low[1] / b) * scale,
                (high[0] / a - high[1] / b) * scale,
            ))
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

    def _update(self, evaluate: bool) -> None:
        low, high, noise_low, noise_high = zip(*self._bins, strict=True)
        a, b = self._detrend(low), self._detrend(high)
        energy_a, energy_b = self._energy(a), self._energy(b)
        if evaluate:
            noise = self._energy(self._detrend(noise_low)) + self._energy(self._detrend(noise_high))
            self.score = None
            if math.isfinite(noise) and noise > 1e-15:
                ratio = (energy_a + energy_b) / noise
                if math.isfinite(ratio):
                    self.score = ratio
            self._present = False
            self._rates = (0.0, 0.0)
            if self.known and self.score > self.THRESHOLD:
                power, total = self._spectrum(a, b)
                self._present = self.score > self.STRONG_THRESHOLD or self._in_band(power, total)
                if self._present:
                    self._rates = self._select_peaks(power, total)

        # A signed sample of the more energetic profile, scaled by three RMS.
        # The waveform is independent of whether the spectrum has a peak.
        use_low = energy_a >= energy_b
        trace, energy = (a, energy_a) if use_low else (b, energy_b)
        continuing = self.wave_valid
        self.wave_valid = bool(self.presence) and math.isfinite(energy) and energy > 1e-15
        self.wave = 0.0
        self.wave_filtered = 0.0
        if self.wave_valid:
            # Align the incoming share to the previous one, keeping that orientation
            # until the next switch. A gap starts a new trace in its natural sign.
            if not continuing:
                self._wave_inverted = False
            elif use_low != self._wave_low:
                dot = sum(a[i] * b[i] for i in range(-self._POLARITY_BINS, 0))
                if dot < 0:
                    self._wave_inverted = not self._wave_inverted
            self._wave_low = use_low
            filtered = self._bandpass(trace)
            scale = 3.0 * math.sqrt(energy / self.WINDOW_BINS)
            if self._wave_inverted:
                scale = -scale
            self.wave = max(-1.0, min(1.0, trace[-1] / scale))
            self.wave_filtered = max(-1.0, min(1.0, filtered / scale))

    def _spectrum(self, a: list[float], b: list[float]) -> tuple[list[float], float]:
        """Combine Hann power from both profiles on a 2 cycles/minute grid."""
        n = self.WINDOW_BINS
        power = [0.0] * 20
        total = 0.0
        for trace in (a, b):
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
    def _select_peaks(power: list[float], total: float) -> tuple[float, float]:
        """Select up to two independent peaks from the combined spectrum."""
        if not math.isfinite(total) or total <= 1e-15:
            return 0.0, 0.0
        peaks = [k for k in range(4, 19) if power[k - 1] < power[k] >= power[k + 1]]
        primary = [k for k in peaks if power[k] >= 0.22 * total
                   and sum(power[k - 1:k + 2]) >= 0.35 * total]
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

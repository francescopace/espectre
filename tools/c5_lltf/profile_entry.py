# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Single-link 5 GHz entry experiment for the ESPectre Clocked reference.

Feed consecutive paired feature vectors at 500 ms intervals using EarlyClock.push.
Represent missing bins with (None, None). Reset between independent captures.
The optional motion input remains visible independently of presence. This script
does not estimate physical crossing times and does not use recording labels.
"""

from collections import deque
from typing import NamedTuple

import numpy as np

from tools.lib.clocked_presence import _Detector


class ProfileStep:
    """Compare two candidate profiles with six quiet observations."""

    def __init__(self):
        self.items = deque(maxlen=10)

    def reset(self):
        self.items.clear()

    def update(self, profile, uncertainty, defined, weak, small):
        # Caller clears state on each reset or missing observation.
        self.items.append(
            (profile.copy(), uncertainty, bool(defined), bool(weak or small))
        )
        if len(self.items) < 10:
            return False
        items = list(self.items)
        quiet = items[:6]
        if not all(defined and not cue for _, _, defined, cue in quiet):
            return False
        if sum(cue for _, _, _, cue in items[6:]) < 2:
            return False
        mu = np.mean([p for p, *_ in quiet], axis=0)
        scatter = sum((p - mu) @ (p - mu) + u for p, u, *_ in quiet) / 6
        a, b = [(p - mu) / np.sqrt(max(scatter + u, 1e-24)) for p, u, *_ in items[-2:]]
        return min(a @ a, a @ b, b @ b) > 25.0


class EntryMemory:
    """Confirm entry, renew the profile, and expire unsupported occupancy."""

    def __init__(self):
        self.mean = np.zeros(12)
        self.reset()

    def reset(self):
        self.quiet = self.gaps = 0
        self.armed = False
        self.on = False
        self.age = 12
        self.n = self.outside = self.small = self.votes = self.support = 0
        self.scatter = 0.0
        self.mean.fill(0)

    def gap(self, motion=False):
        # A hole always clears occupancy, votes, features, and the profile.
        # Keep only the requirement for stronger confirmation over short holes.
        armed, gaps = self.armed, self.gaps + 1
        self.reset()
        self.gaps = gaps
        self.armed = armed and not motion and gaps < 11

    def update(
        self,
        profile,
        uncertainty,
        motion,
        periodic,
        weak,
        small,
        confirmed,
        defined,
        step,
    ):
        self.gaps = 0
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
        if self.armed and not self.on:
            # The step is an independent entry anchor, never synthetic motion.
            anchor = (anchor and confirmed) or step
        # Two grace ticks after an anchor, then at most nine supported holds.
        self.age = 0 if anchor else min(12, self.age + 1)
        self.on = bool(
            anchor
            or (self.on and self.age < 12 and (self.age < 3 or self.support or near))
        )
        if self.on:
            self.quiet = 0
            self.armed = False
        elif defined and not (weak or small):
            self.quiet = min(6, self.quiet + 1)
            if self.quiet >= 6:
                self.armed = True
        else:
            self.quiet = 0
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


class Decision(NamedTuple):
    occupied: bool | None
    motion: bool
    valid_bins: int


def evidence(core):
    """Compute entry cues from completed bins, without advancing occupancy memory."""
    small = core._small()
    hit = line = defined = energy = False
    if core.used >= 60:
        ordinary, strong, defined = core._spatial()
        common = False
        if core.used >= 70:
            line, common = core._line(110 if core.used == 110 else 70)
        energy, _ = core._energy()
        hit = ordinary or line or common or (strong and energy)
    uncertainty = max(core.m2 / 90, core.noise / 100)
    return small, hit, defined, line, energy, uncertainty


class Midpoint:
    """An independent 5 s profile grid offset by 2.5 s, with no occupancy state."""

    def __init__(self):
        self.features = _Detector("5g")
        self.step = ProfileStep()
        self.reset()

    def reset(self):
        self.slot = -5
        self.invalid = False
        self.features.reset("5g")
        self.step.reset()

    def push(self, signal, noise):
        self.slot += 1
        if self.slot <= 0:
            return False
        core = self.features
        if not self.invalid:
            self.invalid = not core.add(signal, noise, self.slot)
        if self.slot < 10:
            return False
        self.slot = 0
        if self.invalid:
            core.reset("5g")
            self.step.reset()
            self.invalid = False
            return False
        small, hit, defined, _, _, uncertainty = evidence(core)
        step = self.step.update(core.profile, uncertainty, defined, hit, small)
        core._reset_group()
        return step


class EarlyClock:
    """Keep the original motion output. Apply the gate only to new occupancy."""

    def __init__(self):
        self.features = _Detector("5g")
        self.memory = EntryMemory()
        self.step = ProfileStep()
        self.features.memory = self.memory
        self.midpoint = Midpoint()
        self.reset()

    def reset(self):
        self.features.reset("5g")
        self.agreement_run = 0
        self.midpoint.reset()
        self.step.reset()
        self._start()

    def _start(self):
        self.slot = 0
        self.midpoint_step = False
        self.fast = self.invalid = self.motion = self.ready = False

    def push(self, signal, noise, motion=False, ready=True):
        self.midpoint_step |= self.midpoint.push(signal, noise)
        self.motion |= bool(motion)
        self.ready |= bool(ready)
        core = self.features
        mem = self.memory
        self.slot += 1
        if not self.invalid:
            self.invalid = not core.add(signal, noise, self.slot)
            if not self.invalid:
                agreement = core.used >= 60 and core._energy()[1]
                self.agreement_run = min(5, self.agreement_run + 1) if agreement else 0
                # Five consecutive half-second checks span two seconds.
                self.fast |= self.agreement_run == 5
        if self.slot < 10:
            return None
        if self.invalid:
            prior_gate, count = mem.armed, mem.gaps
            core.reset("5g")
            mem.armed, mem.gaps = prior_gate, count
            self.agreement_run = 0
            self.step.reset()
            move = self.motion and not prior_gate
            mem.gap(move)
            state = True if move else None
        else:
            small, hit, defined, line, energy, uncertainty = evidence(core)
            periodic = False
            if core.used >= 60:
                core.hits = ((core.hits << 1) | int(hit)) & 63
                periodic = hit and (energy or core.hits.bit_count() >= 4)
            move = self.motion and (not mem.armed or line or self.fast)
            step = self.step.update(core.profile, uncertainty, defined, hit, small)
            # Ignore a shifted cue across a main-grid gap. Both grids only
            # contribute at the normal five-second decision boundary.
            step |= self.midpoint_step and core.used >= 110
            on = mem.update(
                core.profile,
                uncertainty,
                move,
                periodic,
                hit,
                small,
                line or self.fast,
                defined,
                step,
            )
            core._reset_group()
            state = True if on else False if defined and self.ready else None
        output = Decision(state, self.motion, core.used)
        self._start()
        return output


class _Startup(EntryMemory):
    def __init__(self, core):
        self.core = core
        super().__init__()

    def reset(self):
        super().reset()
        self.ticks = self.mask = 0
        self.last_strong = False
        self.run = 0
        self.cold = True

    def update(
        self,
        profile,
        uncertainty,
        motion,
        periodic,
        weak,
        small,
        confirmed,
        defined,
        step,
    ):
        self.run = min(self.run + 1, 6) if periodic else 0
        # A weak periodic cue may still acquire after one full 30 s run.
        if (
            self.cold
            and periodic
            and not small
            and not self.core._energy()[0]
            and self.run < 6
        ):
            self.votes = min(1, self.votes)
        self.ticks += 1
        self.mask = ((self.mask << 1) | int(small)) & 15
        strong = False
        if self.ticks <= 11:
            if small:
                sig, err = self.core._views(10)
                a, b = self.core._squares(sig), self.core._squares(err)
                strong = (a[:3].sum() > 8 * b[:3].sum()) and (a[3] > 8 * b[3])
            if not self.armed and not self.on:
                # Supply the prior votes only when a current qualifying cue exists.
                if small and (
                    self.mask.bit_count() >= 3 or (self.last_strong and strong)
                ):
                    self.small = max(2, self.small)
                if periodic and confirmed and self.core._energy()[0]:
                    self.votes = max(2, self.votes)
            self.last_strong = strong
        on = super().update(
            profile,
            uncertainty,
            motion,
            periodic,
            weak,
            small,
            confirmed,
            defined,
            step,
        )
        if on:
            self.cold = False
        return on


class WidthClock(EarlyClock):
    def __init__(self):
        super().__init__()
        self.memory = self.features.memory = _Startup(self.features)
        self.reset()

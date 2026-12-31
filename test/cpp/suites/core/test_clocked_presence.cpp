/*
 * ESPectre - B/BOTH with Clocked streaming contracts
 *
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#include "test_harness.h"
#include "espectre_core_sdk.h"

#include <algorithm>
#include <array>
#include <cmath>

using namespace espectre;

void setUp() {}
void tearDown() {}

namespace {
using Packet = std::array<int8_t, HT20_CSI_LEN>;
constexpr uint64_t ORIGIN = 0xFFFF1234ULL;  // Cross the low-word wrap in the first bin.
constexpr uint32_t PER_BIN = PresenceDetector::MIN_PACKETS;
constexpr uint64_t STEP = PresenceDetector::BIN_US / PER_BIN;
constexpr uint32_t TICK = PresenceDetector::STRIDE_BINS * PER_BIN;
constexpr uint32_t WINDOW = PresenceDetector::WINDOW_BINS;
constexpr double PHASE = 6.283185307179586 / 120;  // 2 Hz sample clock, cycles per minute.

// Drive the same shared-amplitude handoff as Native. Motion votes are
// explicit so the tests can separate CSI evidence from the release clock.
struct Stream {
  LightweightDetector motion;
  PresenceDetector d{};

  void packet(uint64_t t, const Packet &iq, uint8_t channel = 48, size_t length = HT20_CSI_LEN) {
    PacketAmplitudes frame{};
    motion.set_packet_timestamp_us(t);
    motion.request_packet_amplitudes(frame);
    motion.process_packet(iq.data(), length);
    d.process_packet(t, iq.data(), length, channel, frame);
  }

  // Move amplitude between two neighborhoods within one quarter
  // (primary) or within one third (adaptive). Each transfer preserves gain
  // and leaves the other projection unchanged. The first packet closes i-1.
  void bin(unsigned i, int low, int high, int contrast = 0, uint8_t channel = 48, bool moving = true) {
    for (unsigned j = 0; j < PER_BIN; ++j) {
      Packet iq{};
      for (unsigned k = 1; k < iq.size(); k += 2) iq[k] = 40;
      const int noise = (j % 2 ? 1 : -1) * static_cast<int>(1 + i % 5);
      const auto shift = [&](unsigned a, unsigned b, int amount) {
        iq[2 * a + 1] += amount;
        iq[2 * b + 1] -= amount;
      };
      shift(18, 23, low + noise);
      shift(46, 41, high - noise);
      shift(9, 18, contrast + noise);
      const auto now = ORIGIN + (i * PER_BIN + j) * STEP;
      packet(now, iq, channel);
      d.observe_motion(now, true, moving);
    }
  }
};

int tone(unsigned i, int rate, int scale = 20) {
  return static_cast<int>(std::lround(scale * std::sin(i * rate * PHASE)));
}

Packet sample(unsigned i, bool oscillate, bool phase, int gain = 1) {
  constexpr int WAVE[] = {0, 5, 8, 8, 5, 0, -5, -8, -8, -5};
  const int change = oscillate ? WAVE[i / PER_BIN % 10] : 0;
  const int noise = (i % 2 ? 1 : -1) * (1 + static_cast<int>(i / PER_BIN % 3));
  Packet iq{};
  for (int j = 0; j < 64; ++j) {
    const bool active = j >= 5 && j < 16;
    iq[2 * j + 1] = static_cast<int8_t>(gain * (32 + (active ? change + noise : 0)));
    if (active) iq[2 * j] = static_cast<int8_t>(gain * ((phase ? change : 0) - noise));
  }
  return iq;
}

char verdict(const PresenceDetector &d) {
  return d.known() ? (d.presence() ? '1' : '0') : '?';
}

void check_stream(uint8_t channel, bool oscillate, bool phase, const char *expected) {
  Stream stream;
  auto &d = stream.d;
  for (uint32_t i = 0; i <= 16 * TICK; ++i) {
    const auto iq = sample(i, oscillate, phase, (i % 3 == 0) ? 2 : 1);
    const auto now = ORIGIN + i * STEP;
    stream.packet(now, iq, channel);
    d.observe_motion(now, true, false);
    TEST_ASSERT_EQUAL(i / PER_BIN, d.sequence());
    if (i / PER_BIN < WINDOW) {
      TEST_ASSERT_EQUAL((WINDOW - i / PER_BIN + 1) / 2, d.warmup_s());
      TEST_ASSERT_FALSE(d.score_valid() || d.wave_valid());
    }
    if (i && i % TICK == 0) TEST_ASSERT_EQUAL(expected[i / TICK - 1], verdict(d));
  }
}

void test_stream_matches_python_decisions_and_rejects_common_gain() {
  // Golden decisions from presence_replay._bins and clocked_presence.Clocked
  // at constant gain. Vary packet gain here, without clipping any component.
  for (const uint8_t channel : {3, 48}) {
    check_stream(channel, false, false, "?????00000000000");
    check_stream(channel, true, false, "?????00111111111");
  }
  check_stream(3, true, true, "?????00111111111");
  check_stream(48, true, true, "??11111111111111");
}

#if CONFIG_ESPECTRE_HT40_PAIRS_2G || CONFIG_ESPECTRE_HT40_PAIRS_5G
void test_ht40_phase_uses_the_unrounded_component_for_clipping() {
  // Both 126.5 and 127 yield 127 in V8. Only the former contributes phase.
  constexpr int WAVE[] = {0, 5, 8, 8, 5, 0, -5, -8, -8, -5};
  for (const int limit : {253, 254, -253, -254}) {
    Stream stream;
    stream.d.set_c5_vht20(true);
    const int sign = limit > 0 ? 1 : -1;
    for (uint32_t i = 0; i <= 8 * TICK; ++i) {
      const auto now = ORIGIN + i * STEP;
      const int change = WAVE[i / PER_BIN % 10];
      const int noise = (i % 2 ? 1 : -1) * (1 + static_cast<int>(i / PER_BIN % 3));
      std::array<int16_t, HT20_CSI_LEN> sums{};
      Packet bytes{};
      for (int j = 4; j <= 60; ++j) {
        if (j == 32) continue;
        const bool active = j >= 5 && j < 16;
        const int offset = j >= 20 && j < 26 ? noise + change : 0;
        sums[2 * j] = active ? sign * (change - noise) * 8 : 0;
        sums[2 * j + 1] = active ? limit : sign * 2 * (60 + offset);
        bytes[2 * j] = static_cast<int8_t>(sums[2 * j] / 2);
        bytes[2 * j + 1] = static_cast<int8_t>(sign * (active ? 127 : 60 + offset));
      }
      PacketAmplitudes frame{};
      stream.motion.set_packet_timestamp_us(now);
      stream.motion.set_ht40_sums(sums.data());
      stream.motion.request_packet_amplitudes(frame);
      stream.motion.process_packet(bytes.data(), bytes.size());
      stream.d.process_ht40_packet(now, sums, 48, frame);
      stream.d.observe_motion(now, true, false);
      // Python Clocked on identical half-unit samples and five-second ticks.
      const char *expected = std::abs(limit) == 253 ? "??111111" : "?????011";
      if (i && i % TICK == 0) TEST_ASSERT_EQUAL(expected[i / TICK - 1], verdict(stream.d));
    }
  }
}
#endif

// Same deterministic half-second profiles as _clocked_group in the Python suite.
enum class Input { Breathing, Quiet, Alternating, Diffuse, Gap };

struct Link {
  clocked_detail::Clocked clock{};
  clocked_detail::Scratch work{};

  clocked_detail::Tick group(unsigned index, Input kind = Input::Breathing, float rate = 17.5f,
                             bool moving = false, double low_amp = .024, double high_amp = .020) {
    clocked_detail::Tick tick{};
    for (unsigned i = 0; i < 10; ++i) {
      float x[clocked_detail::WIDTH]{}, noise[clocked_detail::WIDTH]{};
      const float sign = i % 2 ? 1.f : -1.f;
      std::fill_n(x, 12, 1.f / 12);
      x[15] = .8f;
      noise[0] = noise[12] = noise[16] = sign * .001f;
      noise[4] = -noise[0];
      if (kind == Input::Breathing || kind == Input::Diffuse) {
        const double t = (index * 10 + i) * PHASE;
        const float low = low_amp * std::sin(16.5 * t), high = high_amp * std::sin(26 * t);
        x[0] += low;
        x[4] -= low;
        x[11] += high;
        x[6] -= high;
        x[12] = x[16] = .1 * std::sin(rate * t);
        if (kind == Input::Diffuse) x[12] = sign * .1f;
      } else if (kind == Input::Alternating) {
        x[12] = x[16] = sign * .1f;
      }
      const bool valid = kind != Input::Gap || i != 5;
      TEST_ASSERT_EQUAL(i == 9, clock.push({x, noise, valid}, moving, work, tick));
    }
    // Match the packet wrapper with motion ready. An OFF decision also
    // requires a usable noise estimate from a complete signal window.
    if (tick.on == clocked_detail::Decision::Empty && !tick.power_known)
      tick.on = clocked_detail::Decision::Unknown;
    return tick;
  }
};

void test_c5_ht20_balance_defers_diffuse_entry_but_accepts_coherent_evidence_and_motion() {
  using namespace clocked_detail;
  for (const Band band : {Band::GHz2, Band::GHz5}) {
    Link control, candidate;
    control.clock.reset(band);
    candidate.clock.c5_ht20 = true;
    candidate.clock.reset(band);
    for (unsigned i = 0; i < 15; ++i) {
      const auto input = i < 11 ? Input::Diffuse : Input::Breathing;
      const auto before = control.group(i, input);
      const auto after = candidate.group(i, input);
      if (band == Band::GHz5) {
        TEST_ASSERT_EQUAL(before.on, after.on);
        TEST_ASSERT_EQUAL_FLOAT(before.rates[0], after.rates[0]);
      } else {
        if (i == 7) TEST_ASSERT_EQUAL(Decision::Occupied, before.on);
        TEST_ASSERT_EQUAL(i < 5 ? Decision::Unknown : i < 14 ? Decision::Empty : Decision::Occupied, after.on);
      }
    }
  }
  Link link;
  link.clock.c5_ht20 = true;
  for (unsigned i = 0; i < 7; ++i) link.group(i, Input::Diffuse);
  TEST_ASSERT_EQUAL(Decision::Occupied, link.group(7, Input::Diffuse, 17.5f, true).on);
}

void test_c5_ht20_recovery_lasts_twelve_updates_and_gaps_clear_it_even_with_motion() {
  using namespace clocked_detail;
  for (unsigned quiet : {11U, 12U}) {
    Link link;
    link.clock.c5_ht20 = true;
    for (unsigned i = 0; i < 6; ++i) link.group(i, Input::Quiet);
    TEST_ASSERT_EQUAL(Decision::Occupied, link.group(6, Input::Quiet, 0, true).on);
    for (unsigned i = 0; i < quiet; ++i) link.group(7 + i, Input::Quiet);
    // The last ON is two groups after motion. The third vote falls on
    // recovery update 12 or 13, respectively.
    for (unsigned i = 0; i < 3; ++i) {
      const auto tick = link.group(7 + quiet + i, Input::Alternating);
      TEST_ASSERT_EQUAL(quiet == 11 && i == 2, tick.on == Decision::Occupied);
    }
  }
  Link link;
  link.clock.c5_ht20 = true;
  link.group(0, Input::Quiet, 0, true);
  TEST_ASSERT_EQUAL(Decision::Occupied, link.group(1, Input::Gap, 0, true).on);
  for (unsigned i = 2; i < 11; ++i)
    TEST_ASSERT_FALSE(link.group(i, Input::Alternating).on == Decision::Occupied);
}

void test_c5_vht20_entry_requires_profile_band_and_current_support() {
  using namespace clocked_detail;
  Link link;
  link.clock.reset(Band::GHz5);
  link.group(0);
  TEST_ASSERT_EQUAL(Decision::Unknown, link.group(1).on);
  TEST_ASSERT_EQUAL(Decision::Occupied, link.group(2).on);
  link.clock.c5_vht20 = true;
  link.clock.reset(Band::GHz2);
  link.group(0);
  TEST_ASSERT_EQUAL(Decision::Unknown, link.group(1).on);
  link.clock.reset(Band::GHz5);
  TEST_ASSERT_EQUAL(Decision::Unknown, link.group(0).on);
  TEST_ASSERT_EQUAL(Decision::Occupied, link.group(1).on);
  for (const int gaps : {0, 1, 10, 11}) {
    link.clock.reset(Band::GHz5);
    for (unsigned i = 0; i < 11; ++i)
      TEST_ASSERT_EQUAL(i < 5 ? Decision::Unknown : Decision::Empty, link.group(i, Input::Quiet).on);
    for (int i = 0; i < gaps; ++i)
      TEST_ASSERT_EQUAL(Decision::Unknown, link.group(i, Input::Gap).on);
    for (unsigned i = 0; i < 3; ++i)
      TEST_ASSERT_EQUAL(gaps == 11 && i > 0, link.group(i, Input::Alternating).on == Decision::Occupied);
    TEST_ASSERT_EQUAL(Decision::Occupied, link.group(3, Input::Quiet, 0, true).on);
    TEST_ASSERT_EQUAL(Decision::Occupied, link.group(4, Input::Gap, 0, true).on);
    TEST_ASSERT_EQUAL(Decision::Unknown, link.group(5, Input::Quiet).on);
  }
}

void test_c5_ht20_preserves_both_peaks_when_strengths_cross() {
  Link link;
  link.clock.c5_ht20 = true;
  for (unsigned i = 0; i < 13; ++i) {
    const auto t = link.group(i, Input::Breathing, 17.5f, true, i < 6 ? .024 : .016);
    if (i < 5) continue;
    TEST_ASSERT_EQUAL_FLOAT(16, t.rates[0]);
    TEST_ASSERT_EQUAL_FLOAT(26, t.rates[1]);
  }
  const auto gap = link.group(13, Input::Gap, 0, true);
  TEST_ASSERT_EQUAL_FLOAT(0, gap.rates[0]);
  TEST_ASSERT_EQUAL_FLOAT(0, gap.rates[1]);
  for (unsigned i = 14; i < 19; ++i) link.group(i, Input::Breathing, 17.5f, true, .016);
  const auto restarted = link.group(19, Input::Breathing, 17.5f, true, .016);
  TEST_ASSERT_EQUAL_FLOAT(26, restarted.rates[0]);
  TEST_ASSERT_EQUAL_FLOAT(16, restarted.rates[1]);
}

void test_c5_ht20_confirms_missing_primary_without_holding_stale_rates() {
  Link link;
  link.clock.c5_ht20 = true;
  for (unsigned i = 0; i < 14; ++i) {
    // The spatial view starts empty, then supplies a distant single peak.
    const auto t = link.group(i, Input::Breathing, 17.5f, true, 0, i < 7 ? 0 : .020);
    TEST_ASSERT_EQUAL_FLOAT(i < 6 ? 0 : 17.5f, t.rates[0]);
    TEST_ASSERT_EQUAL_FLOAT(0, t.rates[1]);
  }
  for (unsigned i = 14; i < 20; ++i) link.group(i, Input::Breathing, 0, true, 0, .020);
  const auto single = link.group(20, Input::Breathing, 0, true, 0, .020);
  TEST_ASSERT_EQUAL_FLOAT(26, single.rates[0]);
  for (unsigned i = 21; i < 27; ++i) link.group(i, Input::Quiet, 0, true);
  const auto quiet = link.group(27, Input::Quiet, 0, true);
  TEST_ASSERT_EQUAL_FLOAT(0, quiet.rates[0]);
  TEST_ASSERT_EQUAL_FLOAT(0, quiet.rates[1]);
}

void test_c5_vht20_rates_confirm_recheck_secondary_and_reset() {
  using namespace clocked_detail;
  Link link;
  link.clock.c5_vht20 = true;
  link.clock.reset(Band::GHz5);
  for (const float rate : {17.5f, 26.f, 0.f}) {
    for (unsigned i = 0; i < 6; ++i) {
      const auto tick = link.group(i, Input::Breathing, rate, rate == 0);
      TEST_ASSERT_EQUAL_FLOAT(0, tick.rates[0]);
      TEST_ASSERT_EQUAL_FLOAT(0, tick.rates[1]);
    }
    const auto tick = link.group(6, Input::Breathing, rate, rate == 0);
    TEST_ASSERT_EQUAL(Decision::Occupied, tick.on);
    TEST_ASSERT_FLOAT_WITHIN(.15f, rate == 0 ? 16.5f : rate, tick.rates[0]);
    TEST_ASSERT_EQUAL_FLOAT(rate == 26 ? 0 : 26, tick.rates[1]);
    const auto gap = link.group(7, Input::Gap);
    TEST_ASSERT_EQUAL(Decision::Unknown, gap.on);
    TEST_ASSERT_EQUAL_FLOAT(0, gap.rates[0]);
    TEST_ASSERT_EQUAL_FLOAT(0, gap.rates[1]);
  }
}

void test_release_clock_missing_intervals_and_link_boundaries() {
  Stream stream;
  auto &d = stream.d;
  const auto iq = sample(1, false, false);
  auto packet = [&](uint64_t t, uint8_t channel = 48) {
    stream.packet(ORIGIN + t, iq, channel);
  };
  TEST_ASSERT_FALSE(d.known());
  TEST_ASSERT_EQUAL(0, d.warmup_s());
  packet(0);
  packet(4999999);
  d.observe_motion(ORIGIN + 5000000, true, true);
  packet(5000000);
  TEST_ASSERT_EQUAL('?', verdict(d));
  packet(10000000);
  TEST_ASSERT_EQUAL('1', verdict(d));
  TEST_ASSERT_FALSE(d.score_valid() || d.wave_valid());
  packet(15000000);
  TEST_ASSERT_EQUAL('?', verdict(d));
  // Skip idle time in bounded work, including a motion vote on late release.
  constexpr uint64_t hour = 3600000000ULL;
  d.observe_motion(ORIGIN + hour, true, true);
  packet(hour);
  TEST_ASSERT_EQUAL(hour / PresenceDetector::BIN_US, d.sequence());
  TEST_ASSERT_FALSE(d.known());
  packet(hour + 5000000);
  TEST_ASSERT_TRUE(d.presence());
  packet(hour + 5000001, 36);
  TEST_ASSERT_FALSE(d.known());
  TEST_ASSERT_EQUAL(0, d.sequence());
  d.observe_motion(ORIGIN + hour + 5000002, true, true);
  d.reset();
  packet(hour + 5000003, 3);
  packet(hour + 10000003, 3);
  TEST_ASSERT_FALSE(d.known());
}

void test_negative_requires_motion_and_a_complete_window_after_invalid_input() {
  Stream stream;
  auto &d = stream.d;
  for (uint32_t i = 0; i <= 18 * TICK; ++i) {
    const auto time = ORIGIN + i * STEP;
    auto iq = sample(i, false, false);
    if (i == 9 * TICK + 1) {
      // Neither a duplicate nor an older packet supplies the tenth admission.
      stream.packet(time - STEP, iq);
      stream.packet(time - STEP - 1, iq);
      continue;
    }
    if (i == 10 * TICK + 1) iq.fill(0);
    const size_t length = i == 11 * TICK + 1 ? iq.size() - 1 : iq.size();
    stream.packet(time, iq, 48, length);
    d.observe_motion(time, i >= 6 * TICK, false);
    if (i >= 9 * TICK && i < 12 * TICK && i % TICK == PER_BIN) {
      TEST_ASSERT_EQUAL('?', verdict(d));
      TEST_ASSERT_EQUAL(PresenceDetector::WINDOW_SECONDS, d.warmup_s());
    }
    if (i % TICK == 0) {
      const bool available = (i >= 7 * TICK && i <= 9 * TICK) || i == 18 * TICK;
      TEST_ASSERT_EQUAL(available ? '0' : '?', verdict(d));
      TEST_ASSERT_EQUAL(available, d.score_valid());
    }
    if (i >= 12 * TICK) TEST_ASSERT_EQUAL((18 * TICK - i + 2 * PER_BIN - 1) / (2 * PER_BIN), d.warmup_s());
  }
}

void test_zero_noise_cannot_establish_absence_or_suppress_motion() {
  Stream stream;
  auto &d = stream.d;
  for (uint32_t i = 0; i <= 13 * TICK; ++i) {
    const auto time = ORIGIN + i * STEP;
    stream.packet(time, sample(i < 6 * TICK ? i : 0, false, false));
    d.observe_motion(time, i < 12 * TICK, i >= 12 * TICK);
    if (i == 6 * TICK) TEST_ASSERT_EQUAL('0', verdict(d));
    if (i == 12 * TICK) TEST_ASSERT_EQUAL('?', verdict(d));
  }
  TEST_ASSERT_EQUAL('1', verdict(d));
  TEST_ASSERT_FALSE(d.score_valid() || d.wave_valid());
  TEST_ASSERT_EQUAL_FLOAT(0, d.score());
  TEST_ASSERT_EQUAL_FLOAT(0, d.rate(0));
}

void test_display_peaks_require_local_support_and_reject_harmonics() {
  // Resolve the band edges, separation, and harmonics in both orders.
  const int cases[][4] = {
      {12, 0, 12, 0}, {8, 0, 8, 0}, {0, 36, 36, 0}, {6, 0, 0, 0}, {38, 0, 0, 0},
      {12, 16, 12, 0}, {12, 18, 12, 18}, {12, 20, 12, 20},
      {12, 22, 12, 0}, {12, 24, 12, 0}, {12, 26, 12, 0}, {12, 28, 12, 28},
      {26, 10, 26, 10}, {28, 10, 10, 0}, {30, 10, 10, 0}, {32, 10, 10, 0}, {34, 10, 34, 10},
      {8, 28, 8, 28}, {8, 30, 8, 0}, {8, 32, 8, 0}, {8, 34, 8, 0}, {8, 36, 8, 36}};
  for (const auto &test : cases) {
    Stream stream;
    for (unsigned i = 0; i <= WINDOW; ++i) stream.bin(i, tone(i, test[0]), tone(i, test[1], 16));
    const auto &d = stream.d;
    TEST_ASSERT_TRUE(d.presence() && d.score_valid() && d.wave_valid());
    TEST_ASSERT_EQUAL_FLOAT(test[2], d.rate(0));
    TEST_ASSERT_EQUAL_FLOAT(test[3], d.rate(1));
    TEST_ASSERT_EQUAL_FLOAT(0, d.rate(2));
  }
}

void test_wave_updates_between_decisions_and_clears_on_loss_or_reset() {
  Stream stream;
  auto &d = stream.d;
  for (unsigned i = 0; i <= WINDOW; ++i) stream.bin(i, tone(i, 12), tone(i, 18, 16));
  TEST_ASSERT_TRUE(d.wave_valid());
  const float score = d.score();
  // Independent linear detrend and SciPy SOS reference on the quantized tone.
  TEST_ASSERT_FLOAT_WITHIN(1e-5f, -.21161087f, d.wave());
  TEST_ASSERT_FLOAT_WITHIN(1e-5f, .05556556f, d.wave_filtered());
  stream.bin(WINDOW + 1, 0, 0);
  TEST_ASSERT_EQUAL_FLOAT(score, d.score());
  TEST_ASSERT_FLOAT_WITHIN(1e-5f, .07208722f, d.wave());
  TEST_ASSERT_FLOAT_WITHIN(1e-5f, .31026359f, d.wave_filtered());
  Stream interrupted = {};
  for (unsigned i = 0; i <= WINDOW; ++i) interrupted.bin(i, tone(i, 12), 0);
  TEST_ASSERT_TRUE(interrupted.d.wave_valid());
  interrupted.bin(WINDOW + 2, 0, 0);
  TEST_ASSERT_FALSE(interrupted.d.known() || interrupted.d.score_valid() || interrupted.d.wave_valid());
  TEST_ASSERT_EQUAL_FLOAT(0, interrupted.d.rate(0));
  TEST_ASSERT_EQUAL_FLOAT(0, interrupted.d.wave_filtered());

  d.reset();
  TEST_ASSERT_EQUAL(0, d.sequence());
  TEST_ASSERT_FALSE(d.known() || d.score_valid() || d.wave_valid());
  TEST_ASSERT_EQUAL_FLOAT(0, d.score());
  TEST_ASSERT_EQUAL_FLOAT(0, d.wave());
  TEST_ASSERT_EQUAL_FLOAT(0, d.wave_filtered());
  TEST_ASSERT_EQUAL_FLOAT(0, d.rate(0));
  TEST_ASSERT_EQUAL_FLOAT(0, d.rate(1));
}

void check_published_bin(const PresenceDetector &reference, const PresenceDetector &actual) {
  TEST_ASSERT_EQUAL(reference.sequence(), actual.sequence());
  TEST_ASSERT_EQUAL(reference.warmup_s(), actual.warmup_s());
  TEST_ASSERT_EQUAL(verdict(reference), verdict(actual));
  TEST_ASSERT_EQUAL(reference.score_valid(), actual.score_valid());
  TEST_ASSERT_EQUAL(reference.score(), actual.score());
  TEST_ASSERT_EQUAL(reference.wave_valid(), actual.wave_valid());
  TEST_ASSERT_EQUAL(reference.wave(), actual.wave());
  TEST_ASSERT_EQUAL(reference.wave_filtered(), actual.wave_filtered());
  TEST_ASSERT_EQUAL(reference.rate(0), actual.rate(0));
  TEST_ASSERT_EQUAL(reference.rate(1), actual.rate(1));
}

void test_shared_pair_requires_confirmation_and_fresh_support_on_both_axes() {
  clocked_detail::BreathingTracker tracker;
  clocked_detail::BreathingSpectrum work;
  float waves[3][120];
  const auto signal = [&](unsigned view, unsigned a, unsigned b) {
    for (unsigned i = 0; i < 120; ++i)
      waves[view][i] = .5f * std::sin(i * a * PHASE) + .42f * std::sin(i * b * PHASE);
  };
  const auto update = [&](unsigned mask, bool pair) {
    tracker.begin(waves, mask);
    unsigned steps = 0;
    while (!tracker.step(work)) {
      TEST_ASSERT_TRUE(++steps < 240);
      TEST_ASSERT_EQUAL_FLOAT(0, tracker.rates[0]);
      TEST_ASSERT_EQUAL_FLOAT(0, tracker.rates[1]);
    }
    TEST_ASSERT_FLOAT_WITHIN(.1f, pair ? 12.f : 0.f, tracker.rates[0]);
    TEST_ASSERT_FLOAT_WITHIN(.1f, pair ? 18.f : 0.f, tracker.rates[1]);
  };
  signal(0, 12, 18);
  signal(1, 12, 0);
  signal(2, 18, 0);
  for (int i = 0; i < 8; ++i) update(6, false);  // Separate peaks cannot start a pair.
  for (int i = 0; i < 5; ++i) update(1, false);
  update(1, true);
  update(6, true);  // Both projections are now needed.
  update(2, false);
  update(2, false);
  update(6, true);  // Last possible reacquisition at 15 seconds.
  for (int i = 0; i < 3; ++i) update(2, false);
  update(6, false);
  signal(1, 16, 24);
  for (int i = 0; i < 8; ++i) update(3, false);  // Incompatible tie.
  signal(2, 12, 18);
  for (int i = 0; i < 5; ++i) update(7, false);
  update(7, true);
  tracker.begin(waves, 7);
  for (int i = 0; i < 23; ++i) TEST_ASSERT_FALSE(tracker.step(work));
  tracker.reset();
  TEST_ASSERT_TRUE(tracker.step(work));
  update(7, false);
}

struct PairReplay {
  clocked_detail::BreathingTracker tracker{};
  clocked_detail::BreathingSpectrum work{};
  float waves[3][120]{};

  void signal(unsigned view, unsigned a, unsigned b = 0) {
    for (unsigned i = 0; i < 120; ++i)
      waves[view][i] = .5f * std::sin(i * a * PHASE) + .42f * std::sin(i * b * PHASE);
  }

  float update(unsigned mask, float primary, float alternate = 0) {
    tracker.begin(waves, mask);
    tracker.start_recovery(primary);
    while (!tracker.step(work)) {}
    const float original = tracker.rates[1];
    if (original) primary = tracker.rates[0];
    const float second = tracker.recover(primary, original);
    return tracker.guard(primary, second ? second : alternate);
  }
};

void test_compact_recovery_requires_three_agreements_and_never_anchors_itself() {
  PairReplay replay;
  replay.signal(0, 12, 18);
  replay.signal(1, 12, 18);
  replay.signal(2, 12);
  for (int i = 0; i < 2; ++i) TEST_ASSERT_EQUAL_FLOAT(0, replay.update(3, 12));
  TEST_ASSERT_FLOAT_WITHIN(.1f, 18, replay.update(3, 12));
  TEST_ASSERT_EQUAL_FLOAT(0, replay.tracker.rates[1]);
  TEST_ASSERT_EQUAL_FLOAT(0, replay.update(4, 12));  // Only the primary is present.
  TEST_ASSERT_EQUAL_FLOAT(0, replay.update(1, 12));  // One fit cannot reuse a recovered pair.
  replay.tracker.reset();
  for (int i = 0; i < 2; ++i) TEST_ASSERT_EQUAL_FLOAT(0, replay.update(3, 12));
  TEST_ASSERT_EQUAL_FLOAT(0, replay.update(3, 0));  // Missing primary interrupts the vote.
  TEST_ASSERT_EQUAL_FLOAT(0, replay.update(3, 12));
}

void test_compact_anchor_expires_at_two_minutes_and_requires_a_current_fit() {
  PairReplay replay;
  replay.signal(0, 12, 18);
  replay.signal(1, 12);
  for (int i = 0; i < 6; ++i) replay.update(1, 12);
  TEST_ASSERT_FLOAT_WITHIN(.1f, 18, replay.tracker.rates[1]);
  for (int i = 0; i < 23; ++i) TEST_ASSERT_EQUAL_FLOAT(0, replay.update(2, 12));
  TEST_ASSERT_FLOAT_WITHIN(.1f, 12, replay.update(1, 18));  // Primary can change sides.
  TEST_ASSERT_EQUAL_FLOAT(0, replay.tracker.rates[1]);
  TEST_ASSERT_EQUAL_FLOAT(0, replay.update(1, 18));  // Previous recovery did not refresh the anchor.
  replay.tracker.reset();
  TEST_ASSERT_EQUAL_FLOAT(0, replay.update(1, 12));
}

void test_recovery_guard_preserves_originals_and_checks_continuity_and_octaves() {
  PairReplay replay;
  replay.signal(0, 12, 18);
  replay.signal(1, 24);
  replay.signal(2, 24);
  for (int i = 0; i < 5; ++i) replay.update(1, 12);
  TEST_ASSERT_FLOAT_WITHIN(.1f, 18, replay.update(1, 12));
  // A candidate from a separate spatial estimator may bridge an isolated
  // miss only if the other projections do not corroborate a competing octave.
  TEST_ASSERT_EQUAL_FLOAT(0, replay.update(6, 12, 18));
  TEST_ASSERT_EQUAL_FLOAT(18, replay.update(6, 12, 18));  // First-miss check only.
  TEST_ASSERT_EQUAL_FLOAT(12, replay.update(6, 18, 12));  // Same pair, different order.
  TEST_ASSERT_EQUAL_FLOAT(0, replay.update(6, 12, 21));
  for (int i = 0; i < 5; ++i) replay.update(1, 12, 21);
  TEST_ASSERT_FLOAT_WITHIN(.1f, 18, replay.update(1, 12));
  TEST_ASSERT_FLOAT_WITHIN(.1f, 18, replay.update(2, 12, 18));  // Only one octave vote.
}

void test_recovery_guard_survives_missing_projections_but_not_a_gap_or_motion() {
  clocked_detail::BreathingProjections projections{};
  clocked_detail::Tick tick{};
  tick.on = clocked_detail::Decision::Occupied;
  for (int i = 0; i < 12; ++i) TEST_ASSERT_FALSE(projections.start(tick, true));
  auto &tracker = projections.tracker;
  // Spatial estimates can still arrive without a full minute on any projection.
  TEST_ASSERT_EQUAL_FLOAT(21, tracker.guard(12, 21));
  TEST_ASSERT_FALSE(projections.start(tick, true));
  TEST_ASSERT_EQUAL_FLOAT(0, tracker.guard(12, 18));
  TEST_ASSERT_FALSE(projections.start(tick, true));
  TEST_ASSERT_EQUAL_FLOAT(18, tracker.guard(12, 18));
  tick.e.motion = true;
  TEST_ASSERT_FALSE(projections.start(tick, true));
  TEST_ASSERT_EQUAL_FLOAT(21, tracker.guard(12, 21));
}

// Orthogonal DCT coordinates expose a weak second source. Putting both
// sinusoids on the same axis makes the second disappear in the residual.
struct SpatialReplay {
  clocked_detail::BreathingSpatial tracker{};
  clocked_detail::SpatialWork work{};

  float update(float second, bool same_axis = false, bool first_half_only = false) {
    for (int i = 0; i < 120; ++i) {
      const float first = .08f * std::sin(i * 12 * PHASE);
      const float other = first_half_only && i >= 60 ? 0.f : .05f * std::cos(i * second * PHASE);
      work.samples[i][0] = .21f + first + (same_axis ? other : 0.f);
      work.samples[i][1] = -.12f + (same_axis ? 0.f : other);
      work.samples[i][2] = .0002f * i;
    }
    TEST_ASSERT_TRUE(tracker.begin(work, 12));
    TEST_ASSERT_FALSE(tracker.step(work));
    // No earlier second rate is visible while the next check runs.
    TEST_ASSERT_EQUAL_FLOAT(0, tracker.secondary());
    unsigned steps = 1;
    while (!tracker.step(work)) TEST_ASSERT_TRUE(++steps < 70);
    return tracker.secondary();
  }
};

void test_spatial_pair_requires_current_independent_support_and_three_matching_updates() {
  static_assert(sizeof(clocked_detail::SpatialWork) <= sizeof(clocked_detail::Scratch));
  SpatialReplay replay;
  for (int i = 0; i < 3; ++i) TEST_ASSERT_EQUAL_FLOAT(0, replay.update(24));  // Harmonic of 12.
  for (int i = 0; i < 3; ++i) TEST_ASSERT_EQUAL_FLOAT(0, replay.update(18, true));
  for (int i = 0; i < 3; ++i) TEST_ASSERT_EQUAL_FLOAT(0, replay.update(18, false, true));
  TEST_ASSERT_EQUAL_FLOAT(0, replay.update(18));
  TEST_ASSERT_EQUAL_FLOAT(0, replay.update(18));
  TEST_ASSERT_EQUAL_FLOAT(0, replay.update(21));  // Break the sequence.
  TEST_ASSERT_EQUAL_FLOAT(0, replay.update(18));
  TEST_ASSERT_EQUAL_FLOAT(0, replay.update(18));
  TEST_ASSERT_FLOAT_WITHIN(.01f, 18, replay.update(18));
  TEST_ASSERT_EQUAL_FLOAT(0, replay.update(18, true));  // No stale output from the anchor.
  TEST_ASSERT_FLOAT_WITHIN(.01f, 18, replay.update(18));
  replay.tracker.reset();
  TEST_ASSERT_EQUAL_FLOAT(0, replay.update(18));
}

void test_spatial_pair_reacquisition_expires_and_accepts_swapped_originals() {
  SpatialReplay replay;
  replay.tracker.observe(18, 12);
  for (int i = 0; i < 2; ++i) TEST_ASSERT_FALSE(replay.tracker.begin(replay.work, 0));
  TEST_ASSERT_FLOAT_WITHIN(.01f, 18, replay.update(18));  // Third update, 15 seconds.
  for (int i = 0; i < 3; ++i) replay.tracker.observe(0, 0);
  TEST_ASSERT_EQUAL_FLOAT(0, replay.update(18));
  TEST_ASSERT_EQUAL_FLOAT(0, replay.update(18));
  replay.tracker.observe(0, 0);
  TEST_ASSERT_EQUAL_FLOAT(0, replay.update(18));  // Missing primary interrupts the vote.
}

void test_spatial_ring_needs_a_quiet_minute_and_prefers_confirmed_spatial_rates() {
  clocked_detail::State state{};
  clocked_detail::Vht20Breathing spatial;
  clocked_detail::SpatialWork work{};
  PairReplay replay;
  replay.signal(0, 12, 21);
  replay.signal(1, 12, 21);
  float signal[clocked_detail::WIDTH]{}, noise[clocked_detail::WIDTH]{};
  std::fill_n(signal, 12, 1.f / 12);
  for (int tick = 1; tick <= 30; ++tick) {
    for (int i = (tick - 1) * 10; i < tick * 10; ++i) {
      signal[12] = .08f * std::sin(i * 12 * PHASE);
      signal[13] = .05f * std::cos(i * 18 * PHASE);
      spatial.before_ingest(state);
      TEST_ASSERT_TRUE(state.ingest({signal, noise, true}));
    }
    clocked_detail::Tick result{};
    result.on = clocked_detail::Decision::Occupied;
    result.rates[0] = 12;
    if (tick >= 12 && tick <= 14) {
      replay.tracker.begin(replay.waves, 3);
      replay.tracker.start_recovery(12);
      while (!replay.tracker.step(replay.work)) {}
    } else {
      replay.tracker.reset();
    }
    if (tick == 16) {
      spatial.reset();
      continue;
    }
    const bool scan = spatial.begin(state, work, result);
    TEST_ASSERT_EQUAL((tick >= 12 && tick <= 15) || tick >= 28, scan);
    if (scan) {
      while (!spatial.step(work)) {}
    }
    spatial.finish(result, replay.tracker);
    TEST_ASSERT_EQUAL_FLOAT(12, result.rates[0]);
    // At 14 the confirmed 18 cpm wins over a conflicting compact 21 cpm.
    // The reset at 16 requires a full minute and three confirmations.
    TEST_ASSERT_EQUAL_FLOAT(tick == 14 || tick == 15 || tick == 30 ? 18 : 0, result.rates[1]);
  }
}

void test_moving_primary_continuation_needs_both_anchors_and_expires() {
  clocked_detail::BreathingRecovery filter;
  const auto update = [&](float rate, bool moving, bool ready = true) {
    clocked_detail::Tick tick{};
    tick.on = clocked_detail::Decision::Occupied;
    tick.power_known = true;
    tick.rates[0] = rate;
    tick.e.motion = moving;
    const bool check = filter.begin(tick, ready);
    TEST_ASSERT_EQUAL(check, ready && moving && rate && !tick.rates[0]);
    return tick.rates[0];
  };
  TEST_ASSERT_EQUAL_FLOAT(12, update(12, false));
  for (int i = 0; i < 6; ++i) TEST_ASSERT_EQUAL_FLOAT(13.5f, update(13.5f, true));
  TEST_ASSERT_EQUAL_FLOAT(0, update(13.5f, true));
  TEST_ASSERT_EQUAL_FLOAT(12, update(12, false));
  TEST_ASSERT_EQUAL_FLOAT(13, update(13, true));
  TEST_ASSERT_EQUAL_FLOAT(0, update(14, true));   // Too far from quiet.
  TEST_ASSERT_EQUAL_FLOAT(0, update(12, true));   // No fresh quiet anchor.
  TEST_ASSERT_EQUAL_FLOAT(12, update(12, false));
  TEST_ASSERT_EQUAL_FLOAT(13, update(13, true));
  TEST_ASSERT_EQUAL_FLOAT(0, update(11, true));   // Too far from the last accepted rate.
  TEST_ASSERT_EQUAL_FLOAT(0, update(12, false, false));
  TEST_ASSERT_EQUAL_FLOAT(0, filter.previous());
  TEST_ASSERT_EQUAL_FLOAT(12, update(12, false));
  TEST_ASSERT_EQUAL_FLOAT(0, update(0, true));
  TEST_ASSERT_EQUAL_FLOAT(0, update(12, true));
  filter.reset();
  TEST_ASSERT_EQUAL_FLOAT(0, filter.previous());
  TEST_ASSERT_EQUAL_FLOAT(0, update(12, true));
}

void test_recovery_matches_python_fits_handoff_and_periodicity() {
  // Same inputs as motion_recovery in tools/analyze_raw_breathing.py.
  // Start off the ring boundary to exercise both independent write cursors.
  enum class Shape { Full, Short, Other, Harmonic, Jump, FlatPhase };
  const auto replay = [](Shape shape, unsigned quiet_pairs, unsigned rejected) {
    clocked_detail::BreathingRecovery filter;
    clocked_detail::State state{};
    for (int i = -63; i < 60; ++i) {
      float x[clocked_detail::WIDTH]{}, noise[clocked_detail::WIDTH]{};
      std::fill_n(x, 12, 1.f / 12);
      const float wave = std::sin(i * PHASE * 12);
      float shift = wave;
      if (shape == Shape::Short && i < 20) shift = -wave;
      if (shape == Shape::Other) shift = std::sin(i * PHASE * 16);
      if (shape == Shape::Harmonic) shift += 1.25f * std::sin(i * PHASE * 24);
      if (shape == Shape::Jump && i == 22) shift *= 10;
      x[0] += .005f * shift;
      x[1] -= .005f * shift;
      x[15] = .8f;
      x[16] = shape == Shape::FlatPhase ? 0.f : .12f * wave;
      TEST_ASSERT_TRUE(state.ingest({x, noise, true}));
      filter.sample(state, x);
    }
    clocked_detail::Tick tick{};
    tick.on = clocked_detail::Decision::Occupied;
    tick.power_known = true;
    for (unsigned i = 0; i < quiet_pairs; ++i) {
      tick.rates[0] = 18;
      tick.rates[1] = 12;
      TEST_ASSERT_FALSE(filter.begin(tick, true));
    }
    tick.e.motion = true;
    tick.rates[1] = 0;
    for (unsigned i = 0; i <= rejected; ++i) {
      tick.rates[0] = 12;
      TEST_ASSERT_TRUE(filter.begin(tick, true));
      TEST_ASSERT_EQUAL_FLOAT(0, tick.rates[0]);
    }
    clocked_detail::RecoveryWork work{};
    unsigned steps = 0;
    while (!filter.step(state, work, tick)) {
      TEST_ASSERT_TRUE(++steps < 32);
      TEST_ASSERT_EQUAL_FLOAT(0, tick.rates[0]);
    }
    TEST_ASSERT_TRUE(tick.e.motion);
    TEST_ASSERT_EQUAL_FLOAT(0, tick.rates[1]);
    return tick.rates[0];
  };
  TEST_ASSERT_EQUAL_FLOAT(12, replay(Shape::Full, 0, 0));
  TEST_ASSERT_EQUAL_FLOAT(12, replay(Shape::Short, 0, 0));
  TEST_ASSERT_EQUAL_FLOAT(0, replay(Shape::Other, 2, 0));
  TEST_ASSERT_EQUAL_FLOAT(12, replay(Shape::Other, 3, 0));
  TEST_ASSERT_EQUAL_FLOAT(0, replay(Shape::Harmonic, 0, 1));
  TEST_ASSERT_EQUAL_FLOAT(12, replay(Shape::Harmonic, 0, 2));
  TEST_ASSERT_EQUAL_FLOAT(0, replay(Shape::Jump, 3, 0));
  TEST_ASSERT_EQUAL_FLOAT(0, replay(Shape::FlatPhase, 0, 0));
}

void test_c5_shared_pair_preserves_a_higher_primary() {
  for (const uint8_t channel : {3, 48}) {
    Stream synchronous, sliced;
    for (auto *d : {&synchronous.d, &sliced.d}) {
      if (channel == 3) d->set_c5_ht20(true);
      else d->set_c5_vht20(true);
      d->set_shared_breathing(true);
    }
    sliced.d.set_deferred(true);
    for (unsigned i = 0; i <= 240; ++i) {
      const int signal = tone(i, 12, 12) + tone(i, 18, 14);
      sliced.bin(i, signal, 0, 0, channel, i < 60);
      unsigned steps = 0;
      while (sliced.d.pending()) {
        TEST_ASSERT_TRUE(++steps < 400);
        sliced.d.run_step();
      }
      synchronous.bin(i, signal, 0, 0, channel, i < 60);
      check_published_bin(synchronous.d, sliced.d);
      if (i == 220 || i == 230 || i == 240) {
        TEST_ASSERT_FLOAT_WITHIN(.25f, 18, sliced.d.rate(0));
        if (i == 220) TEST_ASSERT_EQUAL_FLOAT(0, sliced.d.rate(1));
        else TEST_ASSERT_FLOAT_WITHIN(.25f, 12, sliced.d.rate(1));
      }
    }
  }
}

void test_moving_primary_recovery_is_atomic_and_drops_late_results() {
  for (uint8_t channel : {3, 48}) {
    Stream reference, delayed;
    for (auto *d : {&reference.d, &delayed.d}) {
      if (channel == 48) d->set_c5_vht20(true);
      else d->set_c5_ht20(true);
      d->set_shared_breathing(true);
      d->set_deferred(true);
    }
    auto &d = delayed.d;
    for (unsigned i = 0; i <= 9 * TICK; ++i) {
      const auto now = ORIGIN + i * STEP;
      const auto iq = sample(i, true, true);
      for (auto *stream : {&reference, &delayed}) {
        stream->packet(now, iq, channel);
        stream->d.observe_motion(now, true, true);
      }
      unsigned steps = 0;
      while (reference.d.pending()) {
        TEST_ASSERT_TRUE(++steps < 400);
        reference.d.run_step();
      }
      if (i == 8 * TICK) {
        TEST_ASSERT_EQUAL_FLOAT(12.f, reference.d.rate(0));
        // Stop before the last recovery slice and publication. A packet
        // crossing the next boundary must cancel the unfinished check.
        TEST_ASSERT_TRUE(steps > 2);
        for (unsigned j = 0; j < steps - 2; ++j) d.run_step();
        TEST_ASSERT_EQUAL_FLOAT(12.f, d.rate(0));  // Still the preceding group.
      } else if (i < 8 * TICK || i >= 8 * TICK + PER_BIN) {
        while (d.pending()) d.run_step();
        if (i >= 8 * TICK && i < 9 * TICK) {
          TEST_ASSERT_TRUE(d.presence() && d.wave_valid());
          TEST_ASSERT_EQUAL_FLOAT(0.f, d.rate(0));
        } else {
          check_published_bin(reference.d, d);
        }
      }
    }
    TEST_ASSERT_EQUAL_FLOAT(12.f, d.rate(0));
    TEST_ASSERT_EQUAL_FLOAT(0.f, d.rate(1));
  }
}

void test_c5_shared_pair_respects_motion_and_cancels_late_sweeps() {
  for (const uint8_t channel : {3, 48}) {
    Stream synchronous, sliced;
    for (auto *d : {&synchronous.d, &sliced.d}) {
      if (channel == 3) d->set_c5_ht20(true);
      else d->set_c5_vht20(true);
      d->set_shared_breathing(true);
    }
    auto &d = sliced.d;
    d.set_deferred(true);
    const auto feed = [&](Stream &s, unsigned i) {
      s.bin(i, tone(i, 12, 14) + tone(i, 18, 12), 0, 0, channel, i < 60 || i >= 250);
    };
    for (unsigned i = 0; i <= 260; ++i) {
      feed(sliced, i);
      unsigned steps = 0;
      while (d.pending()) {
        TEST_ASSERT_TRUE(++steps < 400);
        check_published_bin(synchronous.d, d);
        d.run_step();
      }
      feed(synchronous, i);
      check_published_bin(synchronous.d, d);
      if (i < 230 || i == 260) TEST_ASSERT_EQUAL_FLOAT(0, d.rate(1));
      if (i == 240) {
        TEST_ASSERT_FLOAT_WITHIN(.25f, 12, d.rate(0));
        TEST_ASSERT_FLOAT_WITHIN(.25f, 18, d.rate(1));
      }
    }
    // Let another minute of quiet observations elapse. Interrupt the
    // computation in the middle of a spectrum by advancing the bin clock.
    const auto quiet = [&](unsigned i) {
      sliced.bin(i, tone(i, 12, 14) + tone(i, 18, 12), 0, 0, channel, false);
    };
    for (unsigned i = 261; i < 450; ++i) {
      quiet(i);
      while (d.pending()) d.run_step();
    }
    TEST_ASSERT_FLOAT_WITHIN(.25f, 18, d.rate(1));
    quiet(450);
    for (unsigned step = 0; step < 100; ++step) {
      TEST_ASSERT_TRUE(d.pending());
      d.run_step();
    }
    quiet(451);
    TEST_ASSERT_EQUAL(450, d.sequence());
    TEST_ASSERT_EQUAL_FLOAT(0, d.rate(1));
    TEST_ASSERT_TRUE(d.rate(0) > 0);
    while (d.pending()) d.run_step();
    for (unsigned i = 452; i <= 460; ++i) {
      quiet(i);
      while (d.pending()) d.run_step();
    }
    TEST_ASSERT_EQUAL_FLOAT(0, d.rate(1));  // A fresh confirmation is required.
    d.reset();
    TEST_ASSERT_FALSE(d.pending());
    TEST_ASSERT_EQUAL_FLOAT(0, d.rate(0));
  }
}

void test_deferred_spectrum_publishes_exactly_once_before_the_next_bin() {
  // Model 10 ms cycles with half the time available for presence. Reserve
  // every 25th cycle for motion. Estimates exercise scheduling, not host CPU speed.
  constexpr uint32_t cycle_us = 10000;
  enum class Profile { Legacy, HT20, VHT20 };
  for (const auto profile : {Profile::Legacy, Profile::HT20, Profile::VHT20}) {
    const uint8_t channel = profile == Profile::VHT20 ? 48 : 3;
    Stream reference, sliced;
    auto &d = sliced.d;
    if (profile == Profile::VHT20) {
      reference.d.set_c5_vht20(true);
      d.set_c5_vht20(true);
    } else if (profile == Profile::HT20) {
      reference.d.set_c5_ht20(true);
      d.set_c5_ht20(true);
    }
    d.set_deferred(true);
    bool split = false;
    for (unsigned i = 0; i <= 2 * WINDOW; ++i) {
      const int low = tone(i, 12), high = tone(i, 20, 16);
      sliced.bin(i, low, high, 0, channel);
      TEST_ASSERT_EQUAL(i != 0, d.pending());
      for (unsigned cycle = 0; d.pending() && cycle * cycle_us < PresenceDetector::BIN_US; ++cycle) {
        if (cycle % 25 == 0) continue;
        uint32_t available = cycle_us / 2;
        while (d.pending() && d.next_step_us() <= available) {
          // The previous coherent snapshot remains visible throughout a sweep.
          check_published_bin(reference.d, d);
          TEST_ASSERT_EQUAL(ORIGIN + i * PresenceDetector::BIN_US, d.pending_since_us());
          TEST_ASSERT_TRUE(d.next_step_us() > 0);
          available -= d.next_step_us();
          d.run_step();
        }
        split |= d.pending();
      }
      TEST_ASSERT_FALSE(d.pending());
      TEST_ASSERT_EQUAL(0, d.pending_since_us());
      TEST_ASSERT_EQUAL(0, d.next_step_us());
      reference.bin(i, low, high, 0, channel);
      check_published_bin(reference.d, d);
    }
    TEST_ASSERT_TRUE(split);
    TEST_ASSERT_TRUE(d.wave_valid() && d.rate(0) > 0 && d.rate(1) > 0);
  }
}

void test_deferred_decision_latches_motion_and_readiness_at_the_boundary() {
  Stream stream;
  auto &d = stream.d;
  d.set_c5_vht20(true);
  d.set_deferred(true);
  for (uint32_t i = 0; i <= 8 * TICK; ++i) {
    const auto now = ORIGIN + i * STEP;
    stream.packet(now, sample(i, false, false));
    // At 30 s the first ready vote belongs to the new group. At 35 s the
    // first positive motion vote also arrives before the old result publishes.
    d.observe_motion(now, i >= 6 * TICK, i == 7 * TICK);
    for (uint32_t budget = PresenceDetector::BIN_US; d.pending() && budget >= d.next_step_us();) {
      TEST_ASSERT_TRUE(d.next_step_us() > 0);
      budget -= d.next_step_us();
      d.run_step();
    }
    TEST_ASSERT_FALSE(d.pending());
    if (i == 6 * TICK) TEST_ASSERT_EQUAL('?', verdict(d));
    if (i == 7 * TICK) TEST_ASSERT_EQUAL('0', verdict(d));
    if (i == 8 * TICK) TEST_ASSERT_EQUAL('1', verdict(d));
  }
}

void test_deferred_work_drains_on_overrun_and_cancels_on_link_change() {
  Stream stream;
  auto &d = stream.d;
  d.set_c5_vht20(true);
  for (unsigned i = 0; i < WINDOW; ++i) stream.bin(i, tone(i, 12), 0);
  d.set_deferred(true);
  stream.bin(WINDOW, 0, 0);
  d.run_step();
  TEST_ASSERT_TRUE(d.pending());
  TEST_ASSERT_EQUAL(WINDOW - 1, d.sequence());
  // With no further service, the next boundary must complete the old sweep
  // before the new bin can reuse its scratch storage.
  stream.bin(WINDOW + 1, 0, 0);
  TEST_ASSERT_TRUE(d.pending() && d.wave_valid());
  TEST_ASSERT_EQUAL(WINDOW, d.sequence());
  d.set_deferred(false);
  TEST_ASSERT_FALSE(d.pending());
  TEST_ASSERT_EQUAL(WINDOW + 1, d.sequence());
  d.set_deferred(true);
  stream.bin(WINDOW + 2, 0, 0);
  TEST_ASSERT_TRUE(d.pending());
  stream.bin(WINDOW + 3, 0, 0, 0, 3);
  d.run_step();
  TEST_ASSERT_FALSE(d.pending() || d.known() || d.wave_valid());
  TEST_ASSERT_EQUAL(0, d.sequence());
  stream.bin(WINDOW + 4, 0, 0, 0, 3);
  TEST_ASSERT_TRUE(d.pending());
  d.reset();
  d.run_step();
  TEST_ASSERT_FALSE(d.pending());
  TEST_ASSERT_EQUAL(0, d.sequence());
}

void test_wave_filters_the_selected_signal_before_display_scaling() {
  for (const int rate : {2, 12, 18, 52}) {
    Stream stream;
    float raw = 0, filtered = 0;
    for (unsigned i = 0; i <= 2 * WINDOW; ++i) {
      stream.bin(i, tone(i, rate), 0);
      if (i <= WINDOW) continue;
      TEST_ASSERT_TRUE(stream.d.wave_valid());
      raw += stream.d.wave() * stream.d.wave();
      filtered += stream.d.wave_filtered() * stream.d.wave_filtered();
    }
    const float ratio = std::sqrt(filtered / raw);
    if (rate == 12 || rate == 18) TEST_ASSERT_FLOAT_WITHIN(.1f, 1.f, ratio);
    else TEST_ASSERT_TRUE(ratio < .1f);
  }
}

void test_alignment_across_primary_and_projected_wave_sources() {
  Stream reference, mirrored;
  for (unsigned i = 0; i <= 4 * WINDOW; ++i) {
    // Keep an overlap for the polarity test. First the stronger share
    // changes, then both shares become too weak and the projection wins.
    const unsigned section = i / WINDOW;
    const int low = tone(i, 12, section == 2 ? 1 : section == 1 ? 12 : 20);
    const int high = tone(i, 12, section == 2 ? 2 : section == 1 ? 20 : 11);
    const int contrast = tone(i, 12);
    reference.bin(i, low, high, contrast);
    mirrored.bin(i, low, -high, -contrast);
    if (i < WINDOW) continue;
    TEST_ASSERT_TRUE(reference.d.wave_valid() && mirrored.d.wave_valid());
    TEST_ASSERT_FLOAT_WITHIN(1e-5f, reference.d.wave(), mirrored.d.wave());
    TEST_ASSERT_FLOAT_WITHIN(1e-5f, reference.d.wave_filtered(), mirrored.d.wave_filtered());
    if (i % WINDOW == 0) {
      // Detrended energy ratios of the primary pair, except for the third
      // window where the adaptive contrast is the only supported source.
      constexpr float expected[] = {63.50906f, 66.87483f, 100.06517f, 63.50906f};
      TEST_ASSERT_FLOAT_WITHIN(.002f, expected[section - 1], mirrored.d.score());
      TEST_ASSERT_EQUAL_FLOAT(12, mirrored.d.rate(0));
    }
  }
}

}  // namespace

int process() {
  UNITY_BEGIN();
  RUN_TEST(test_stream_matches_python_decisions_and_rejects_common_gain);
#if CONFIG_ESPECTRE_HT40_PAIRS_2G || CONFIG_ESPECTRE_HT40_PAIRS_5G
  RUN_TEST(test_ht40_phase_uses_the_unrounded_component_for_clipping);
#endif
  RUN_TEST(test_c5_ht20_balance_defers_diffuse_entry_but_accepts_coherent_evidence_and_motion);
  RUN_TEST(test_c5_ht20_recovery_lasts_twelve_updates_and_gaps_clear_it_even_with_motion);
  RUN_TEST(test_c5_vht20_entry_requires_profile_band_and_current_support);
  RUN_TEST(test_c5_vht20_rates_confirm_recheck_secondary_and_reset);
  RUN_TEST(test_c5_ht20_preserves_both_peaks_when_strengths_cross);
  RUN_TEST(test_c5_ht20_confirms_missing_primary_without_holding_stale_rates);
  RUN_TEST(test_release_clock_missing_intervals_and_link_boundaries);
  RUN_TEST(test_negative_requires_motion_and_a_complete_window_after_invalid_input);
  RUN_TEST(test_zero_noise_cannot_establish_absence_or_suppress_motion);
  RUN_TEST(test_display_peaks_require_local_support_and_reject_harmonics);
  RUN_TEST(test_wave_updates_between_decisions_and_clears_on_loss_or_reset);
  RUN_TEST(test_deferred_spectrum_publishes_exactly_once_before_the_next_bin);
  RUN_TEST(test_shared_pair_requires_confirmation_and_fresh_support_on_both_axes);
  RUN_TEST(test_compact_recovery_requires_three_agreements_and_never_anchors_itself);
  RUN_TEST(test_compact_anchor_expires_at_two_minutes_and_requires_a_current_fit);
  RUN_TEST(test_recovery_guard_survives_missing_projections_but_not_a_gap_or_motion);
  RUN_TEST(test_recovery_guard_preserves_originals_and_checks_continuity_and_octaves);
  RUN_TEST(test_spatial_pair_requires_current_independent_support_and_three_matching_updates);
  RUN_TEST(test_spatial_pair_reacquisition_expires_and_accepts_swapped_originals);
  RUN_TEST(test_spatial_ring_needs_a_quiet_minute_and_prefers_confirmed_spatial_rates);
  RUN_TEST(test_moving_primary_continuation_needs_both_anchors_and_expires);
  RUN_TEST(test_recovery_matches_python_fits_handoff_and_periodicity);
  RUN_TEST(test_c5_shared_pair_preserves_a_higher_primary);
  RUN_TEST(test_moving_primary_recovery_is_atomic_and_drops_late_results);
  RUN_TEST(test_c5_shared_pair_respects_motion_and_cancels_late_sweeps);
  RUN_TEST(test_deferred_decision_latches_motion_and_readiness_at_the_boundary);
  RUN_TEST(test_deferred_work_drains_on_overrun_and_cancels_on_link_change);
  RUN_TEST(test_wave_filters_the_selected_signal_before_display_scaling);
  RUN_TEST(test_alignment_across_primary_and_projected_wave_sources);
  return UNITY_END();
}

#if defined(ESP_PLATFORM)
extern "C" void app_main() { process(); }
#else
int main() { return process(); }
#endif

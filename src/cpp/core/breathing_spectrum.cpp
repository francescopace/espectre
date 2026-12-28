/*
 * ESPectre - Incremental two-frequency analysis of a 2 Hz projection
 *
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#include "breathing_spectrum.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace espectre::clocked_detail {
namespace {

// Evaluate the same 0.1 cycles/min grid as a 1,200-point zero-padded FFT.
// Centering an even window puts each sample half a slot from an integer
// coordinate. Only one quadrant of a 2,400-step sine table is needed.
constexpr int QUARTER = 600;
constexpr int SAMPLES = 120;
constexpr int SLICE = 8;

struct Rotation {
  double c = 1, s = 0;
  constexpr void advance(double cosine, double sine) {
    const double next = c * cosine - s * sine;
    s = s * cosine + c * sine;
    c = next;
  }
};

constexpr auto make_sine() {
  std::array<float, QUARTER + 1> table{};
  Rotation r;
  for (auto &value : table) {
    value = static_cast<float>(r.s);
    r.advance(0.9999965730559848, 0.0026179908874179934);  // 2 pi / 2400
  }
  return table;
}

constexpr auto make_window() {
  std::array<float, SAMPLES / 2> table{};
  Rotation r;
  for (int i = SAMPLES / 2 - 1; i >= 0; --i) {
    table[i] = static_cast<float>(0.5 * (1 - r.c));
    r.advance(0.9986064103215336, 0.05277534713046237);  // 2 pi / 119
  }
  return table;
}
constexpr auto SINE = make_sine();
constexpr auto HANN = make_window();

struct Harmonic {
  float c, s;
};

struct Oscillator {
  int phase, increment;
  explicit Oscillator(int k) : phase(k), increment(2 * k) {}
  Harmonic next() noexcept {
    const bool lower = phase >= 2 * QUARTER;
    int p = lower ? phase - 2 * QUARTER : phase;
    const bool left = p > QUARTER;
    if (left) p = 2 * QUARTER - p;
    const float c = SINE[QUARTER - p], s = SINE[p];
    phase += increment;
    if (phase >= 4 * QUARTER) phase -= 4 * QUARTER;
    return {left != lower ? -c : c, lower ? -s : s};
  }
};

float square(float x) noexcept { return x * x; }
float time_energy(int n) noexcept { return static_cast<float>(n * (n * n - 1) / 12); }

// Fold about the center. A constant only affects the even (cosine) channel,
// and a slope only affects the odd (sine) channel. Fit each half separately.
void detrend(const float *samples, int n, float *even, float *odd) noexcept {
  float sum = 0, slope = 0;
  const int m = n / 2;
  for (int i = 0; i < m; ++i) {
    const float left = samples[m - 1 - i] - samples[0];
    const float right = samples[m + i] - samples[0];
    even[i] = right + left;
    odd[i] = right - left;
    sum += even[i];
    slope += (i + 0.5f) * odd[i];
  }
  const float offset = sum / m;
  slope /= time_energy(n);
  for (int i = 0; i < m; ++i) {
    even[i] -= offset;
    odd[i] -= (2 * i + 1) * slope;
  }
}

// Removing the fitted mean/slope from both sinusoids leaves two orthogonal
// two-column least-squares problems. For each column, regress out the other
// column first. The resulting projections equal joint minus single power.
struct Regression {
  float x = 0, y = 0, xx = 0, yy = 0, xy = 0, sx = 0, sy = 0;

  void add(float a, float b, float weight, float value) noexcept {
    x += a * value;
    y += b * value;
    xx += a * a;
    yy += b * b;
    xy += a * b;
    sx += a * weight;
    sy += b * weight;
  }

  void accumulate(float inverse_energy, float *power) const noexcept {
    const float a = 2 * xx - sx * sx * inverse_energy;
    const float b = 2 * yy - sy * sy * inverse_energy;
    const float cross = 2 * xy - sx * sy * inverse_energy;
    const float determinant = a * b - cross * cross;
    if (!(determinant > 0)) return;
    power[0] += square(b * x - cross * y) / (b * determinant);
    power[1] += square(a * y - cross * x) / (a * determinant);
  }
};

void fit(const float *even, const float *odd, int n, int low, int high, float *power) noexcept {
  Oscillator a(low), b(high);
  Regression cosine, sine;
  float energy = 0;
  for (int i = 0; i < n / 2; ++i) {
    const auto p = a.next(), q = b.next();
    cosine.add(p.c, q.c, 1, even[i]);
    sine.add(p.s, q.s, i + 0.5f, odd[i]);
    energy += square(even[i]) + square(odd[i]);
  }
  power[0] = power[1] = 0;
  if (!(energy > 2e-24f)) return;
  cosine.accumulate(4.f / n, power);
  sine.accumulate(4.f / time_energy(n), power);
  power[0] *= 2 / energy;
  power[1] *= 2 / energy;
}

}  // namespace

void BreathingSpectrum::start(const float *samples) noexcept {
  samples_ = samples;
  cursor_ = FIRST - 1;
}

bool BreathingSpectrum::step(Spectrum &out) noexcept {
  if (cursor_ == FIRST - 1) {
    detrend(samples_, SAMPLES, even_, odd_);
    for (int i = 0; i < SAMPLES / 2; ++i) {
      even_[i] *= HANN[i];
      odd_[i] *= HANN[i];
    }
  }
  if (cursor_ <= LAST + 1) {
    const int end = std::min(cursor_ + SLICE, LAST + 2);
    for (; cursor_ < end; ++cursor_) {
      Oscillator osc(cursor_);
      // Shorter reduction chains reduce rounding near adjacent peak ties.
      float c0 = 0, c1 = 0, s0 = 0, s1 = 0;
      for (int i = 0; i < SAMPLES / 2; i += 2) {
        const auto a = osc.next(), b = osc.next();
        c0 += a.c * even_[i];
        c1 += b.c * even_[i + 1];
        s0 += a.s * odd_[i];
        s1 += b.s * odd_[i + 1];
      }
      power_[cursor_ - FIRST + 1] = square(c0 + c1) + square(s0 + s1);
    }
    return false;
  }

  // Select in descending power order before partitioning the work array.
  // A plateau contributes its first maximum. Ties retain the lower rate.
  int best[4]{};
  for (int i = 1; i <= LAST - FIRST + 1; ++i) {
    const float p = power_[i];
    if (!(p > power_[i - 1] && p >= power_[i + 1])) continue;
    int pos = 0;
    while (pos < 4 && best[pos] && power_[best[pos]] >= p) ++pos;
    if (pos == 4) continue;
    for (int j = 3; j > pos; --j) best[j] = best[j - 1];
    best[pos] = i;
  }
  float strengths[4];
  for (int i = 0; i < 4; ++i) strengths[i] = power_[best[i]];
  auto *middle = power_ + 1 + (LAST - FIRST + 1) / 2;
  std::nth_element(power_ + 1, middle, power_ + (LAST - FIRST + 2));
  const float lower = *std::max_element(power_ + 1, middle);
  const float floor = std::max((*middle + lower) * 0.5f, 1e-16f);
  out.count = 0;
  for (int i = 0; i < 4 && best[i] && strengths[i] > 3 * floor; ++i) {
    out.peaks[out.count++] = {(best[i] + FIRST - 1) / 10.f, 10 * std::log10(strengths[i] / floor)};
  }
  return true;
}

void BreathingSpectrum::start_fit(const float *samples, float low, float high) noexcept {
  samples_ = samples;
  low_ = static_cast<int>(10 * low + 0.5f);
  high_ = static_cast<int>(10 * high + 0.5f);
  cursor_ = 0;
}

bool BreathingSpectrum::step_fit(PairPower &out) noexcept {
  const int n = cursor_ == 0 ? SAMPLES : SAMPLES / 2;
  const int start_index = cursor_ == 2 ? SAMPLES / 2 : 0;
  detrend(samples_ + start_index, n, even_, odd_);
  float part[2];
  fit(even_, odd_, n, low_, high_, part);
  for (int i = 0; i < 2; ++i) {
    if (cursor_ == 0) out.full[i] = part[i];
    else if (cursor_ == 1) out.half[i] = part[i];
    else out.half[i] = std::min(out.half[i], part[i]);
  }
  return ++cursor_ == 3;
}

}  // namespace espectre::clocked_detail

/*
 * ESPectre - Incremental separation of two rates in the Clocked DCT signals
 *
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#include "breathing_spatial.h"

#include <algorithm>
#include <cmath>

namespace espectre::clocked_detail {
namespace {
using Vector = SpatialWork::Vector;
using Phasor = SpatialWork::Phasor;
using Fit = SpatialWork::Fit;
using Stage = SpatialWork::Stage;
using Rates = std::array<float, 2>;

// Half-cycle/minute spacing at 2 Hz, including neighbors for peak tests.
// Even and odd components share samples mirrored about the window center.
constexpr int BINS = 61, FIRST = 2, LAST = 58;
constexpr float DB4 = 2.5118864f, DB5 = 3.1622777f, DB6 = 3.9810717f, DB7 = 5.0118723f;
constexpr int PERIOD = 480;
constexpr float rate(int i) noexcept { return 7.f + .5f * i; }

struct Rotation {
  double c = 1, s = 0;
  constexpr void advance(double cosine, double sine) {
    const double next = c * cosine - s * sine;
    s = s * cosine + c * sine;
    c = next;
  }
};

constexpr auto make_sine() {
  std::array<float, PERIOD> table{};
  Rotation r;
  for (auto &value : table) {
    value = static_cast<float>(r.s);
    r.advance(0.999914327574007, 0.01308959557134444);  // 2 pi / 480
  }
  return table;
}

constexpr auto make_window() {
  std::array<float, 60> table{};
  Rotation r;
  for (int i = 59; i >= 0; --i) {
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
  explicit Oscillator(int i) : phase(14 + i), increment(2 * phase) {}
  Harmonic next() noexcept {
    const int c = phase < 360 ? phase + 120 : phase - 360;
    const int s = phase;
    phase += increment;
    if (phase >= PERIOD) phase -= PERIOD;
    return {SINE[c], SINE[s]};
  }
};

float dot(const Vector &a, const Vector &b) noexcept {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
float power(const Phasor &v) noexcept { return dot(v.real, v.real) + dot(v.imag, v.imag); }

Rates pair(float a, float b) noexcept { return {std::min(a, b), std::max(a, b)}; }
bool matches(const Rates &a, const Rates &b) noexcept {
  return std::abs(a[0] - b[0]) <= RATE_TOLERANCE && std::abs(a[1] - b[1]) <= RATE_TOLERANCE;
}
bool separated(float a, float b) noexcept {
  const auto p = pair(a, b);
  if (p[1] - p[0] < 4.f - 1.e-5f) return false;
  for (int k = 2; k <= 4; ++k)
    if (std::abs(p[1] - k * p[0]) < 2.f - 1.e-5f) return false;
  return true;
}

float time_energy(int n) noexcept { return static_cast<float>(n * (n * n - 1) / 12); }

void detrend(SpatialWork &w, int axis) noexcept {
  const float offset = w.samples[0][axis];
  float sum = 0, slope = 0;
  for (int j = 0; j < 120; ++j) {
    const float y = w.samples[j][axis] - offset;
    sum += y;
    slope += (j - 59.5f) * y;
  }
  sum /= 120.f;
  slope /= time_energy(120);
  for (int j = 0; j < 120; ++j)
    w.samples[j][axis] = (w.samples[j][axis] - offset) - sum - (j - 59.5f) * slope;
}

Phasor spectrum(const SpatialWork &w, int index) noexcept {
  Oscillator osc(index);
  Phasor result{};
  for (int i = 0; i < 60; ++i) {
    const auto h = osc.next();
    const float c = h.c * HANN[i], s = h.s * HANN[i];
    for (int k = 0; k < 3; ++k) {
      const float l = w.samples[59 - i][k], r = w.samples[60 + i][k];
      result.real[k] += c * (r + l);
      result.imag[k] += s * (r - l);
    }
  }
  return result;
}

bool peak(const float *p, int i) noexcept { return p[i] >= p[i - 1] && p[i] > p[i + 1]; }
float floor_power(SpatialWork &w, const float *p) noexcept {
  std::copy_n(p + FIRST, LAST - FIRST + 1, w.median);
  auto *middle = w.median + (LAST - FIRST) / 2;
  std::nth_element(w.median, middle, w.median + (LAST - FIRST + 1));
  return std::max(*middle, 1.e-16f);
}

// The dominant real axis is the leading eigenvector of the two quadratures'
// Gram matrix, mapped back into the three DCT coordinates.
bool project(SpatialWork &w) noexcept {
  int first = -1;
  for (int i = FIRST; i <= LAST; ++i) {
    if (std::abs(rate(i) - w.primary) > RATE_TOLERANCE || !peak(w.power, i)) continue;
    if (first < 0 || w.power[i] > w.power[first]) first = i;
  }
  if (first < 0 || w.power[first] < DB5 * floor_power(w, w.power)) return false;
  w.first = first;
  const auto f = spectrum(w, first);
  const float diff = dot(f.real, f.real) - dot(f.imag, f.imag);
  const float cross = 2 * dot(f.real, f.imag);
  const float strong = std::abs(diff) + std::sqrt(diff * diff + cross * cross);
  const auto &major = diff > 0 ? f.real : f.imag;
  const auto &minor = diff > 0 ? f.imag : f.real;
  const float weight = strong > 0 ? cross / strong : 0;
  for (int k = 0; k < 3; ++k) w.axis[k] = major[k] + weight * minor[k];
  const float norm = std::sqrt(dot(w.axis, w.axis));
  if (!(norm > 0)) return false;
  const float inverse = 1.f / norm;
  for (int k = 0; k < 3; ++k) w.axis[k] *= inverse;
  for (int i = 0; i < 120; ++i) {
    const auto &y = w.samples[i];
    w.projected[i] = y[0] * w.axis[0] + y[1] * w.axis[1] + y[2] * w.axis[2];
  }
  return true;
}

// Orthogonal projection commutes with the windowed transform. One scalar
// spectrum suffices to subtract the primary's contribution at every bin.
float residual(const SpatialWork &w, int index) noexcept {
  Oscillator osc(index);
  float c = 0, s = 0;
  for (int i = 0; i < 60; ++i) {
    const auto h = osc.next();
    const float l = w.projected[59 - i], r = w.projected[60 + i];
    c += h.c * HANN[i] * (r + l);
    s += h.s * HANN[i] * (r - l);
  }
  return std::max(0.f, w.power[index] - (c * c + s * s));
}

void select(SpatialWork &w) noexcept {
  int choices[8]{}, count = 0;
  const float base = floor_power(w, w.power), rest = floor_power(w, w.residual);
  for (const float *p : {w.power, w.residual}) {
    int best[5]{};
    for (int j = FIRST; j <= LAST; ++j) {
      if (!peak(p, j)) continue;
      int k = 0;
      while (k < 5 && best[k] && p[best[k]] >= p[j]) ++k;
      if (k == 5) continue;
      for (int i = 4; i > k; --i) best[i] = best[i - 1];
      best[k] = j;
    }
    for (int j : best) {
      if (!j || count == 8 || p[j] < DB4 * (p == w.power ? base : rest)) break;
      if (!separated(rate(j), w.primary) || !separated(rate(j), rate(w.first))) continue;
      bool near = false;
      for (int i = 0; i < count; ++i)
        if (std::abs(choices[i] - j) <= 1) near = true;
      if (!near) choices[count++] = j;
    }
  }
  for (int k = 0; k < count && w.count < 2; ++k) {
    const int j = choices[k];
    if (w.power[j] < DB5 * base || w.residual[j] < DB4 * rest || w.residual[j] < .18f * w.power[j]) continue;
    const bool cold = w.power[w.first] >= DB7 * base && w.power[j] >= DB7 * base &&
                      w.residual[j] >= DB6 * rest && w.residual[j] >= .25f * w.power[j];
    w.candidates[w.count++] = {j, 0, true, cold};
  }
}

// Centering each fitted window decouples the two cosines from the two
// sines. Eliminate the constant and slope from these systems separately.
using Component = SpatialWork::Component;

void add(Component &v, float a, float b, float weight, const Vector &samples) noexcept {
  v.x += a * weight;
  v.y += b * weight;
  v.xx += a * a;
  v.xy += a * b;
  v.yy += b * b;
  for (int k = 0; k < 3; ++k) {
    v.trend[k] += weight * samples[k];
    v.first[k] += a * samples[k];
    v.second[k] += b * samples[k];
  }
}

float without_axis(const Vector &v, const Vector &axis) noexcept {
  const float p = dot(v, axis);
  return std::max(0.f, dot(v, v) - p * p);
}

void solve(SpatialWork &w, const Component &v, float scale, Fit &fit, bool cosine) noexcept {
  const float xx = 2 * v.xx - 4 * scale * v.x * v.x;
  const float yy = 2 * v.yy - 4 * scale * v.y * v.y;
  const float xy = 2 * v.xy - 4 * scale * v.x * v.y;
  const float determinant = xx * yy - xy * xy;
  if (!(determinant > 0)) return;
  auto &a = cosine ? fit.first.real : fit.first.imag;
  auto &b = cosine ? fit.second.real : fit.second.imag;
  const float inverse = 1.f / determinant;
  for (int k = 0; k < 3; ++k) {
    const float x = v.first[k] - (2 * scale * v.x) * v.trend[k];
    const float y = v.second[k] - (2 * scale * v.y) * v.trend[k];
    a[k] = (yy * x - xy * y) * inverse;
    b[k] = (xx * y - xy * x) * inverse;
  }
  // With the other frequency regressed out, the squared length of each
  // design column is the determinant divided by the other diagonal.
  const float unique = determinant / xx;
  fit.primary += dot(a, a) * (determinant / yy);
  fit.secondary += dot(b, b) * unique;
  fit.residual += without_axis(b, w.axis) * unique;
  w.energy -= dot(v.trend, v.trend) * scale;
  w.remaining -= without_axis(v.trend, w.axis) * scale;
}

bool fit_window(SpatialWork &w, int start, int n, Fit &out) noexcept {
  if (!w.cursor) {
    w.even = w.odd = {};
    w.energy = w.remaining = 0;
  }
  Oscillator a(w.first), b(w.candidates[w.current].index);
  a.phase = (a.phase + w.cursor * a.increment) % PERIOD;
  b.phase = (b.phase + w.cursor * b.increment) % PERIOD;
  const int end = std::min(n / 2, w.cursor + 15);
  for (int i = w.cursor; i < end; ++i) {
    const int left = start + n / 2 - 1 - i, right = start + n / 2 + i;
    const auto p = a.next(), q = b.next();
    Vector even, odd;
    for (int k = 0; k < 3; ++k) {
      even[k] = w.samples[right][k] + w.samples[left][k];
      odd[k] = w.samples[right][k] - w.samples[left][k];
    }
    add(w.even, p.c, q.c, 1, even);
    add(w.odd, p.s, q.s, i + .5f, odd);
    const float energy = .5f * (dot(even, even) + dot(odd, odd));
    w.energy += energy;
    w.remaining += energy - (w.projected[left] * w.projected[left] + w.projected[right] * w.projected[right]);
  }
  w.cursor = end;
  if (end < n / 2) return false;
  w.cursor = 0;
  out = {};
  solve(w, w.even, 1.f / n, out, true);
  solve(w, w.odd, 1.f / time_energy(n), out, false);
  const float scale = 1.f / std::max(w.energy, 1.e-18f);
  out.primary *= scale;
  out.secondary *= scale;
  out.residual /= std::max(w.remaining, 1.e-18f);
  return true;
}

// The fitted sine and cosine coefficients form a complex response in each
// DCT coordinate. Compare the halves up to any common phase rotation.
float coherence(const Phasor &a, const Phasor &b) noexcept {
  const float re = dot(a.real, b.real) + dot(a.imag, b.imag);
  const float im = dot(a.real, b.imag) - dot(a.imag, b.real);
  return std::min(1.f, std::sqrt((re * re + im * im) / std::max(1.e-36f, power(a) * power(b))));
}

void remove_axis(Phasor &v, const Vector &axis) noexcept {
  const float x = dot(v.real, axis), y = dot(v.imag, axis);
  for (int k = 0; k < 3; ++k) {
    v.real[k] -= x * axis[k];
    v.imag[k] -= y * axis[k];
  }
}

void qualify(SpatialWork &w, Fit &right) noexcept {
  const auto &full = w.full;
  auto &left = w.left;
  const float ha = std::min(left.primary, right.primary);
  const float hb = std::min(left.secondary, right.secondary);
  const float hr = std::min(left.residual, right.residual);
  const float ca = coherence(left.first, right.first);
  const float cb = coherence(left.second, right.second);
  remove_axis(left.second, w.axis);
  remove_axis(right.second, w.axis);
  const float cr = coherence(left.second, right.second);
  auto &candidate = w.candidates[w.current];
  candidate.rank = std::min(full.secondary, hb) * cb * cr;
  candidate.warm = full.primary >= .065f && full.secondary >= .03f && ha >= .04f && hb >= .025f &&
                   full.residual >= .035f && hr >= .025f && ca >= .65f && cb >= .55f && cr >= .45f;
  candidate.cold = candidate.cold && full.primary >= .10f && full.secondary >= .05f && ha >= .06f &&
                   hb >= .04f && full.residual >= .06f && hr >= .045f && ca >= .75f && cb >= .70f && cr >= .65f;
}
}  // namespace

void BreathingSpatial::reset() noexcept { *this = {}; }

void BreathingSpatial::observe(float primary, float original_secondary) noexcept {
  secondary_ = original_secondary;
  hits_ = 0;
  if (original_secondary > 0) {
    age_ = 0;
    anchor_ = pair(primary, original_secondary);
  } else if (age_ < 4) {
    ++age_;
  }
}

bool BreathingSpatial::begin(SpatialWork &w, float primary) noexcept {
  w.stage = Stage::Done;
  if (!(primary > 0)) {
    observe(0, 0);
    return false;
  }
  w.cursor = w.current = w.count = 0;
  w.primary = primary;
  w.stage = Stage::Center;
  secondary_ = 0;
  return true;
}

void BreathingSpatial::publish(const SpatialWork &w) noexcept {
  const SpatialWork::Candidate *warm = nullptr, *cold = nullptr;
  for (int j = 0; j < w.count; ++j) {
    const auto &candidate = w.candidates[j];
    if (candidate.warm && age_ < 3 && matches(pair(w.primary, rate(candidate.index)), anchor_) &&
        (!warm || candidate.rank > warm->rank)) warm = &candidate;
    if (candidate.cold && (!cold || candidate.rank > cold->rank)) cold = &candidate;
  }
  if (warm) {
    observe(w.primary, rate(warm->index));
  } else if (cold) {
    const float second = rate(cold->index);
    const auto next = pair(w.primary, second);
    hits_ = hits_ && matches(seed_, next) ? hits_ + 1 : 1;
    seed_ = next;
    if (hits_ >= 3) observe(w.primary, second);
    else if (age_ < 4) ++age_;
  } else {
    observe(w.primary, 0);
  }
}

bool BreathingSpatial::step(SpatialWork &w) noexcept {
  switch (w.stage) {
    case Stage::Center:
      detrend(w, w.cursor++);
      if (w.cursor == 3) {
        w.cursor = 0;
        w.stage = Stage::Scan;
      }
      return false;
    case Stage::Scan: {
      const int end = std::min(BINS, w.cursor + 2);
      for (; w.cursor < end; ++w.cursor) w.power[w.cursor] = power(spectrum(w, w.cursor));
      if (end == BINS) w.stage = Stage::Axis;
      return false;
    }
    case Stage::Axis:
      if (!project(w)) break;
      w.cursor = 0;
      w.stage = Stage::Residual;
      return false;
    case Stage::Residual: {
      const int end = std::min(BINS, w.cursor + 5);
      for (; w.cursor < end; ++w.cursor) w.residual[w.cursor] = residual(w, w.cursor);
      if (end == BINS) w.stage = Stage::Select;
      return false;
    }
    case Stage::Select:
      select(w);
      if (!w.count) break;
      w.cursor = 0;
      w.stage = Stage::Full;
      return false;
    case Stage::Full:
      if (fit_window(w, 0, 120, w.full)) w.stage = Stage::Left;
      return false;
    case Stage::Left:
      if (fit_window(w, 0, 60, w.left)) w.stage = Stage::Right;
      return false;
    case Stage::Right: {
      Fit right;
      if (!fit_window(w, 60, 60, right)) return false;
      qualify(w, right);
      if (++w.current == w.count) break;
      w.stage = Stage::Full;
      return false;
    }
    case Stage::Done:
      return true;
  }
  publish(w);
  w.stage = Stage::Done;
  return true;
}

void Vht20Breathing::reset() noexcept {
  used_ = pos_ = quiet_ = 0;
  spatial_.reset();
  previous_ = {};
}

void Vht20Breathing::before_ingest(const State &state) noexcept {
  if (state.used < 110) return;
  std::copy_n(state.aux[state.aux_pos], 3, older_[pos_]);
  if (++pos_ == 10) pos_ = 0;
  if (used_ < 10) ++used_;
}

bool Vht20Breathing::begin(const State &state, SpatialWork &work, const Tick &tick) noexcept {
  if (quiet_ < 12) ++quiet_;
  const float primary = tick.rates[0];
  if (quiet_ < 12 || used_ < 10 || state.used < 110 || !primary || tick.rates[1]) {
    spatial_.observe(primary, tick.rates[1]);
    return false;
  }
  unsigned pos = pos_;
  for (int i = 0; i < 10; ++i) {
    std::copy_n(older_[pos], 3, work.samples[i]);
    if (++pos == 10) pos = 0;
  }
  pos = state.aux_pos;
  for (int i = 10; i < 120; ++i) {
    std::copy_n(state.aux[pos], 3, work.samples[i]);
    if (++pos == 110) pos = 0;
  }
  return spatial_.begin(work, primary);
}

void Vht20Breathing::finish(Tick &tick, BreathingTracker &tracker) noexcept {
  const float primary = tick.rates[0], original = tick.rates[1];
  const float compact = tracker.recover(primary, original);
  const float spatial = spatial_.secondary();
  float merged = compact ? compact : spatial;
  if (!original && compact && spatial && std::abs(compact - spatial) > RATE_TOLERANCE) merged = 0;

  // A compact-only recovery needs agreement with the previous *proposal*.
  // Never feed additions back into the original tracker or motion filter.
  const auto current = pair(primary, merged);
  // Spatial estimates already passed their own confirmation. Disagreement
  // invalidates the proposal for the next tick, not this spatial estimate.
  const float confirmed = spatial ? spatial : (previous_[0] && matches(current, previous_) ? merged : 0);
  previous_ = merged ? current : Rates{};
  tick.rates[1] = tracker.guard(primary, original ? original : confirmed);
}

}  // namespace espectre::clocked_detail

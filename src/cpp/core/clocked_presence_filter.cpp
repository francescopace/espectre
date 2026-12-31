/*
 * ESPectre - Internal B/BOTH spectral filter and five-second clock
 *
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#include "clocked_presence_filter.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>

namespace espectre::clocked_detail {
namespace {
using std::max;
using std::min;

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

// Generate the grids from tools/lib/clocked_presence.py::_tables at compile
// time. A quarter sine wave suffices for both coordinates of every harmonic.
// The polynomial only sees [0, pi/2]. Keep double precision until storage.
constexpr double sine(double x) {
  double term = x, result = x;
  for (int k = 2; k <= 20; k += 2) {
    term *= -x * x / (k * (k + 1));
    result += term;
  }
  return result;
}

constexpr double PI = 3.14159265358979323846;

template <typename T, int Q>
constexpr auto make_sine_table() {
  std::array<T, Q + 1> table{};
  for (int i = 0; i <= Q; ++i) table[i] = static_cast<T>(sine(PI * i / (2 * Q)));
  return table;
}

constexpr auto make_hann() {
  std::array<float, 60> hann{};
  for (int i = 0; i < 30; ++i) {
    const double s = sine(PI * i / 59);
    hann[i] = hann[59 - i] = static_cast<float>(s * s);
  }
  return hann;
}
constexpr auto HANN = make_hann();

template <typename T>
struct Harmonic {
  T c, s;
};

template <typename T>
constexpr Harmonic<T> sample(const T *table, int q, int phase) {
  const bool lower = phase >= 2 * q;
  if (lower) phase -= 2 * q;
  const bool left = phase > q;
  if (left) phase = 2 * q - phase;
  return {left != lower ? -table[q - phase] : table[q - phase], lower ? -table[phase] : table[phase]};
}

// First three nonconstant DCT-II modes over the active tones. Store one
// half of each mode and exploit even/odd symmetry in the packet frontend.
constexpr CosineBasis make_amplitude_basis() {
  constexpr auto table = make_sine_table<double, 56>();
  constexpr double scale = 0.18898223650461361;  // sqrt(2/56)
  CosineBasis basis{};
  for (int j = 0; j < 28; ++j) {
    for (int k = 1; k <= 3; ++k) {
      const auto h = sample(table.data(), 56, (2 * j + 1) * k);
      basis[j][k - 1] = static_cast<float>(scale * h.c);
    }
  }
  return basis;
}

// The search frequencies span 8..36 cycles/min in K equal intervals.
// For t = i + 1/2, phase / (2*pi) = (8*K + 28*k)*(2*i+1)/(240*K).
// Reduce the common factor to store just 120, 990, or 1545 steps per quadrant.
template <int N>
struct Grid {
  static constexpr int K = (28 * N * 2 + 59) / 60;
  static constexpr int FACTOR = std::gcd(8 * K, 28);
  static constexpr int Q = 60 * K / FACTOR;
  static constexpr auto TABLE = make_sine_table<float, Q>();
  static constexpr int start(int k) { return (8 * K + 28 * k) / FACTOR; }
};

struct Oscillator {
  const float *table;
  int q, phase, step;

  Harmonic<float> next() noexcept {
    const auto h = sample(table, q, phase);
    phase += step;
    if (phase >= 4 * q) phase -= 4 * q;
    return h;
  }
};

template <int N>
Oscillator wave(int k) noexcept {
  using G = Grid<N>;
  const int initial = G::start(k);
  return {G::TABLE.data(), G::Q, initial, initial * 2};
}

constexpr double time_energy(int n) { return n * (n * n - 1) / 12.; }

// Least-squares normalization after removing the constant and linear trends.
// Symmetry cancels the cosine slope and sine mean on every even-length grid.
struct LineFit {
  float inv_cos, inv_sin, frequency;
};

template <int N>
constexpr auto line_fits() {
  using G = Grid<N>;
  constexpr auto table = make_sine_table<double, G::Q>();
  std::array<LineFit, G::K + 1> fits{};
  for (int k = 0; k <= G::K; ++k) {
    double cc = 0, ss = 0, c = 0, st = 0;
    for (int i = 0; i < N / 2; ++i) {
      const auto h = sample(table.data(), G::Q, (G::start(k) * (2 * i + 1)) % (4 * G::Q));
      cc += h.c * h.c;
      ss += h.s * h.s;
      c += h.c;
      st += h.s * (i + .5);
    }
    fits[k] = {static_cast<float>(1 / (2 * cc - 4 * c * c / N)),
               static_cast<float>(1 / (2 * ss - 4 * st * st / time_energy(N))),
               static_cast<float>(8. + 28. * k / G::K)};
  }
  return fits;
}
constexpr auto SHORT_FITS = line_fits<70>();
constexpr auto LONG_FITS = line_fits<110>();

// The four probability cuts and projected noise floor are frozen scalars
// from _tables(), rounded once to binary32. No exp/log in the detector.
struct Limits {
  float amplitude, phase, pair, joint;
};
constexpr Limits SHORT_LIMITS{.25937203f, .08678119f, .59734225f, .68444073f};
constexpr Limits LONG_LIMITS{.17736983f, .05495549f, .712933f, .7826861f};
constexpr float NOISE_FLOOR = 15.440293f;

inline float sq(float x) noexcept { return x * x; }

float dot(const float *x, const float *y, int n) noexcept {
  float v = 0;
  for (int i = 0; i < n; ++i) v += x[i] * y[i];
  return v;
}

float sum(const float *x, int n) noexcept {
  float v = 0;
  for (int i = 0; i < n; ++i) v += x[i];
  return v;
}

float norm(const float *x, int n) noexcept { return dot(x, x, n); }
}  // namespace

void center(float *x, int n) noexcept {
  const float origin = x[0];
  for (int i = 0; i < n; ++i) x[i] -= origin;
  const float mean = sum(x, n) / n;
  for (int i = 0; i < n; ++i) x[i] -= mean;
  if (n == 10) return;

  constexpr float INV_40 = 1 / time_energy(40);
  constexpr float INV_60 = 1 / time_energy(60);
  constexpr float INV_70 = 1 / time_energy(70);
  constexpr float INV_110 = 1 / time_energy(110);
  const float inv = n == 60 ? INV_60 : n == 70 ? INV_70 : n == 40 ? INV_40 : INV_110;
  const float mid = (n - 1) * .5f;
  float slope = 0;
  for (int i = 0; i < n; ++i) slope += x[i] * (i - mid);
  slope *= inv;
  for (int i = 0; i < n; ++i) x[i] -= (i - mid) * slope;
}

namespace {
bool separated(float lo, float hi, float resolution) noexcept {
  if (hi - lo <= 2 * resolution) return false;
  for (int m = 2; m <= 4; ++m)
    if (std::abs(hi - m * lo) <= (1 + m) * resolution * .5f) return false;
  return true;
}

// Fit a parabola to the three Hann amplitudes. The half-bin interpolation
// factor cancels the 2 cycles/min spacing of the 30-second DFT.
float refined_peak(const float *power, int k) noexcept {
  const float left = std::sqrt(power[k - 1]), peak = std::sqrt(power[k]), right = std::sqrt(power[k + 1]);
  const float curvature = 2 * peak - left - right;
  const float offset = curvature > 0 ? (right - left) / curvature : 0;
  return std::clamp(2.f * k + std::clamp(offset, -1.f, 1.f), 8.f, 36.f);
}

bool harmonic_rates(float low, float high) noexcept {
  for (int m = 2; m <= 4; ++m)
    if (std::abs(high - m * low) <= 2.f) return true;
  return false;
}

// The display uses the same Hann powers as the spatial test, with adjacent
// bins on both ends to reject peaks that are merely out-of-band tails.
void select_rates(const float *power, float total, Tick &out, bool refine) noexcept {
  if (!std::isfinite(total) || total <= 1e-15f) return;
  const auto peak = [&](int k, bool secondary = false) {
    const float core = secondary ? .14f : .22f;
    const float near = secondary ? .25f : .35f;
    return power[k] > power[k - 1] && power[k] >= power[k + 1] && power[k] >= core * total &&
           power[k - 1] + power[k] + power[k + 1] >= near * total;
  };
  int first = 0, second = 0;
  for (int k = 4; k <= 18; ++k)
    if ((!first || power[k] > power[first]) && peak(k)) first = k;
  if (!first) return;
  for (int k = 4; k <= 18; ++k) {
    if (std::abs(k - first) < 3 || !peak(k, true)) continue;
    // Prefer a credible fundamental over its stronger harmonic.
    if (harmonic_rates(2.f * min(first, k), 2.f * max(first, k))) {
      if (k < first && peak(k)) {
        first = k;
        second = 0;
        break;
      }
      continue;
    }
    if (!second || power[k] > power[second]) second = k;
  }
  out.spatial_cpm = static_cast<U8>(2 * first);
  out.rates[0] = refine ? refined_peak(power, first) : out.spatial_cpm;
  out.rates[1] = 2.f * second;
}

// Two causal Butterworth sections at 2 Hz. Replay only the current source
// over the trailing 30 s so a change of direction cannot mix filter states.
float bandpass(const float *values) noexcept {
  float a = 0, b = 0, c = 0, d = 0, y = 0;
  for (int i = 0; i < 60; ++i) {
    const float x = .262874029586f * values[i];
    const float u = x + a;
    a = 2.f * x - .264813817360f * u + b;
    b = x - .291667102623f * u;
    y = u + c;
    c = -2.f * u + 1.426628594749f * y + d;
    d = u - .597384284307f * y;
  }
  return y;
}
}  // namespace

constexpr CosineBasis AMPLITUDE_BASIS = make_amplitude_basis();

void State::clear() noexcept {
  // The write cursors and valid lengths prevent stale reads on the next epoch.
  aux_pos = short_pos = used = group_bins = hits = 0;
  rate_previous = rate_older = displayed_primary = 0;
  memory = Memory{};
  projection = {};
  previous = {};
  inverted = false;
  m2 = noise = 0;
  std::fill_n(profile, 12, 0.f);
}

bool State::ingest(const Bin &bin) noexcept {
  const auto x = bin.signal, y = bin.noise;
  if (!bin.valid) return false;
  for (int i = 0; i < 17; ++i)
    if (!(x[i] >= (i < 12 ? 0.f : -64.f) && x[i] <= 64.f && y[i] >= -64.f && y[i] <= 64.f)) return false;
  if (std::abs(sum(x, 12) - 1) > 2e-5f) return false;
  for (int i = 0; i < 5; ++i) aux[aux_pos][i] = x[i + 12];
  aux[aux_pos][5] = y[15];
  aux[aux_pos][6] = y[16];
  for (int i = 0; i < 3; ++i) short_ring[short_pos][i] = y[12 + i];

  // Low and high thirds, then the three orthogonal quarter contrasts.
  static constexpr float CONTRAST[4][3] = {
      {.5f, .5f, .5f}, {.5f, -.5f, -.5f}, {-.5f, -.5f, .5f}, {-.5f, .5f, -.5f}};
  for (int j = 0; j < 5; ++j) {
    float px = 0, py = 0;
    for (int i = 0; i < 12; ++i) {
      const float c = j == 0 ? float(i < 4) : j == 1 ? float(i >= 8) : CONTRAST[i / 3][j - 2];
      px += x[i] * c;
      py += y[i] * c;
    }
    short_ring[short_pos][3 + j] = px;
    short_ring[short_pos][8 + j] = py;
  }
  if (++aux_pos == 110) aux_pos = 0;
  if (++short_pos == 60) short_pos = 0;
  if (used < 110) ++used;

  // Welford updates for the current five-second group only.
  ++group_bins;
  float update = 0;
  for (int i = 0; i < 12; ++i) {
    const float d = x[i] - profile[i];
    profile[i] += d / group_bins;
    update += d * (x[i] - profile[i]);
  }
  m2 += update;
  noise += norm(y, 12);
  return true;
}

// Build the signal views and rotate the closure into its local quadrature.
// Only the two shorter windows require the three amplitude noise channels.
void State::views(int n, Scratch &w) const noexcept {
  const int first = (aux_pos + 110 - n) % 110;
  int pos = first;
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < 4; ++j) w.col[j][i] = aux[pos][j];
    w.phase_noise[i] = aux[pos][4];
    if (++pos == 110) pos = 0;
  }
  const float re = sum(w.col[3], n) / n, im = sum(w.phase_noise, n) / n;
  pos = first;
  for (int i = 0; i < n; ++i) {
    w.col[3][i] = w.phase_noise[i] * re - w.col[3][i] * im;
    w.phase_noise[i] = aux[pos][6] * re - aux[pos][5] * im;
    if (++pos == 110) pos = 0;
  }
  for (auto &col : w.col) center(col, n);
  center(w.phase_noise, n);
  if (n <= 60) {
    pos = (short_pos + 60 - n) % 60;
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < 3; ++j) w.noise[j][i] = short_ring[pos][j];
      if (++pos == 60) pos = 0;
    }
    for (auto &col : w.noise) center(col, n);
  }
}

// Primary low/high shares and one adaptive spatial contrast. Estimate the
// latter with two power iterations on the regularized signal/noise pair.
void State::prepare_spatial(Scratch &w, Tick &out) const noexcept {
  w.spatial = {};
  w.cursor = 3;
  auto &axis = w.spatial.axis;
  // Use two columns for primary noise first, then reuse them for the signal.
  // The other six hold the three adaptive contrasts and their noise.
  float *const x[] = {w.col[0], w.col[1], w.col[2], w.col[3], w.phase_noise, w.noise[0], w.noise[1], w.noise[2]};
  int pos = short_pos;
  for (int i = 0; i < 60; ++i) {
    const auto &row = short_ring[pos];
    x[0][i] = row[8];
    x[1][i] = row[9];
    for (int j = 0; j < 3; ++j) {
      x[2 + j][i] = row[5 + j];
      x[5 + j][i] = row[10 + j];
    }
    if (++pos == 60) pos = 0;
  }
  for (auto &col : x) center(col, 60);
  const float pn = w.spatial.primary_noise = norm(x[0], 60) + norm(x[1], 60);
  float s[3][3], n[3][3];
  for (int j = 0; j < 3; ++j)
    for (int k = 0; k < 3; ++k) {
      s[j][k] = dot(x[j + 2], x[k + 2], 60);
      n[j][k] = dot(x[j + 5], x[k + 5], 60);
    }
  const float ns = n[0][0] + n[1][1] + n[2][2], ss = s[0][0] + s[1][1] + s[2][2];
  if (ns > 1e-24f && ss > 1e-24f) {
    int best = 0;
    for (int j = 0; j < 3; ++j) {
      for (int k = 0; k < 3; ++k) {
        n[j][k] /= ns;
        s[j][k] /= ss;
      }
      n[j][j] += .25f;
      if (s[j][j] / n[j][j] > s[best][best] / n[best][best]) best = j;
    }
    axis[best] = 1;
    const float p = n[0][0], q = n[0][1], r = n[0][2], u = n[1][1], v = n[1][2], z = n[2][2];
    const float adj[3][3] = {{u * z - v * v, r * v - q * z, q * v - r * u},
                             {r * v - q * z, p * z - r * r, q * r - p * v},
                             {q * v - r * u, q * r - p * v, p * u - q * q}};
    for (int step = 0; step < 2; ++step) {
      float t[3], vec[3], top = 0;
      for (int j = 0; j < 3; ++j) t[j] = dot(s[j], axis.data(), 3);
      for (int j = 0; j < 3; ++j) {
        vec[j] = dot(adj[j], t, 3);
        top = max(top, std::abs(vec[j]));
      }
      if (top > 0)
        for (int j = 0; j < 3; ++j) axis[j] = vec[j] / top;
    }
  }
  // The projections overwrite channels whose columns have just been consumed.
  for (int i = 0; i < 60; ++i) {
    x[2][i] = x[2][i] * axis[0] + x[3][i] * axis[1] + x[4][i] * axis[2];
    x[5][i] = x[5][i] * axis[0] + x[6][i] * axis[1] + x[7][i] * axis[2];
    x[0][i] = short_ring[pos][3];
    x[1][i] = short_ring[pos][4];
    if (++pos == 60) pos = 0;
  }
  center(x[0], 60);
  center(x[1], 60);
  const float an = w.spatial.adaptive_noise = norm(x[5], 60);
  out.f.p_ratio = pn > 1e-24f ? (norm(x[0], 60) + norm(x[1], 60)) / pn : 0;
  w.spatial.ratio = an > 1e-24f ? norm(x[2], 60) / an : 0;
  for (int j = 0; j < 3; ++j) {
    for (int i = 0; i < 60; ++i) x[j][i] *= HANN[i];
    w.total[j] = (60 * norm(x[j], 60) - sq(sum(x[j], 60))) * .5f;
  }
}

bool State::scan_spatial(Scratch &w, Tick &out, bool refine) noexcept {
  // The two flanking DFT bins are only used to measure local peak support.
  // Center time on -29.5..29.5 bins. Reuse the consumed columns for both
  // spectra and the sinusoidal basis. Index by DFT bin (2 cycles/min).
  float *primary = w.col[3], *adaptive = w.phase_noise;
  auto &band = w.spatial.band;
  using G = Grid<60>;
  constexpr int END = 20;
  const int end = min(END, w.cursor + 4);
  for (int k = w.cursor; k < end; ++k) {
    constexpr int PERIOD = 4 * G::Q;
    const int step = PERIOD / 60 * k;
    Oscillator osc{G::TABLE.data(), G::Q, PERIOD - (59 * step / 2) % PERIOD, step};
    for (int i = 0; i < 60; ++i) {
      const auto h = osc.next();
      w.noise[1][i] = h.c;
      w.noise[2][i] = h.s;
    }
    float power[3];
    for (int j = 0; j < 3; ++j) {
      power[j] = sq(dot(w.noise[1], w.col[j], 60)) + sq(dot(w.noise[2], w.col[j], 60));
      if (k >= 4 && k <= 18) band[j] += power[j];
    }
    primary[k] = power[0] + power[1];
    adaptive[k] = power[2];
  }
  w.cursor = end;
  if (end < END) return false;
  const auto &total = w.total;
  const auto &axis = w.spatial.axis;
  const float pn = w.spatial.primary_noise, an = w.spatial.adaptive_noise, a_ratio = w.spatial.ratio;
  auto &f = out.f;
  int peak = 4;
  for (int k = 5; k <= 18; ++k)
    if (adaptive[k] > adaptive[peak]) peak = k;
  const float combined = total[0] + total[1];
  f.p_band = (band[0] + band[1]) / max(combined, 1e-24f);
  const float d = max(total[2], 1e-24f);
  const float support = (adaptive[peak - 1] + adaptive[peak] + adaptive[peak + 1]) / d;
  out.e.adaptive = a_ratio > 2 && band[2] / d > 2.f / 3 && adaptive[peak] / d >= .22f && support >= .35f;

  // The display noise floor is deliberately stricter than the numerical
  // floor above. It must not change any B/BOTH evidence or confirmation vote.
  projection = {};
  out.power_known = pn > 1e-15f && std::isfinite(pn) && std::isfinite(f.p_ratio);
  out.score = out.power_known ? f.p_ratio : 0;
  if (out.score > 2 && (out.score > 8 || (combined > 1e-15f && f.p_band > 2.f / 3))) {
    select_rates(primary, combined, out, refine);
  } else if (out.e.adaptive && an > 1e-15f && std::isfinite(an) && std::isfinite(a_ratio) &&
             total[2] > 1e-15f) {
    projection = axis;
    out.power_known = true;
    out.score = a_ratio;
    select_rates(adaptive, total[2], out, refine);
  }
  return true;
}

// Scan a detrended sinusoidal fit. Retain the winning frequency per
// amplitude mode and its matched phase fit, never the full frequency bank.
void State::prepare_line(Scratch &w) const noexcept {
  const int n = used == 110 ? 110 : 70, half = n / 2;
  w.line = {};
  w.cursor = 0;
  views(n, w);
  w.line.noise = norm(w.phase_noise, n);
  for (int j = 0; j < 4; ++j) {
    w.total[j] = norm(w.col[j], n);
    // Mirror around t=0 in place. The left side now holds the even part,
    // the right side the odd part. Both are read from the center outward.
    for (int i = 0; i < half; ++i) {
      const float right = w.col[j][half + i], left = w.col[j][half - i - 1];
      w.col[j][half - i - 1] = right + left;
      w.col[j][half + i] = right - left;
    }
  }
}

bool State::scan_line(Scratch &w, Tick &out) const noexcept {
  const bool full = used == 110;
  const int n = full ? 110 : 70, half = n / 2;
  const auto *fits = full ? LONG_FITS.data() : SHORT_FITS.data();
  const int kmax = full ? LONG_FITS.size() : SHORT_FITS.size();
  const auto &limit = full ? LONG_LIMITS : SHORT_LIMITS;
  const auto &total = w.total;
  auto &peaks = w.line.peaks;
  const int end = min(kmax, w.cursor + 3);
  for (int k = w.cursor; k < end; ++k) {
    float cosine[4]{}, sine[4]{};
    auto osc = full ? wave<110>(k) : wave<70>(k);
    for (int i = 0; i < half; ++i) {
      const auto h = osc.next();
      for (int j = 0; j < 4; ++j) {
        cosine[j] += h.c * w.col[j][half - i - 1];
        sine[j] += h.s * w.col[j][half + i];
      }
    }
    float score[4];
    bool phase_match = false;
    for (int j = 0; j < 4; ++j) {
      const float raw = sq(cosine[j]) * fits[k].inv_cos + sq(sine[j]) * fits[k].inv_sin;
      score[j] = total[j] < 1e-25f ? 0 : std::clamp(raw / total[j], 0.f, 1.f);
      if (j == 3) phase_match = score[j] > limit.phase && raw * (n - 2) > 8 * w.line.noise;
    }
    const float amp = max(score[0], max(score[1], score[2]));
    if (amp > limit.phase && phase_match && (1 - amp) * (1 - score[3]) <= limit.joint) w.line.joint = true;
    for (int j = 0; j < 3; ++j)
      if (k == 0 || score[j] > peaks[j].fit) peaks[j] = {score[j], fits[k].frequency, phase_match};
  }
  w.cursor = end;
  if (end < kmax) return false;
  int best = 0;
  bool pair = false;
  for (int j = 0; j < 3; ++j) {
    if (peaks[j].fit > peaks[best].fit) best = j;
    for (int i = 0; i < j; ++i) {
      const float a = peaks[i].frequency, b = peaks[j].frequency;
      if ((1 - peaks[i].fit) * (1 - peaks[j].fit) <= limit.pair &&
          separated(min(a, b), max(a, b), 60.f / half))
        pair = true;
    }
  }
  out.e.common = w.line.joint;
  out.e.line = pair || (peaks[best].fit >= limit.amplitude && peaks[best].phase_match);
  return true;
}

// Check phase-consistent energy in both halves of the 30-second window.
void State::prepare_energy(Scratch &w, bool check_entry) const noexcept {
  w.energy = {};
  w.energy.best = -std::numeric_limits<float>::infinity();
  w.cursor = 0;
  views(60, w);
  for (int j = 0; j < 4; ++j) {
    w.total[j] = norm(w.col[j], 60);
    const float noise_energy = norm(j < 3 ? w.noise[j] : w.phase_noise, 60);
    w.energy.floor[j] = max(noise_energy * NOISE_FLOOR, 1e-24f);
    if (check_entry && j == 3) w.energy.check_diffuse = w.total[j] >= 4 * max(noise_energy, 1e-16f);
    for (int i = 0; i < 30; ++i) w.col[j][60 + i] = w.col[j][29 - i];
  }
}

bool State::scan_energy(Scratch &w, Tick *out, bool vht20, bool balance) noexcept {
  const auto &total = w.total;
  auto &energy = w.energy;
  const float amplitude_energy = max(total[0] + total[1] + total[2], 1e-23f);
  constexpr int END = Grid<60>::K + 1;
  static_assert(END - 1 <= std::numeric_limits<decltype(energy.winner)>::max());
  const int end = min(END, w.cursor + 3);
  for (int k = w.cursor; k < end; ++k) {
    auto osc = wave<60>(k);
    auto *c = w.noise[0], *s = w.noise[1];
    for (int i = 0; i < 30; ++i) {
      const auto h = osc.next();
      c[i] = h.c;
      s[i] = h.s;
    }
    const bool integer_bin = k % 4 == 0;
    float common[4], amplitude_power = 0;
    for (int j = 0; j < 4; ++j) {
      float lc = dot(c, w.col[j] + 60, 30), ls = dot(s, w.col[j] + 60, 30);
      float rc = dot(c, w.col[j] + 30, 30), rs = dot(s, w.col[j] + 30, 30);
      // Mirroring the left half reverses its sine sign.
      common[j] = lc * rc - ls * rs;
      // Share the fine amplitude grid between rates and the HT20 entry check.
      // Occupancy energy still uses only the integer DFT bins.
      const bool fine = out && (vht20 || balance) && j < 3;
      if (integer_bin || fine) {
        const float bin = sq(rc + lc) + sq(rs - ls);
        if (integer_bin) energy.power[j] += bin;
        if (fine) amplitude_power += bin;
      }
    }
    if (amplitude_power > energy.strongest) {
      energy.strongest = amplitude_power;
      energy.winner = static_cast<U8>(k);
    }
    const float score = (common[0] + common[1] + common[2]) / amplitude_energy +
                        common[3] / max(total[3], 1e-23f);
    energy.best = max(energy.best, score);
  }
  w.cursor = end;
  if (end < END) return false;
  const float blend = energy.best * (4.f / 60);
  if (vht20 && memory.checking_entry()) memory.entry.observe(blend);
  if (!out) return true;  // A half-second entry check only needs agreement.

  auto &f = out->f;
  out->diffuse = energy.check_diffuse && energy.strongest / 30.f < .25f * max(amplitude_energy, 1e-16f);
  if (vht20 || balance) {
    f.dominant = 8.f + (28.f / Grid<60>::K) * energy.winner;
    f.strength = energy.strongest / amplitude_energy / 30.f;
  }
  const auto &power = energy.power;
  const auto &noise_floor = energy.floor;
  f.blend = blend;
  f.amp = (power[0] + power[1] + power[2]) / (noise_floor[0] + noise_floor[1] + noise_floor[2]);
  f.angle = power[3] / noise_floor[3];
  return true;
}

float State::confirm_rate(float current) noexcept {
  const float a = rate_previous, b = rate_older;
  rate_older = a;
  rate_previous = current;
  // Require a current estimate and a match in the previous two ticks.
  // Take the median of the matching values without holding an old rate.
  const bool match_a = std::abs(current - a) <= 2.f;
  const bool match_b = std::abs(current - b) <= 2.f;
  if (!(current > 0) || !(match_a || match_b)) return 0;
  return match_a && match_b ? std::clamp(current, min(a, b), max(a, b))
                            : .5f * (current + (match_a ? a : b));
}

void State::finish_rates(Tick &out, bool vht20, bool balance) noexcept {
  if (out.on != Decision::Occupied || !out.power_known) {
    rate_previous = rate_older = displayed_primary = 0;
    out.rates[0] = out.rates[1] = 0;
    return;
  }
  if (!vht20 && !balance) return;

  const auto &f = out.f;
  const float primary = confirm_rate(f.amp > 8 && f.strength >= .25f ? f.dominant : out.rates[0]);
  if (balance) {
    // Keep both spatial peaks. Their relative strength can swap from one
    // window to the next. Prefer the one continuing the displayed rhythm.
    out.rates[0] = out.spatial_cpm ? out.spatial_cpm : primary;
    if (displayed_primary > 0 && std::abs(out.rates[0] - displayed_primary) > 2.f) {
      if (out.rates[1] > 0) {
        if (std::abs(out.rates[1] - displayed_primary) <= 2.f)
          std::swap(out.rates[0], out.rates[1]);
      } else if (primary > 0 && std::abs(primary - displayed_primary) <= 2.f) {
        out.rates[0] = primary;
      }
    }
    displayed_primary = out.rates[0];
    return;
  }
  out.rates[0] = primary;
  if (!(primary > 0)) out.rates[1] = 0;
  // Recheck the original secondary against the displayed primary.
  const float secondary = out.rates[1];
  if (secondary > 0 && (std::abs(primary - secondary) < 6.f ||
                        harmonic_rates(min(primary, secondary), max(primary, secondary))))
    out.rates[1] = 0;
}

void EntryGate::observe(float blend) noexcept {
  // Five consistent half-second checks span two seconds.
  agreement = blend >= .15f ? min(5, agreement + 1) : 0;
  fast |= agreement == 5;
}

void Memory::prepare_entry(const Evidence &e, const Features &f, bool confirmed) noexcept {
  auto &g = entry;
  g.gaps = 0;
  const bool energy = max(f.amp, f.angle) > 8;
  g.periodic_run = e.periodic ? min(6, g.periodic_run + 1) : 0;
  // Without a second cue, require a full 30 s run at cold start.
  if (g.cold && e.periodic && !e.small && !energy && g.periodic_run < 6)
    votes = min(1, int(votes));
  if (g.ticks < 11) {
    ++g.ticks;
    g.recent = U8(((g.recent << 1) | int(e.small)) & 15);
    const bool strong = min(f.amp5, f.phase5) > 8;
    if (!g.armed && !on) {
      // The current five-second vote must qualify in both accelerated paths.
      const unsigned prior = g.recent >> 1;
      const bool two_of_three = (prior & (prior - 1U)) != 0;
      if (e.small && (two_of_three || (strong && g.strong))) streak = 2;
      if (e.periodic && energy && confirmed) votes = 2;
    }
    g.strong = strong;
  }
}

bool Memory::update(const float *profile, Evidence &e, const Features &f, bool vht20, bool defined) noexcept {
  const bool confirmed = e.line || entry.fast;
  if (vht20) prepare_entry(e, f, confirmed);
  if (e.motion) n = 0;
  float delta[12]{}, dist2 = 0;
  if (n) {
    for (int i = 0; i < 12; ++i) delta[i] = profile[i] - mean[i];
    dist2 = norm(delta, 12);
  }
  const float variance = max(scatter + f.uncertainty, 1e-24f);
  const bool near = n >= 3 && dist2 <= 9 * variance;
  const bool far = n > 0 && dist2 > 16 * variance;
  // Weak support can sustain an existing anchor, but cannot create one.
  support = U8(((support << 1) | int(e.weak || e.small)) & 7);
  streak = e.small ? min(3, streak + 1) : 0;
  votes = e.periodic ? min(3, votes + 1) : 0;
  e.anchor = e.motion || (e.periodic && (on || votes >= 3)) || streak >= 3;
  // After six quiet decisions, only a confirmed CSI cue or motion can start an episode.
  if (vht20 && entry.armed && !on && !e.motion && !confirmed) e.anchor = false;
  age = e.anchor ? 0 : min(12, age + 1);
  on = e.anchor || (on && age < 12 && (age < 3 || support || near));
  if (vht20) {
    entry.fast = false;
    if (on) {
      entry.cold = entry.armed = false;
      entry.quiet = entry.agreement = 0;
    } else {
      entry.quiet = defined && !e.weak && !e.small ? min(6, entry.quiet + 1) : 0;
      if (entry.quiet == 6) entry.armed = true;
    }
  }
  if (!on) n = 0;
  // Require six consecutive far ticks before replacing a stable profile.
  outside = (n >= 2 && far) ? min(6, outside + 1) : 0;
  const bool learn = e.anchor && !e.motion && (outside == 0 || outside == 6);
  if (learn) {
    if (!n || far) {
      for (int i = 0; i < 12; ++i) mean[i] = profile[i];
      scatter = f.uncertainty;
      n = 1;
    } else {
      n = min(12, n + 1);
      const float alpha = 1.f / n;
      for (int i = 0; i < 12; ++i) mean[i] += alpha * delta[i];
      scatter = (1 - alpha) * scatter + alpha * max(f.uncertainty, dist2);
    }
  }
  return on;
}

void State::group_features(Scratch &w, Tick &out) const noexcept {
  auto &f = out.f;
  f.uncertainty = max(m2 / 90, noise / 100);
  views(10, w);
  float sa = 0, na = 0;
  for (int j = 0; j < 3; ++j) {
    sa += norm(w.col[j], 10);
    na += norm(w.noise[j], 10);
  }
  const float pa = norm(w.phase_noise, 10);
  f.amp5 = na > 1e-20f ? sa / na : 0;
  f.phase5 = pa > 1e-20f ? norm(w.col[3], 10) / pa : 0;
}

void State::decide(Tick &out, Band band, bool vht20, bool balance) noexcept {
  auto &e = out.e;
  const auto &f = out.f;
  e.small = min(f.amp5, f.phase5) > 4;
  if (used >= 60) {
    const bool ready = max(f.amp, f.angle) > 8;
    e.weak =
        (f.p_ratio > 2 && f.p_band > 2.f / 3) || e.adaptive || e.line || e.common || (f.p_ratio > 8 && ready);
    hits = U8(((hits << 1) | e.weak) & 63);
    int recent = 0;
    for (int i = 0; i < 6; ++i) recent += (hits >> i) & 1;
    e.periodic = e.weak && (ready || recent >= 4);
  }
  if (band == Band::GHz2 && !memory.on && !e.motion && !memory.recovery) {
    if (!e.line && !(used >= 60 && f.blend >= .15f)) {
      e.periodic = e.small = false;
    } else if (balance && out.diffuse &&
               ((e.periodic && memory.votes >= 2) || (e.small && memory.streak >= 2))) {
      // Retain the current vote, but postpone confirmation on diffuse amplitude.
      memory.votes = min(1, int(memory.votes));
      memory.streak = min(1, int(memory.streak));
    }
  }
  out.on = memory.update(profile, e, f, vht20, out.power_known) ? Decision::Occupied : Decision::Empty;
  if (balance) {
    if (memory.on) memory.recovery = 12;
    else if (memory.recovery) --memory.recovery;
  }
  if (!memory.on || !out.power_known) previous = {};
  finish_rates(out, vht20, balance);
  std::fill_n(profile, 12, 0.f);
  m2 = noise = 0;
  group_bins = 0;
}

float State::trace(const WaveSource &source, float *values) const noexcept {
  int pos = short_pos;
  for (int i = 0; i < 60; ++i) {
    const float *signal = short_ring[pos] + 3;
    values[i] = source.channel == WaveSource::Projected ? dot(signal + 2, source.axis.data(), 3)
                                                       : signal[source.channel];
    if (++pos == 60) pos = 0;
  }
  center(values, 60);
  return norm(values, 60);
}

bool Clocked::waveform(Scratch &work, float &wave, float &filtered) noexcept {
  wave = filtered = 0;
  if (pending() || !core.memory.on || core.used < 60) return false;

  const bool projected = core.projection != std::array<float, 3>{};
  WaveSource source{projected ? WaveSource::Projected : WaveSource::Low, core.projection};
  float *values = work.col[0];
  float power = core.trace(source, values);
  if (!projected) {
    const float high = core.trace({WaveSource::High}, work.col[1]);
    if (high > power) {
      source.channel = WaveSource::High;
      values = work.col[1];
      power = high;
    }
  }
  auto &previous = core.previous;
  if (!std::isfinite(power) || power <= 1e-15f) {
    previous = {};
    return false;
  }
  if (previous.channel == WaveSource::None) {
    core.inverted = false;
  } else if (source.channel != previous.channel || source.axis != previous.axis) {
    // Compare the last five seconds on the same clock, including when a
    // new projection is the same direction with its sign reversed.
    float *prior = work.col[2];
    if (!projected && previous.channel != WaveSource::Projected) {
      prior = work.col[previous.channel];
    } else {
      core.trace(previous, prior);
    }
    if (dot(values + 50, prior + 50, 10) < 0) core.inverted = !core.inverted;
  }
  previous = source;
  const float scale = (core.inverted ? -3.f : 3.f) * std::sqrt(power / 60);
  wave = std::clamp(values[59] / scale, -1.f, 1.f);
  filtered = std::clamp(bandpass(values) / scale, -1.f, 1.f);
  return true;
}

void BreathingProjections::reset() noexcept {
  tracker.reset();
  quiet_ = 0;
  std::fill_n(available_, 3, 0);
  axis_ = {};
  inverted_ = false;
}

void BreathingProjections::sample(unsigned view, const State &state, Scratch &work, bool grouped) noexcept {
  // The spatial sweep already found the noise-weighted direction. Keep it
  // for a full group, even when the display selected an outer share.
  const bool adaptive = view == WaveSource::Projected;
  const auto prior = axis_;
  if (adaptive && grouped) axis_ = work.spatial.axis;
  auto *values = work.col[0];
  const float power = state.trace({static_cast<WaveSource::Channel>(view), axis_}, values);
  if (adaptive && axis_ != prior) {
    state.trace({WaveSource::Projected, prior}, work.col[1]);
    if (dot(values + 50, work.col[1] + 50, 10) < 0) inverted_ = !inverted_;
  }
  auto &count = available_[view];
  // The shares sum to one. A mathematically flat contrast can retain float
  // roundoff after projection. Never amplify that residual into a full wave.
  constexpr float epsilon = std::numeric_limits<float>::epsilon();
  if (!(power > 60.f * epsilon * epsilon) || !std::isfinite(power)) {
    count = 0;
    return;
  }
  auto *wave = waves_[view];
  // Move at most 476 bytes per half-second slice. Fits can then read any
  // half of the minute directly without a second copy or wrap arithmetic.
  if (count == 120) {
    std::memmove(wave, wave + 1, 119 * sizeof(float));
    --count;
  }
  const float scale = (adaptive && inverted_ ? -3.f : 3.f) * std::sqrt(power / 60);
  wave[count++] = std::clamp(bandpass(values) / scale, -1.f, 1.f);
}

bool BreathingProjections::start(const Tick &tick, bool motion_ready) noexcept {
  if (tick.on != Decision::Occupied || tick.e.motion || !motion_ready) quiet_ = 0;
  else if (quiet_ < 12) ++quiet_;
  unsigned mask = 0;
  for (unsigned i = 0; i < 3; ++i)
    if (available_[i] == 120) mask |= 1U << i;
  if (quiet_ < 12) {
    tracker.reset();
    return false;
  }
  if (!mask) {
    tracker.reset_projections();
    return false;
  }
  tracker.begin(waves_, mask);
  return true;
}

void Clocked::reset(Band next) noexcept {
  core.clear();
  stage = Stage::Idle;
  band = next;
  slot = 0;
  incomplete = false;
}

bool Clocked::push(const Bin &bin, bool moving, Scratch &w, Tick &out) noexcept {
  const bool grouped = begin(bin, moving, w, out);
  while (pending()) step(w, out);
  return grouped;
}

bool Clocked::begin(const Bin &bin, bool moving, Scratch &w, Tick &out) noexcept {
  ++slot;
  const bool vht20 = c5_vht20 && band == Band::GHz5;
  if (!incomplete && !core.ingest(bin)) {
    // Keep only the entry guard through short gaps. Never retain votes or rates.
    const auto &gate = core.memory.entry;
    const bool armed = vht20 && gate.armed;
    const int gaps = gate.gaps + 1;
    core.clear();
    if (armed && gaps < 11) {
      core.memory.entry.armed = true;
      core.memory.entry.gaps = U8(gaps);
    }
    incomplete = true;
  }
  if (slot < 10) {
    if (vht20 && !incomplete && core.used >= 60 && core.memory.checking_entry()) stage = Stage::PrepareEnergy;
    return false;
  }
  out = Tick{};
  out.e.motion = moving;
  if (incomplete) {
    if (moving) core.memory.entry.armed = false;
    out.on = moving ? Decision::Occupied : Decision::Unknown;
    out.e.anchor = moving;
  } else {
    core.group_features(w, out);
    if (core.used >= 60)
      stage = Stage::PrepareSpatial;
    else
      core.decide(out, band, vht20, c5_ht20 && band == Band::GHz2);
  }
  slot = 0;
  incomplete = false;
  return true;
}

// Estimates from the 240 MHz C5, used only to schedule the next slice.
// Each scan visits the same bins in the same order as a synchronous push.
unsigned Clocked::cost_us() const noexcept {
  switch (stage) {
    case Stage::PrepareSpatial: return 3550;
    case Stage::Spatial: return 900;
    case Stage::PrepareLine: return 3000;
    case Stage::Line: return 950;
    case Stage::PrepareEnergy: return 3000;
    case Stage::Energy: return 925;
    case Stage::Idle: return 0;
  }
  return 0;
}

bool Clocked::step(Scratch &w, Tick &out) noexcept {
  const bool vht20 = c5_vht20 && band == Band::GHz5;
  const bool balance = c5_ht20 && band == Band::GHz2;
  switch (stage) {
    case Stage::PrepareSpatial:
      core.prepare_spatial(w, out);
      stage = Stage::Spatial;
      break;
    case Stage::Spatial:
      if (core.scan_spatial(w, out, vht20 || balance))
        stage = core.used >= 70 ? Stage::PrepareLine : Stage::PrepareEnergy;
      break;
    case Stage::PrepareLine:
      core.prepare_line(w);
      stage = Stage::Line;
      break;
    case Stage::Line:
      if (core.scan_line(w, out)) stage = Stage::PrepareEnergy;
      break;
    case Stage::PrepareEnergy: {
      const auto &m = core.memory;
      core.prepare_energy(w, balance && !m.on && !m.recovery && !out.e.motion &&
                                (m.votes >= 2 || m.streak >= 2));
      stage = Stage::Energy;
      break;
    }
    case Stage::Energy:
      // Only a group boundary (slot zero) can update the decision or rates.
      if (core.scan_energy(w, slot == 0 ? &out : nullptr, vht20, balance)) {
        if (slot == 0) core.decide(out, band, vht20, balance);
        stage = Stage::Idle;
      }
      break;
    case Stage::Idle: break;
  }
  return !pending();
}

}  // namespace espectre::clocked_detail

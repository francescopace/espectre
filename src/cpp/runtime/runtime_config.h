/*
 * ESPectre - Runtime Config
 *
 * Platform-agnostic runtime configuration contract.
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#pragma once

#include <cstdint>
#include <string>

#include "csi_capture_profile.h"
#include "runtime_sensing_schema.h"

/**
 * @file runtime_config.h
 * @brief Runtime configuration handed to `RuntimeFrontendController`.
 */

namespace espectre {

/** Bands the Wi-Fi station may associate on. Bandwidth is set separately at build time. */
enum class WifiBandPolicy : uint8_t {
  /** Restrict association to 2.4 GHz. */
  BAND_2G = 0,
  /** Restrict association to 5 GHz. Supported only by dual-band targets. */
  BAND_5G = 1,
  /**
   * Use every band the radio has. A dual-band radio chooses between 2.4 GHz
   * and 5 GHz; a 2.4 GHz-only radio behaves as `BAND_2G`. The default.
   */
  AUTO = 2,
};

/**
 * Everything the runtime needs to know before `setup()`.
 *
 * Every member is default-constructed to a supported production value, so
 * `RuntimeConfig{}` is a working configuration for Lightweight Detection on
 * internally generated traffic. Override only what your product changes.
 *
 * Ranges are declared in `runtime_sensing_schema.h` as
 * `RUNTIME_<FIELD>_MIN` / `_MAX` / `_DEFAULT`, and the free functions in
 * `runtime_config_utils.h` validate against them. On ESP-IDF you can build
 * this from menuconfig with `make_runtime_sensing_config_from_kconfig()`
 * instead of assigning fields by hand.
 *
 * The config is copied into the runtime at `setup()`. Later edits to your own
 * copy have no effect; use the `RuntimeFrontendController` setters instead.
 */
struct RuntimeConfig {
  /**
   * Bands available to the station.
   *
   * The default, `AUTO`, uses every band the radio has, which means 2.4 GHz on
   * single-band targets. `BAND_5G` requires dual-band silicon.
   */
  WifiBandPolicy wifi_band_policy{WifiBandPolicy::AUTO};
  /** Capture policy fixed at setup. AUTO depends on the chip, band, HT40 build options, and traffic source. */
  CsiCapturePolicy csi_capture_policy{CsiCapturePolicy::AUTO};
  /** Detection profile to run. The default `threshold` follows it. */
  DetectionAlgorithm detection_algorithm{DetectionAlgorithm::LIGHTWEIGHT};
  /**
   * Motion probability threshold, on the same 0..1 scale as
   * `RuntimeSnapshot::movement_metric`.
   *
   * The default, `RUNTIME_THRESHOLD_DETECTOR_DEFAULT`, makes `setup()` apply
   * the default of the selected detector (`runtime_default_threshold()`), so
   * changing `detection_algorithm` alone is enough. Lightweight Detection
   * overwrites the threshold during startup calibration, so a configured value
   * only governs the pre-calibration window. High-Accuracy Detection keeps it
   * as given. After a successful setup, `RuntimeFrontendController::config()`
   * reports the resolved value; `shutdown()` restores the sentinel unless
   * `set_threshold()` replaced it.
   */
  float threshold{RUNTIME_THRESHOLD_DETECTOR_DEFAULT};
  /**
   * Detector window duration in milliseconds (1000..2000).
   *
   * Runtimes resolve the duration to a fixed temporal grid from
   * `csi_target_pps`; live arrival jitter never resizes the detector.
   */
  uint32_t window_size_ms{RUNTIME_WINDOW_SIZE_MS_DEFAULT};
  /**
   * Advertise runtime detector switching.
   *
   * When true the runtime restores the persisted detector choice at `setup()`
   * and sets `RuntimeCapabilities::supports_runtime_detector_selection`. A
   * persisted detector that differs from `detection_algorithm` also replaces
   * `threshold` with that detector's default.
   */
  bool runtime_detector_selection_enabled{false};
  /**
   * Target CSI sensing cadence, in packets per second.
   *
   * This value is always positive and defines detector temporal slots as well
   * as the target for managed traffic. `traffic_generator_mode` alone selects who
   * supplies traffic. The detector coefficients are fitted at 100 pps; see
   * [ALGORITHMS.md](https://github.com/francescopace/espectre/blob/main/docs/ALGORITHMS.md)
   * before moving far from it.
   */
  uint32_t csi_target_pps{RUNTIME_CSI_TARGET_PPS_DEFAULT};
  /**
   * How the device gets CSI-bearing traffic: one of the internal generator
   * modes, or `EXTERNAL_HOST` to listen for another host.
   */
  TrafficGeneratorMode traffic_generator_mode{TrafficGeneratorMode::PING};
  /** Unicast IPv4 destination for internal IP traffic; empty uses the Wi-Fi gateway. Ignored by `wifi_raw`. */
  std::string traffic_generator_target_ip;
  /**
   * WIFI_RAW destination: `auto` follows the currently associated AP after every
   * reconnect or BSSID pin change. A fixed unicast MAC uses AP-directed frames
   * while it matches the associated BSSID. Other destinations use direct MCS0
   * Null Data on the station's channel (HT20 on 2.4 GHz, VHT20 on C5 5 GHz).
   * Local ACK sensing requires AUTO or LLTF. Other traffic modes ignore this setting.
   */
  std::string traffic_generator_target_mac{"auto"};
  /**
   * How close two admitted CSI samples may be. `HALF_SLOT`, the default, keeps
   * them half a slot apart. `DISTINCT` needs only distinct timestamps, which
   * recovers slots on congested channels where frames arrive in back-to-back
   * pairs. It applies to every traffic source.
   * See `TemporalCsiSpacing`.
   */
  TemporalCsiSpacing csi_sample_spacing{TemporalCsiSpacing::HALF_SLOT};
  /** UDP port used by the external CSI traffic mode. */
  uint16_t csi_traffic_udp_port{RUNTIME_CSI_TRAFFIC_UDP_PORT_DEFAULT};
  /**
   * IPv4 multicast group joined by the UDP listener in `external`.
   *
   * Empty disables the IGMP join. Unicast to the device IP still works.
   */
  std::string csi_traffic_multicast_group{RUNTIME_CSI_TRAFFIC_MULTICAST_GROUP_DEFAULT};
  /**
   * Stable device identity used by the ESPectre Protocol and CSI streaming.
   *
   * Assign `derive_runtime_device_id()` to use the SDK's stable pseudonym from
   * the Wi-Fi MAC. Zero is an unresolved sentinel; the controller does not
   * replace it automatically.
   */
  uint64_t device_id{0U};
  /** Detector evaluation cadence in milliseconds. */
  uint32_t evaluation_interval_ms{RUNTIME_EVALUATION_INTERVAL_MS_DEFAULT};
  /** Consecutive above-threshold evaluations before reporting motion. */
  uint8_t motion_on_hits{RUNTIME_MOTION_ON_HITS_DEFAULT};
  /** Consecutive below-threshold evaluations before clearing motion. */
  uint8_t motion_off_hits{RUNTIME_MOTION_OFF_HITS_DEFAULT};
  /** Enable the low-pass filter on the turbulence stream. Off by default. */
  bool lowpass_enabled{RUNTIME_LOWPASS_ENABLED_DEFAULT};
  /** Low-pass cutoff in Hz (5.0..20.0). Ignored unless `lowpass_enabled`. */
  float lowpass_cutoff{RUNTIME_LOWPASS_CUTOFF_DEFAULT};
  /** Enable Hampel outlier rejection on the turbulence stream. On by default. */
  bool hampel_enabled{RUNTIME_HAMPEL_ENABLED_DEFAULT};
  /** Hampel window in samples (3..11). Ignored unless `hampel_enabled`. */
  uint8_t hampel_window{RUNTIME_HAMPEL_WINDOW_DEFAULT};
  /** Hampel MAD multiplier (1.0..10.0). Ignored unless `hampel_enabled`. */
  float hampel_threshold{RUNTIME_HAMPEL_THRESHOLD_DEFAULT};
  /**
   * The Wi-Fi stack consumes scan results, including CSI recovery scans.
   *
   * Enable for stacks with autonomous scans, such as ESPHome. The runtime
   * must not clear their driver result list, even after its own scan completes.
   * Otherwise, independent scanners must wait until the SDK releases its
   * scanner reservation after cleanup.
   */
  bool wifi_scan_results_managed_externally{false};
  /**
   * Remember runtime control changes across reboots.
   *
   * Off by default: this config is the only source of truth, and the runtime
   * neither reads nor writes saved controls. When true, `setup()` restores the
   * traffic generator mode, raw destination, sample spacing, and motion hits saved by earlier control calls,
   * plus the detector when `runtime_detector_selection_enabled` is set, and
   * those calls save their new values in the `ESPECTRE_NVS_NAMESPACE` NVS
   * namespace. Saved values then take precedence over this config until
   * `RuntimeFrontendController::clear_persisted_overrides()` erases them.
   * Persistence requires initialized NVS; a setter whose value cannot be saved
   * returns false.
   */
  bool persist_runtime_overrides{false};
  /**
   * Inclusive limit for both motion hit counts at setup, on restore, and during live updates.
   *
   * Defaults to 20 for compatibility. Set to `RUNTIME_MOTION_HITS_EXTENDED_MAX`
   * to allow the full 1..255 range, or choose any limit in that range.
   */
  uint8_t motion_hits_max{RUNTIME_MOTION_HITS_MAX};
  /**
   * Request experimental occupancy detection on ESP32-C5 at any supported CSI rate.
   * Other targets and builds without the detector ignore the request.
   * The Arduino library requires ESPECTRE_RUNTIME_PRESENCE=1 at build time.
   * Native requests it even without a client.
   * It shares motion amplitudes and evaluation results. Each half-second
   * bin needs at least ten admitted packets for the window to advance.
   * This setting does not affect motion calibration or stored settings.
   */
  bool experimental_presence{false};
};

}  // namespace espectre

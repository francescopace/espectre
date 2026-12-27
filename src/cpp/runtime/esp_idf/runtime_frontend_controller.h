/*
 * ESPectre - Runtime Frontend Controller
 *
 * Owns runtime lifecycle and exposes a frontend-friendly control surface.
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#pragma once

#include <functional>
#include <memory>
#include <string>

#include "core/csi_types.h"
#include "runtime/raw_csi.h"
#include "runtime/runtime_capabilities.h"
#include "runtime/runtime_events.h"
#include "runtime/runtime_config.h"
#include "runtime/runtime_config_utils.h"
#include "runtime/runtime_snapshot.h"
#include "runtime/sensing_loop_budget.h"

namespace espectre {

class IEspectreRuntime;
struct RuntimeTrafficSources;
struct RuntimeDiagnosticsSample;

/**
 * The recommended entry point for firmware embedding ESPectre.
 *
 * It owns the sensing runtime, caches the latest snapshot and discovered
 * capabilities, and validates control calls before they reach the backend.
 * `espectre_sdk.h` shows a minimal integration.
 *
 * @par Lifecycle
 * `set_config()` -> `setup(listener)` -> `loop()` repeatedly -> `shutdown()`.
 * The controller is reusable after `shutdown()`: configuration survives, and
 * `set_config()` becomes effective again.
 *
 * @par Threading
 * Carries no internal locking. Run `setup()`, `loop()`, and `shutdown()` on
 * one task. @ref integration_threading has the full contract, including where
 * listener callbacks land and how to handle controls driven from a transport
 * callback.
 *
 * @par Control calls before setup
 * The setters work before `setup()` and simply update the pending
 * configuration, so a frontend can accept provisioning commands during boot
 * without special-casing the ordering.
 */
class RuntimeFrontendController : private IRuntimeListener {
 public:
  RuntimeFrontendController();
  /**
   * Shut the runtime down on scope exit without listener callbacks.
   *
   * Call `shutdown()` explicitly to receive the final readiness edge. This
   * waits until a traffic generator worker still inside a socket call has
   * exited, so destroy the controller outside a watched loop task.
   */
  ~RuntimeFrontendController() override;
  /**
   * Stage the configuration used by the next `setup()`.
   *
   * Reconfiguring a running runtime means `shutdown()` first, or the setters
   * for the fields that support live changes.
   *
   * @param config Configuration for the next `setup()`.
   * @return false, leaving the staged configuration unchanged, while a
   *         runtime is set up.
   */
  bool set_config(const RuntimeConfig &config);
  /**
   * Mutable access to the staged configuration.
   *
   * Provided so a frontend can adjust individual fields before `setup()`
   * without rebuilding the whole struct. After a successful setup it reflects
   * the backend's effective configuration, including persisted overrides.
   * Writing to it after setup stages the next setup only; live controls
   * continue to validate against the active configuration. A threshold
   * resolved from `RUNTIME_THRESHOLD_DETECTOR_DEFAULT` returns to it at
   * `shutdown()` unless `set_threshold()` replaced it, so the next setup
   * applies the default of the detector it runs.
   */
  RuntimeConfig &config() { return config_; }
  /** Read-only view of the staged or last effective configuration. */
  const RuntimeConfig &config() const { return config_; }
  /** Live settings while the backend is set up, or the staged settings before setup and after shutdown. */
  const RuntimeConfig &effective_config() const { return runtime_ ? active_config_ : config_; }
  /**
   * Latest known snapshot, without querying the backend.
   *
   * Refreshed automatically at `setup()`, by control calls, and before every
   * listener callback is forwarded to your frontend.
   * Use the cached snapshot for on-demand reads such as answering a status
   * query; use the listener callbacks to react to change.
   */
  const RuntimeSnapshot &snapshot() const { return snapshot_; }
  /**
   * Latest one-second diagnostics: traffic and CSI rates plus the current link.
   *
   * The recommended way to read diagnostics. The sample is owned by the
   * runtime and shared by every reader. Returns `nullptr` before `setup()`.
   * Disarming sensing, losing Wi-Fi, or starting raw CSI collection clears
   * the rates and window occupancy immediately.
   * Link information remains available while the station stays connected.
   */
  const RuntimeDiagnosticsSample *diagnostics_sample() const;
  /**
   * Advanced: cumulative counters behind `diagnostics_sample()`.
   *
   * Use it for totals, or with `RuntimeDiagnosticsSampler` for a custom
   * sampling interval. Unlike `snapshot()`, this queries the backend on every
   * call, so invoke it from an existing periodic sensing callback, not from
   * the hot loop. Returns a zeroed snapshot before `setup()`.
   */
  RuntimeDiagnosticsSnapshot diagnostics() const;
  /**
   * What the active backend supports. Meaningful only after `setup()`.
   *
   * Gate your product surface on it rather than hardcoding: the controller
   * already refuses capability-gated calls, and this is how you avoid exposing
   * a control the runtime will reject.
   */
  const RuntimeCapabilities &capabilities() const { return capabilities_; }
  /** Subcarrier indices the detector measures on. Fixed for this SDK version. */
  const SelectedSubcarriers &subcarriers() const;
  /** True between a successful `setup()` and the next `shutdown()`. */
  bool is_setup_complete() const { return setup_complete_; }

  /**
   * Create the backend, apply the configuration, and start sensing.
   *
   * Calling it twice is a no-op that returns true. While shutdown is pending
   * or in progress, setup returns false. If a callback requested shutdown,
   * retry after the enclosing control call or loop() returns.
   *
   * @param listener Event sink, or `nullptr` for none. Not owned; keep it
   *        valid until shutdown completes, or until the controller is
   *        destroyed when you rely on its destructor.
   * @return false when the backend cannot start or its bounded working storage
   *         cannot be allocated. On failure the backend is dropped and the
   *         controller stays un-setup, so it is safe to fix the config and
   *         retry.
   */
  bool setup(IRuntimeListener *listener);
  /**
   * Add a second event sink next to the `setup()` listener.
   *
   * The observer receives each event on the same task, after the listener
   * has received it and before any inline command changes the live state.
   * It stays registered across `shutdown()` and a later
   * `setup()`, so code that does not own the controller can follow the
   * runtime through restarts. Setup failures are reported to the listener
   * only. Treat the callbacks as read-only notifications: apply control
   * changes through the owner of the controller, not from an observer.
   *
   * @param observer Event sink, or `nullptr` to remove the current one. Not
   *        owned; remove it before it is destroyed.
   * @return false, leaving the current observer in place, when a different
   *         observer is already registered.
   */
  bool set_observer(IRuntimeListener *observer);
  /**
   * Opt into cooperative scheduling for C5 presence before setup(). The budget
   * must outlive the controller. Call begin() before every loop() on the same
   * task. Without a budget, processing remains synchronous.
   */
  void set_loop_budget(SensingLoopBudget &budget) { loop_budget_ = &budget; }
  /**
   * Advance runtime work and deliver pending listener callbacks.
   *
   * Call it continuously from your loop task. Safe before setup; after
   * shutdown() it only reaps a traffic worker that outlived the backend.
   */
  void loop();
  /**
   * Stop sensing and release the backend. Safe before setup and to repeat.
   *
   * A callback can request shutdown. The controller finishes it when the
   * enclosing control call or loop() returns.
   * Does not wait for the traffic generator worker, so it is safe from the
   * loop task. A later setup() starts traffic once that worker has exited.
   */
  void shutdown();

  /**
   * Gate runtime-owned services without tearing the runtime down.
   *
   * Sticky: the value is remembered and reapplied to the backend created by a
   * later `setup()`. Use it to stay silent until commissioning completes, or
   * to pause CSI without dropping Wi-Fi. During raw
   * collection the requested value is staged and applied when collection
   * stops, because changing sensing services cannot interrupt the capture
   * callback in place. Rearming during a calibration cancellation or
   * capture stop takes effect after the current transition finishes.
   */
  void set_services_armed(bool armed);
  /** Enable or suppress `IRuntimeListener::on_live_telemetry()`. Also sticky. */
  void set_live_telemetry_enabled(bool enabled);
  /** Current armed state, including before setup. */
  bool services_armed() const { return services_armed_; }
  /**
   * Whether firmware may reconfigure the station now.
   *
   * False while a traffic stop or its CSI disable is in progress, including
   * after shutdown() until that worker has left its send. True before setup.
   * Firmware that owns the Wi-Fi station checks it before changing the station
   * configuration; `wifi_scan_allowed()` covers scans.
   */
  bool traffic_allows_radio_work() const;
  /**
   * Whether firmware may start its own Wi-Fi scan now.
   *
   * False while `traffic_allows_radio_work()` is false, and while an SDK
   * receive-path recovery scan owns the scanner, including its result cleanup.
   * Defer the scan and check again from the owner task's loop.
   */
  bool wifi_scan_allowed() const;
  /**
   * Keep a deferred traffic restart parked while firmware radio work is waiting.
   *
   * Set it while a station reconfigure or scan that the firmware deferred has
   * not reached the driver yet, and clear it once that work has started, so
   * restarted traffic cannot race it.
   *
   * @param hold True while a station reconfigure or scan has not touched the driver yet.
   */
  void hold_pending_traffic_restart(bool hold);
  /**
   * Temporarily quiet the runtime without releasing its backend or configuration.
   *
   * Disables live telemetry and sensing services, and stops active raw collection.
   * Restore the desired service and telemetry gates explicitly when resuming.
   */
  void quiesce();

  /**
   * Set the motion threshold, validating it against the active detector.
   *
   * @param threshold Value on the 0..1 metric scale.
   * @return false when out of range, or when the backend refuses it. Before
   *         setup the value is staged and returns true.
   */
  bool set_threshold(float threshold);
  /**
   * Set the hit filter.
   *
   * @param motion_on_hits Consecutive above-threshold evaluations to report
   *        motion. Higher trades latency for fewer false positives.
   * @param motion_off_hits Consecutive below-threshold evaluations to clear it.
   * @return false if either count is outside 1 through
   *         `effective_config().motion_hits_max`, live updates are unavailable,
   *         raw collection is active, or persistence fails.
   */
  bool set_motion_hits(uint8_t motion_on_hits, uint8_t motion_off_hits);
  /**
   * Change how the device gets CSI traffic: one of the internal generator
   * modes, or `TrafficGeneratorMode::EXTERNAL_HOST` to listen for another host.
   *
   * If applying or saving the mode fails, the runtime tries to restore
   * the previous traffic source. This can restart Lightweight calibration.
   *
   * @return false if the mode is invalid, the target or capture profile
   *         does not support it, or the backend cannot apply or save it.
   */
  bool set_traffic_generator_mode(TrafficGeneratorMode mode);
  /**
   * Set auto or a unicast raw destination, stored with lower-case hex digits.
   * While the runtime runs, rejects this station's MAC, restarts active raw
   * traffic, and persists when enabled. Restoring the previous destination
   * after a failed change can restart Lightweight calibration. Before setup,
   * only the MAC format is checked. If it names this station, raw traffic
   * logs an error and does not start.
   */
  bool set_traffic_generator_target_mac(const std::string &target);
  /**
   * Set the CSI sample spacing rule: `HALF_SLOT` (default) or `DISTINCT`.
   * It applies to later packets from every traffic source, without clearing
   * the detector window. Persists when enabled.
   *
   * @return false if the rule is invalid, live updates are unavailable,
   *         raw collection is active, or persistence fails.
   */
  bool set_csi_sample_spacing(TemporalCsiSpacing spacing);
  /**
   * Switch detector while running.
   *
   * The threshold follows the detector: the controller adopts the new
   * detector's threshold rather than carrying the old value across scales.
   *
   * @return false for an unknown algorithm, when live selection is unavailable,
   *         during raw collection or a cancellation callback, or if allocation
   *         or persistence fails.
   */
  bool set_detection_algorithm(DetectionAlgorithm algorithm);
  /**
   * Check a combined change before applying any of it.
   *
   * Applies `update` to a copy of the active configuration and validates the
   * result, so a threshold is checked against the detector the same update
   * selects, and a traffic generator mode against this chip and the CSI
   * capture policy. Once the runtime is up, it also rejects fields whose
   * capability is not advertised and any change during raw collection.
   * This check does not change the runtime. Check each subsequent setter
   * too. An allocation or NVS failure can stop a sequence of changes
   * without undoing earlier successful setters.
   *
   * @param update Fields to change.
   * @param message Receives the reason on failure. May be `nullptr`.
   * @return true when the combined update passes validation.
   */
  bool validate_control_update(const RuntimeControlUpdate &update, std::string *message = nullptr) const;
  /**
   * Request a Lightweight calibration or reset the High Accuracy threshold.
   *
   * High Accuracy reports success inline. For Lightweight, track the cycle
   * through `IRuntimeListener::on_calibration_started()` and
   * `IRuntimeListener::on_calibration_finished()`.
   *
   * @return false before setup, without manual recalibration support, during
   *         raw collection, or while a calibration is running or being cancelled.
   *         Lightweight also refuses when sensing is disarmed, the traffic
   *         source is unavailable or restarting, or allocation fails.
   */
  bool trigger_recalibration();
  /** True while the backend is calibrating. False before setup. */
  bool is_calibrating() const;
  /**
   * Reserve the station while acknowledging and applying a Wi-Fi update.
   * Returns an empty handle during raw collection or another reservation.
   * Keep the handle until the update has been handed to the Wi-Fi owner, or
   * discard it if the response could not be delivered. Raw collection can
   * start again when the last copy is released.
   */
  [[nodiscard]] std::shared_ptr<void> try_reserve_wifi_update();
  /** True while a Wi-Fi update holds the station before raw capture can start. */
  bool wifi_update_pending() const { return !wifi_update_reservation_.expired(); }
  /**
   * Enter transient raw collection through the active sensing backend.
   *
   * The callback runs synchronously in the Wi-Fi CSI capture context, not from
   * `loop()`. It must remain bounded, non-blocking, and allocation-free. Copy
   * any bytes needed after the callback returns; the packet view and its CSI
   * buffer expire with the call. See `raw_csi_packet_callback_t` for the return
   * convention.
   *
   * @param callback Capture-context packet consumer. Must not be `nullptr`.
   * @param context Opaque caller-owned value passed to every callback. The
   *        caller must keep it valid until collection stops.
   * @return false before setup, without raw-CSI capability, with a null callback,
   *         while disarmed or disconnected, during a Wi-Fi update, recovery,
   *         or another capture transition, or if capture fails to start.
   *         A failed start can already have cancelled a calibration.
   */
  bool start_raw_collection(raw_csi_packet_callback_t callback, void *context);
  /** Leave transient raw collection and restore the prior armed state. */
  bool stop_raw_collection(RawCsiStopReason reason = RawCsiStopReason::REQUESTED);
  /** Current transient backend operation. */
  RuntimeOperationState operation_state() const;
  /**
   * Erase the sensing controls saved by earlier setter calls.
   *
   * Removes the traffic generator mode, raw destination MAC, CSI sample
   * spacing, motion hits, and detector saved under
   * `RuntimeConfig::persist_runtime_overrides`, whether or not persistence is
   * enabled now, so the next `setup()` uses the configuration you pass. The
   * running session keeps its current values. Requires initialized NVS.
   *
   * @return false when NVS cannot be opened or an erase fails.
   */
  bool clear_persisted_overrides();

 private:
  void on_motion_state_changed(const RuntimeSnapshot &snapshot) override;
  void on_periodic_update(const RuntimeSnapshot &snapshot, uint32_t csi_accepted) override;
  void on_threshold_changed(const RuntimeSnapshot &snapshot) override;
  void on_detector_changed(const RuntimeSnapshot &snapshot) override;
  void on_calibration_started(const RuntimeSnapshot &snapshot) override;
  void on_calibration_finished(const RuntimeSnapshot &snapshot, bool success) override;
  void on_live_telemetry(const RuntimeSnapshot &snapshot) override;
  void on_runtime_fault(const char *message) override;

  void cache_snapshot_(const RuntimeSnapshot &snapshot);
  using ObserverCall = std::function<void(IRuntimeListener &)>;
  void flush_observer_();
  void notify_calibration_change_();
  void adopt_effective_threshold_(float threshold);
  void adopt_effective_detector_(DetectionAlgorithm algorithm);
  void begin_callback_();
  void end_callback_();
  template <typename Call>
  void notify_(Call &&call);
  void apply_deferred_shutdown_();
  void shutdown_(bool notify_listener);

  RuntimeConfig config_{};
  RuntimeConfig active_config_{};
  RuntimeSnapshot snapshot_{};
  RuntimeCapabilities capabilities_{};
  // Traffic sources outlive each backend. A generator worker still inside a
  // socket call after shutdown() keeps a valid owner, and the next backend's
  // start waits for it. Declared before runtime_ so it is destroyed after it.
  std::unique_ptr<RuntimeTrafficSources> traffic_sources_;
  std::unique_ptr<IEspectreRuntime> runtime_;
  SensingLoopBudget *loop_budget_{nullptr};
  IRuntimeListener *listener_{nullptr};
  IRuntimeListener *observer_{nullptr};
  const ObserverCall *pending_observer_{nullptr};
  bool setup_complete_{false};
  std::weak_ptr<void> wifi_update_reservation_;
  // The session's threshold came from RUNTIME_THRESHOLD_DETECTOR_DEFAULT and no
  // setter has replaced it, so shutdown() returns the staged value to it.
  bool threshold_follows_detector_{false};
  bool last_sensing_ready_{false};
  uint32_t notified_calibration_id_{0U};
  uint8_t traffic_update_depth_{0U};
  bool services_armed_{true};
  bool live_telemetry_enabled_{true};
  uint8_t callback_depth_{0U};
  uint64_t callback_started_us_{0U};
  uint64_t callback_sink_us_{0U};
  bool shutdown_requested_{false};
  bool shutting_down_{false};
};

}  // namespace espectre

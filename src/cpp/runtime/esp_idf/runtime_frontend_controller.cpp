/*
 * ESPectre - Runtime Frontend Controller
 *
 * Owns runtime lifecycle and exposes a frontend-friendly control surface.
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#include "runtime_frontend_controller.h"

#include "core/espectre_log.h"
#include "esp_err.h"
#include "esp_idf_runtime.h"
#include "runtime/runtime_config_utils.h"
#include "runtime/runtime_config_validation.h"
#include "runtime/runtime_time.h"
#include "runtime_detector_store.h"
#include "runtime_guest_access.h"
#include "runtime_motion_hits_store.h"
#include "runtime_performance_diagnostics.h"
#include "runtime_traffic_mode_store.h"
#include "traffic_generator_service.h"
#include "wifi_lifecycle.h"

#include <algorithm>
#include <cstdint>
#include <new>

namespace espectre {

namespace {

static const char *const TAG = "espectre.runtime";
static constexpr SelectedSubcarriers SELECTED_SUBCARRIERS = make_default_subcarriers();

}  // namespace

// Traffic sources that outlive each backend, so a generator worker still
// inside a socket call after shutdown() keeps a valid owner.
struct RuntimeTrafficSources {
  TrafficGeneratorService generator;
  UDPListener ingress;
};

RuntimeFrontendController::RuntimeFrontendController() = default;

// Both sinks run inside one callback bracket. Keep the pending call on the
// stack and borrow the closure so even a large capture needs no allocation.
template <typename Call>
void RuntimeFrontendController::notify_(Call &&call) {
  if (listener_ == nullptr && observer_ == nullptr) {
    return;
  }
  begin_callback_();
  flush_observer_();
  const ObserverCall pending = std::cref(call);
  if (observer_) pending_observer_ = &pending;
  if (listener_) call(*listener_);
  flush_observer_();
  end_callback_();
}

// Observers can read live state when serializing an event. Deliver it before
// an inline command from the listener changes that state.
void RuntimeFrontendController::flush_observer_() {
  const auto *pending = pending_observer_;
  pending_observer_ = nullptr;
  if (pending && observer_) (*pending)(*observer_);
}

// The listener may already be partly destroyed, so scope exit sends no callback.
RuntimeFrontendController::~RuntimeFrontendController() {
  shutdown_(false);
  RuntimeGuestAccess::release_(this);
}

const SelectedSubcarriers &RuntimeFrontendController::subcarriers() const { return SELECTED_SUBCARRIERS; }

bool RuntimeFrontendController::set_config(const RuntimeConfig &config) {
  if (runtime_) {
    ESPECTRE_LOGW(TAG, "Ignored set_config() while the runtime is set up; call shutdown() first");
    return false;
  }
  config_ = config;
  snapshot_.threshold = runtime_effective_threshold(config_.detection_algorithm, config_.threshold);
  return true;
}

bool RuntimeFrontendController::setup(IRuntimeListener *listener) {
  if (shutting_down_ || shutdown_requested_) return false;
  if (runtime_) return setup_complete_;

  const RuntimeConfigError config_error = validate_runtime_config(config_);
  if (config_error != RuntimeConfigError::NONE) {
    const char *message = runtime_config_error_message(config_error);
    ESPECTRE_LOGE(TAG, "Rejected runtime configuration: %s", message);
    if (listener != nullptr) {
      listener->on_runtime_fault(message);
    }
    return false;
  }

  const bool threshold_follows_detector = config_.threshold == RUNTIME_THRESHOLD_DETECTOR_DEFAULT;
  active_config_ = config_;
  active_config_.threshold =
      runtime_effective_threshold(active_config_.detection_algorithm, active_config_.threshold);
  if (traffic_sources_ == nullptr) {
    traffic_sources_.reset(new (std::nothrow) RuntimeTrafficSources());
  }
  auto *backend = traffic_sources_ != nullptr
                      ? new (std::nothrow) EspIdfRuntime(active_config_, traffic_sources_->generator,
                                                         traffic_sources_->ingress, snapshot_)
                      : nullptr;
  if (backend == nullptr) {
    constexpr const char *message = "Failed to allocate runtime backend";
    ESPECTRE_LOGE(TAG, "%s", message);
    if (listener != nullptr) {
      listener->on_runtime_fault(message);
    }
    return false;
  }
  listener_ = listener;
  if (loop_budget_) backend->set_loop_budget(*loop_budget_);
  runtime_.reset(backend);
  runtime_->set_listener(this);
  runtime_->set_services_armed(services_armed_);
  runtime_->set_live_telemetry_enabled(live_telemetry_enabled_);
  if (!runtime_->setup()) {
    runtime_.reset();
    listener_ = nullptr;
    apply_deferred_shutdown_();
    return false;
  }

  active_config_ = backend->effective_config();
  config_ = active_config_;
  threshold_follows_detector_ = threshold_follows_detector;
  snapshot_ = runtime_->get_snapshot();
  last_sensing_ready_ = snapshot_.ready_to_publish;
  notified_calibration_id_ = snapshot_.calibrating ? snapshot_.calibration_id : 0U;
  capabilities_ = runtime_->get_capabilities();
  setup_complete_ = true;
  RuntimeGuestAccess::offer_(this);
  apply_deferred_shutdown_();
  return setup_complete_;
}

bool RuntimeFrontendController::set_observer(IRuntimeListener *observer) {
  if (observer != nullptr && observer_ != nullptr && observer_ != observer) {
    return false;
  }
  if (observer != observer_) pending_observer_ = nullptr;
  observer_ = observer;
  return true;
}

bool RuntimeFrontendController::traffic_allows_radio_work() const {
  if (runtime_ != nullptr) {
    return runtime_->traffic_allows_radio_work();
  }
  // The generator outlives the backend. A sender still inside a socket call
  // keeps station reconfigure and scan parked after shutdown(); as in the
  // runtime, a worker that has not been stopped does not.
  if (traffic_sources_ == nullptr) {
    return true;
  }
  const TrafficGeneratorService &generator = traffic_sources_->generator;
  return generator.is_quiescent() || generator.has_live_worker();
}

bool RuntimeFrontendController::wifi_scan_allowed() const {
  return traffic_allows_radio_work() && !WiFiLifecycleManager::csi_receive_path_refresh_active();
}

void RuntimeFrontendController::hold_pending_traffic_restart(bool hold) {
  if (runtime_ != nullptr) {
    runtime_->hold_pending_traffic_restart(hold);
  }
}

void RuntimeFrontendController::loop() {
  flush_observer_();
  if (!runtime_ && traffic_sources_ != nullptr) {
    // Reap a worker that outlived the last backend, between shutdown and setup.
    traffic_sources_->generator.loop();
  }
  if (runtime_) {
    runtime_->loop();
    cache_snapshot_(runtime_->get_snapshot());
    notify_calibration_change_();
    if (snapshot_.ready_to_publish != last_sensing_ready_) {
      last_sensing_ready_ = snapshot_.ready_to_publish;
      notify_([this](IRuntimeListener &sink) { sink.on_sensing_readiness_changed(snapshot_); });
    }
  }
  apply_deferred_shutdown_();
}

void RuntimeFrontendController::shutdown() { shutdown_(true); }

void RuntimeFrontendController::shutdown_(bool notify_listener) {
  if (callback_depth_ > 0U) {
    shutdown_requested_ = true;
    return;
  }
  shutting_down_ = true;
  if (runtime_) {
    if (!notify_listener) runtime_->set_listener(nullptr);
    runtime_->shutdown();
    runtime_.reset();
  }
  // A detector staged for the next setup must get its own default, not this
  // session's resolved or calibrated value; a staged threshold is kept.
  if (threshold_follows_detector_ && config_.threshold == active_config_.threshold) {
    config_.threshold = RUNTIME_THRESHOLD_DETECTOR_DEFAULT;
  }
  threshold_follows_detector_ = false;
  const bool was_ready = last_sensing_ready_;
  setup_complete_ = false;
  capabilities_ = {};
  snapshot_.motion_state = MotionState::IDLE;
  if (snapshot_.calibrating) snapshot_.calibration_result = CalibrationResult::CANCELLED;
  snapshot_.calibrating = false;
  snapshot_.calibration_packets = 0U;
  snapshot_.calibration_target_packets = 0U;
  snapshot_.ready_to_publish = false;
  last_sensing_ready_ = false;
  if (notify_listener) notify_calibration_change_();
  // Close the availability edge the listener saw; shutdown is already underway.
  if (notify_listener && was_ready) {
    notify_([this](IRuntimeListener &sink) { sink.on_sensing_readiness_changed(snapshot_); });
  }
  listener_ = nullptr;
  shutdown_requested_ = false;
  shutting_down_ = false;
}

void RuntimeFrontendController::set_services_armed(bool armed) {
  flush_observer_();
  services_armed_ = armed;
  if (shutting_down_) return;
  if (runtime_ && runtime_->operation_state() == RuntimeOperationState::RAW_COLLECTION) {
    runtime_->set_services_armed(armed);
    ESPECTRE_LOGI(TAG, "Deferred sensing mutation until raw collection stops");
    return;
  }
  if (runtime_) {
    runtime_->set_services_armed(armed);
    snapshot_ = runtime_->get_snapshot();
    notify_calibration_change_();
  }
  apply_deferred_shutdown_();
}

void RuntimeFrontendController::set_live_telemetry_enabled(bool enabled) {
  flush_observer_();
  live_telemetry_enabled_ = enabled;
  if (runtime_) {
    runtime_->set_live_telemetry_enabled(enabled);
  }
  apply_deferred_shutdown_();
}

void RuntimeFrontendController::quiesce() {
  set_live_telemetry_enabled(false);
  if (runtime_ && runtime_->operation_state() == RuntimeOperationState::RAW_COLLECTION) {
    set_services_armed(false);
    if (!stop_raw_collection(RawCsiStopReason::SHUTDOWN)) {
      ESPECTRE_LOGE(TAG, "Failed to stop raw collection while quiescing the runtime");
    }
    return;
  }
  set_services_armed(false);
}

bool RuntimeFrontendController::set_threshold(float threshold) {
  flush_observer_();
  const RuntimeConfig &effective_config = runtime_ ? active_config_ : config_;
  if (!validate_runtime_threshold_for_algorithm(threshold, effective_config.detection_algorithm)) {
    return false;
  }
  if (runtime_) {
    // A listener can select another detector while applying this edit.
    const bool followed_detector = threshold_follows_detector_;
    threshold_follows_detector_ = false;
    if (!capabilities_.supports_runtime_threshold_updates ||
        !runtime_->set_threshold(threshold)) {
      threshold_follows_detector_ = followed_detector;
      apply_deferred_shutdown_();
      return false;
    }
    snapshot_.threshold = runtime_->get_snapshot().threshold;
    adopt_effective_threshold_(snapshot_.threshold);
  } else {
    config_.threshold = threshold;
    snapshot_.threshold = threshold;
  }
  apply_deferred_shutdown_();
  return true;
}

bool RuntimeFrontendController::set_motion_hits(uint8_t motion_on_hits, uint8_t motion_off_hits) {
  flush_observer_();
  if (!motion_hits_valid(motion_on_hits, motion_off_hits, effective_config().motion_hits_max)) {
    return false;
  }
  // Keep the next setup valid if it has a narrower limit than the active runtime.
  const bool staged_motion_on_hits = runtime_ &&
      (config_.motion_on_hits != active_config_.motion_on_hits || motion_on_hits > config_.motion_hits_max);
  const bool staged_motion_off_hits = runtime_ &&
      (config_.motion_off_hits != active_config_.motion_off_hits || motion_off_hits > config_.motion_hits_max);
  if (runtime_) {
    if (!capabilities_.supports_runtime_motion_hits_updates ||
        !runtime_->set_motion_hits(motion_on_hits, motion_off_hits)) {
      apply_deferred_shutdown_();
      return false;
    }
  }
  if (!staged_motion_on_hits) config_.motion_on_hits = motion_on_hits;
  if (!staged_motion_off_hits) config_.motion_off_hits = motion_off_hits;
  if (runtime_) {
    active_config_.motion_on_hits = motion_on_hits;
    active_config_.motion_off_hits = motion_off_hits;
  }
  apply_deferred_shutdown_();
  return true;
}

bool RuntimeFrontendController::set_traffic_generator_mode(TrafficGeneratorMode mode) {
  flush_observer_();
  const RuntimeConfig &effective_config = runtime_ ? active_config_ : config_;
  if (!runtime_capture_profile_supports_traffic(effective_config.csi_capture_policy, mode)) {
    return false;
  }
  if (!runtime_traffic_generator_mode_supported(mode)) {
    return false;
  }
  const bool staged_for_next_setup =
      runtime_ && config_.traffic_generator_mode != active_config_.traffic_generator_mode;
  ++traffic_update_depth_;
  const bool applied = !runtime_ ||
      (capabilities_.supports_traffic_control && runtime_->set_traffic_generator_mode(mode));
  --traffic_update_depth_;
  if (applied) {
    if (!staged_for_next_setup) config_.traffic_generator_mode = mode;
    if (runtime_) active_config_.traffic_generator_mode = mode;
  }
  if (runtime_) {
    // A failed write can also restart calibration during rollback.
    cache_snapshot_(runtime_->get_snapshot());
    notify_calibration_change_();
  }
  apply_deferred_shutdown_();
  return applied;
}

bool RuntimeFrontendController::set_traffic_generator_target_mac(const std::string &requested_target) {
  flush_observer_();
  const std::string target = canonical_traffic_generator_target_mac(requested_target);
  if (!validate_traffic_generator_target_mac(target)) return false;
  const bool staged_for_next_setup = runtime_ &&
      config_.traffic_generator_target_mac != active_config_.traffic_generator_target_mac;
  ++traffic_update_depth_;
  const bool applied = !runtime_ ||
      (capabilities_.supports_traffic_target_mac && runtime_->set_traffic_generator_target_mac(target));
  --traffic_update_depth_;
  if (applied) {
    if (!staged_for_next_setup) config_.traffic_generator_target_mac = target;
    if (runtime_) active_config_.traffic_generator_target_mac = target;
  }
  if (runtime_) {
    cache_snapshot_(runtime_->get_snapshot());
    notify_calibration_change_();
  }
  apply_deferred_shutdown_();
  return applied;
}

bool RuntimeFrontendController::set_csi_sample_spacing(TemporalCsiSpacing spacing) {
  flush_observer_();
  if (!runtime_csi_sample_spacing_valid(spacing)) return false;
  const bool staged_for_next_setup = runtime_ &&
      config_.csi_sample_spacing != active_config_.csi_sample_spacing;
  if (runtime_ && (!capabilities_.supports_csi_sample_spacing ||
                   !runtime_->set_csi_sample_spacing(spacing))) {
    apply_deferred_shutdown_();
    return false;
  }
  if (!staged_for_next_setup) config_.csi_sample_spacing = spacing;
  if (runtime_) {
    active_config_.csi_sample_spacing = spacing;
    // A spacing change starts a new presence window immediately.
    cache_snapshot_(runtime_->get_snapshot());
  }
  apply_deferred_shutdown_();
  return true;
}

bool RuntimeFrontendController::set_detection_algorithm(DetectionAlgorithm algorithm) {
  flush_observer_();
  if (!runtime_detection_algorithm_valid(algorithm)) {
    return false;
  }
  if (runtime_) {
    if (!capabilities_.supports_runtime_detector_selection ||
        !runtime_->set_detection_algorithm(algorithm)) {
      apply_deferred_shutdown_();
      return false;
    }
    snapshot_ = runtime_->get_snapshot();
    adopt_effective_detector_(parse_detection_algorithm(snapshot_.detector_name));
    adopt_effective_threshold_(snapshot_.threshold);
  } else {
    config_.detection_algorithm = algorithm;
    config_.threshold = runtime_default_threshold(algorithm);
    snapshot_.threshold = config_.threshold;
    snapshot_.detector_name = detection_algorithm_name(algorithm);
  }
  apply_deferred_shutdown_();
  return true;
}

bool RuntimeFrontendController::validate_control_update(const RuntimeControlUpdate &update,
                                                        std::string *message) const {
  const auto reject = [message](const char *reason) {
    if (message != nullptr) *message = reason;
    return false;
  };
  if (runtime_) {
    if (runtime_->operation_state() == RuntimeOperationState::RAW_COLLECTION) {
      return reject("mutation is unavailable during raw CSI collection");
    }
    if ((update.has_detection_algorithm && !capabilities_.supports_runtime_detector_selection) ||
        (update.has_threshold && !capabilities_.supports_runtime_threshold_updates) ||
        (update.has_motion_hits && !capabilities_.supports_runtime_motion_hits_updates) ||
        (update.has_traffic_generator_mode && !capabilities_.supports_traffic_control) ||
        (update.has_traffic_generator_target_mac && !capabilities_.supports_traffic_target_mac) ||
        (update.has_csi_sample_spacing && !capabilities_.supports_csi_sample_spacing)) {
      return reject("sensing control is unsupported by the active runtime");
    }
    if (update.has_traffic_generator_target_mac &&
        traffic_target_mac_is_station(update.traffic_generator_target_mac)) {
      return reject("raw destination cannot be this device's MAC");
    }
  }
  const RuntimeConfig &effective_config = runtime_ ? active_config_ : config_;
  const RuntimeConfig updated_config = apply_runtime_control_update(effective_config, update);
  // Explicit control thresholds follow the setter contract, which excludes
  // the detector-default sentinel accepted by the setup configuration.
  if (update.has_threshold &&
      !validate_runtime_threshold_for_algorithm(update.threshold, updated_config.detection_algorithm)) {
    return reject(runtime_config_error_message(RuntimeConfigError::SEGMENTATION_THRESHOLD));
  }
  if (update.has_motion_hits &&
      !motion_hits_valid(update.motion_on_hits, update.motion_off_hits, effective_config.motion_hits_max)) {
    return reject(runtime_config_error_message(RuntimeConfigError::MOTION_HITS));
  }
  const RuntimeConfigError error = validate_runtime_config(updated_config);
  // A staged configuration can already be invalid before setup; report only
  // errors this update introduces, and let the setters check the rest.
  if (error == RuntimeConfigError::NONE || error == validate_runtime_config(effective_config)) {
    return true;
  }
  return reject(runtime_config_error_message(error));
}

bool RuntimeFrontendController::trigger_recalibration() {
  flush_observer_();
  if (!capabilities_.supports_manual_recalibration || !runtime_) {
    return false;
  }
  const bool started = runtime_->trigger_recalibration();
  cache_snapshot_(runtime_->get_snapshot());
  apply_deferred_shutdown_();
  return started;
}

bool RuntimeFrontendController::is_calibrating() const {
  return runtime_ != nullptr && runtime_->is_calibrating();
}

std::shared_ptr<void> RuntimeFrontendController::try_reserve_wifi_update() {
  if (wifi_update_pending() || operation_state() == RuntimeOperationState::RAW_COLLECTION) {
    return {};
  }
  auto reservation = std::make_shared<char>();
  wifi_update_reservation_ = reservation;
  return reservation;
}

bool RuntimeFrontendController::start_raw_collection(raw_csi_packet_callback_t callback,
                                                     void *context) {
  flush_observer_();
  if (!runtime_ || !capabilities_.supports_raw_csi || callback == nullptr || wifi_update_pending()) {
    return false;
  }
  const bool started = runtime_->start_raw_collection(callback, context);
  if (started) {
    cache_snapshot_(runtime_->get_snapshot());
  }
  apply_deferred_shutdown_();
  return started;
}

bool RuntimeFrontendController::stop_raw_collection(RawCsiStopReason reason) {
  flush_observer_();
  if (!runtime_ || runtime_->operation_state() != RuntimeOperationState::RAW_COLLECTION) {
    return false;
  }
  const bool stopped = runtime_->stop_raw_collection(reason);
  if (stopped) {
    runtime_->set_services_armed(services_armed_);
    cache_snapshot_(runtime_->get_snapshot());
  }
  apply_deferred_shutdown_();
  return stopped;
}

RuntimeOperationState RuntimeFrontendController::operation_state() const {
  return runtime_ != nullptr ? runtime_->operation_state() : RuntimeOperationState::SENSING;
}

bool RuntimeFrontendController::clear_persisted_overrides() {
  bool cleared = true;
  for (const esp_err_t err : {clear_runtime_traffic_generator_mode(), clear_runtime_traffic_generator_target_mac(),
                              clear_runtime_csi_sample_spacing(), clear_runtime_motion_hits(),
                              clear_runtime_detection_algorithm()}) {
    if (err != ESP_OK) {
      ESPECTRE_LOGW(TAG, "Failed to clear saved sensing controls: %s", esp_err_to_name(err));
      cleared = false;
    }
  }
  return cleared;
}

RuntimeDiagnosticsSnapshot RuntimeFrontendController::diagnostics() const {
  return runtime_ != nullptr ? runtime_->get_diagnostics() : RuntimeDiagnosticsSnapshot{};
}

const RuntimeDiagnosticsSample *RuntimeFrontendController::diagnostics_sample() const {
  return runtime_ != nullptr ? runtime_->get_diagnostics_sample() : nullptr;
}

void RuntimeFrontendController::cache_snapshot_(const RuntimeSnapshot &snapshot) {
  flush_observer_();
  snapshot_ = snapshot;
}

void RuntimeFrontendController::notify_calibration_change_() {
  // The backend can replace a running cycle without a busy edge, or stop
  // capture without a completion callback. A traffic setter may also start
  // calibration synchronously, before effective_config() reflects the write.
  if (traffic_update_depth_ != 0U || snapshot_.calibration_id == 0U) return;
  const bool started = snapshot_.calibration_result == CalibrationResult::RUNNING &&
                       snapshot_.calibration_id != notified_calibration_id_;
  const bool cancelled = snapshot_.calibration_result == CalibrationResult::CANCELLED &&
                         snapshot_.calibration_id == notified_calibration_id_;
  if (!started && !cancelled) return;

  // A listener can issue another command. Commit the edge first and give
  // both recipients the same snapshot even if the cached state changes.
  notified_calibration_id_ = started ? snapshot_.calibration_id : 0U;
  notify_([event = snapshot_, started](IRuntimeListener &sink) {
    if (started) sink.on_calibration_started(event);
    else sink.on_calibration_finished(event, false);
  });
}

void RuntimeFrontendController::adopt_effective_threshold_(float threshold) {
  const bool staged_for_next_setup =
      config_.threshold != active_config_.threshold;
  active_config_.threshold = threshold;
  if (!staged_for_next_setup) {
    config_.threshold = threshold;
  }
}

void RuntimeFrontendController::adopt_effective_detector_(DetectionAlgorithm algorithm) {
  // Commit a switch before its listener can override the new default.
  if (algorithm != active_config_.detection_algorithm) threshold_follows_detector_ = true;
  const bool staged_for_next_setup =
      config_.detection_algorithm != active_config_.detection_algorithm;
  active_config_.detection_algorithm = algorithm;
  if (!staged_for_next_setup) {
    config_.detection_algorithm = algorithm;
  }
}

void RuntimeFrontendController::begin_callback_() {
  if (callback_depth_++ == 0U) {
    callback_started_us_ = monotonic_now_us();
    callback_sink_us_ = detail::log_sink_total_us();
  }
}

void RuntimeFrontendController::end_callback_() {
  if (callback_depth_ > 0U && --callback_depth_ == 0U) {
    // Listener time excludes the log sink, so a callback that logs is not
    // counted both as listener work and as sink work.
    const uint64_t elapsed_us = monotonic_now_us() - callback_started_us_;
    const uint64_t sink_now_us = detail::log_sink_total_us();
    const uint64_t sink_us = sink_now_us >= callback_sink_us_ ? sink_now_us - callback_sink_us_ : 0U;
    const uint64_t listener_us = elapsed_us > sink_us ? elapsed_us - sink_us : 0U;
    RuntimeLoopStepTimer::record_listener_time(
        static_cast<uint32_t>(std::min<uint64_t>(listener_us, UINT32_MAX)));
  }
}

void RuntimeFrontendController::apply_deferred_shutdown_() {
  if (shutdown_requested_ && callback_depth_ == 0U) {
    shutdown();
  }
}

void RuntimeFrontendController::on_motion_state_changed(const RuntimeSnapshot &snapshot) {
  // An inline command can replace both the backend snapshot and our cache.
  const RuntimeSnapshot event = snapshot;
  cache_snapshot_(event);
  // Stopping capture reports idle motion. A listener can rearm immediately.
  if (event.calibration_result == CalibrationResult::CANCELLED) notify_calibration_change_();
  notify_([&](IRuntimeListener &sink) { sink.on_motion_state_changed(event); });

  // The first ready batch can trigger motion and start raw collection in
  // the same callback. Preserve that rising edge so loop() can close it.
  if (event.ready_to_publish && !last_sensing_ready_ && !snapshot_.ready_to_publish) {
    last_sensing_ready_ = true;
    notify_([&](IRuntimeListener &sink) { sink.on_sensing_readiness_changed(event); });
  }
}

void RuntimeFrontendController::on_periodic_update(const RuntimeSnapshot &snapshot,
                                                   uint32_t csi_accepted) {
  cache_snapshot_(snapshot);
  notify_([&](IRuntimeListener &sink) { sink.on_periodic_update(snapshot, csi_accepted); });
}

void RuntimeFrontendController::on_threshold_changed(const RuntimeSnapshot &snapshot) {
  cache_snapshot_(snapshot);
  adopt_effective_threshold_(snapshot.threshold);
  notify_([&](IRuntimeListener &sink) { sink.on_threshold_changed(snapshot); });
}

void RuntimeFrontendController::on_detector_changed(const RuntimeSnapshot &snapshot) {
  cache_snapshot_(snapshot);
  adopt_effective_detector_(parse_detection_algorithm(snapshot.detector_name));
  adopt_effective_threshold_(snapshot.threshold);
  notify_([&](IRuntimeListener &sink) { sink.on_detector_changed(snapshot); });
}

void RuntimeFrontendController::on_calibration_started(const RuntimeSnapshot &snapshot) {
  cache_snapshot_(snapshot);
  if (snapshot.calibration_id != 0U) {
    notify_calibration_change_();
    return;
  }
  notify_([snapshot](IRuntimeListener &sink) { sink.on_calibration_started(snapshot); });
}

void RuntimeFrontendController::on_calibration_finished(const RuntimeSnapshot &snapshot,
                                                        bool success) {
  // Only a completion of the still-running cycle advances the cached state.
  // A preceding threshold callback may have started a new cycle or edited
  // settings in place, including a High Accuracy reset with no cycle ID.
  const bool completes_current = snapshot_.calibrating && snapshot_.calibration_id == snapshot.calibration_id;
  cache_snapshot_(completes_current || !runtime_ ? snapshot : runtime_->get_snapshot());
  adopt_effective_threshold_(snapshot_.threshold);
  if (snapshot.calibration_id == notified_calibration_id_) notified_calibration_id_ = 0U;
  notify_([snapshot, success](IRuntimeListener &sink) { sink.on_calibration_finished(snapshot, success); });
}

void RuntimeFrontendController::on_live_telemetry(const RuntimeSnapshot &snapshot) {
  cache_snapshot_(snapshot);
  adopt_effective_threshold_(snapshot.threshold);
  notify_([&](IRuntimeListener &sink) { sink.on_live_telemetry(snapshot); });
}

void RuntimeFrontendController::on_runtime_fault(const char *message) {
  notify_([&](IRuntimeListener &sink) { sink.on_runtime_fault(message); });
}

}  // namespace espectre

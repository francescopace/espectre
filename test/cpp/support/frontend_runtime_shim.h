/*
 * ESPectre - Frontend Runtime Shim
 *
 * Host-side shim that exposes a configurable runtime to frontend tests.
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#pragma once

#include "runtime_capabilities.h"
#include "runtime_diagnostics.h"
#include "runtime_events.h"
#include "runtime_config.h"
#include "runtime_snapshot.h"

namespace espectre {

class EspIdfRuntime;

namespace frontend_runtime_shim {

/**
 * What the real sensing runtime declares in its constructor.
 *
 * RuntimeCapabilities defaults every flag to false so a runtime has to declare
 * what it offers; the shim has to mirror the declaration rather than inherit
 * those defaults, or the frontend tests would exercise a runtime that supports
 * nothing. Detector selection stays false here because the real runtime derives
 * it from the config, and the shim does the same in its constructor.
 */
inline RuntimeCapabilities sensing_runtime_capabilities() {
  RuntimeCapabilities capabilities{};
  capabilities.supports_runtime_threshold_updates = true;
  capabilities.supports_runtime_motion_hits_updates = true;
  capabilities.supports_manual_recalibration = true;
  capabilities.supports_live_telemetry = true;
  capabilities.supports_extended_diagnostics = true;
  capabilities.supports_traffic_control = true;
  return capabilities;
}

struct State {
  bool setup_result{true};
  bool override_config_on_setup{false};
  RuntimeConfig setup_config{};
  RuntimeSnapshot snapshot{};
  RuntimeDiagnosticsSnapshot diagnostics{};
  RuntimeDiagnosticsSample diagnostics_sample{};
  RuntimeCapabilities capabilities{sensing_runtime_capabilities()};
  bool shutdown_called{false};
  int loop_calls{0};
  int set_threshold_calls{0};
  float last_threshold{0.0f};
  int set_motion_hits_calls{0};
  uint8_t last_motion_on_hits{RUNTIME_MOTION_ON_HITS_DEFAULT};
  uint8_t last_motion_off_hits{RUNTIME_MOTION_OFF_HITS_DEFAULT};
  int set_traffic_generator_mode_calls{0};
  TrafficGeneratorMode last_traffic_generator_mode{TrafficGeneratorMode::PING};
  int set_csi_sample_spacing_calls{0};
  int set_detector_calls{0};
  DetectionAlgorithm last_detector{DetectionAlgorithm::LIGHTWEIGHT};
  int trigger_recalibration_calls{0};
  bool calibrating{false};
  bool services_armed{true};
  int set_services_armed_calls{0};
  bool live_telemetry_enabled{true};
  int set_live_telemetry_enabled_calls{0};
  bool apply_snapshot_on_next_loop{false};
  bool emit_motion_on_next_loop{false};
  bool emit_threshold_on_next_loop{false};
  IRuntimeListener *last_listener{nullptr};
  EspIdfRuntime *last_instance{nullptr};
};

extern State state;

void reset();

// Snapshot the runtime delivers with live telemetry for one evaluation.
inline RuntimeSnapshot live_telemetry_snapshot(float movement, float threshold) {
  RuntimeSnapshot snapshot = state.snapshot;
  snapshot.movement_metric = movement;
  snapshot.threshold = threshold;
  return snapshot;
}

}  // namespace frontend_runtime_shim

}  // namespace espectre

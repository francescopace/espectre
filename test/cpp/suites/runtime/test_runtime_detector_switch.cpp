/*
 * ESPectre - Runtime Detector Switch Unit Tests
 *
 * Unit tests for Runtime Detector Switch.
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#include "test_harness.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <vector>

#define private public
#define protected public
#include "esp_idf_runtime.h"
#include "runtime_frontend_controller.h"
#undef protected
#undef private

#include "esp_timer.h"
#include "freertos/task.h"
#include "lwip/sockets.h"
#include "csi_format.h"
#include "csi_frame_identity.h"
#include "core/lightweight_detector.h"
#include "csi_traffic_fakes.h"
#include "nvs.h"
#include "runtime_detector_store.h"
#include "runtime_motion_hits_store.h"
#include "runtime_traffic_mode_store.h"
#include "runtime_config_utils.h"
#include "frontend_ha_mqtt_helpers.h"
#include "wifi_csi_interface.h"

using namespace espectre;
using namespace espectre::test;

namespace {
bool reject_calibrator_allocation = false;
}

void *operator new(std::size_t size, const std::nothrow_t &) noexcept {
  if (reject_calibrator_allocation && size == sizeof(StartupThresholdCalibrator)) return nullptr;
  try {
    return ::operator new(size);
  } catch (...) {
    return nullptr;
  }
}

namespace {

class DetectorListener : public IRuntimeListener {
 public:
  void on_detector_changed(const RuntimeSnapshot &snapshot) override {
    detector_changes++;
    last_detector = snapshot.detector_name;
  }
  void on_threshold_changed(const RuntimeSnapshot &snapshot) override {
    threshold_changes++;
    last_threshold = snapshot.threshold;
  }
  void on_calibration_started(const RuntimeSnapshot &snapshot) override {
    calibration_starts++;
    last_start = snapshot;
  }
  void on_calibration_finished(const RuntimeSnapshot &snapshot, bool success) override {
    calibration_finishes++;
    last_calibration_success = success;
    last_finish = snapshot;
  }
  void on_runtime_fault(const char *) override { faults++; }

  void on_live_telemetry(const RuntimeSnapshot &) override { live_updates++; }

  int live_updates{0};
  int detector_changes{0};
  int threshold_changes{0};
  int calibration_starts{0};
  int calibration_finishes{0};
  int faults{0};
  std::string last_detector;
  float last_threshold{0.0f};
  bool last_calibration_success{true};
  RuntimeSnapshot last_start{};
  RuntimeSnapshot last_finish{};
};

void assert_calibration(const RuntimeSnapshot &snapshot, uint32_t id, const char *reason, const char *result) {
  TEST_ASSERT_EQUAL(id, snapshot.calibration_id);
  TEST_ASSERT_EQUAL_STRING(reason, calibration_reason_name(snapshot.calibration_reason));
  TEST_ASSERT_EQUAL_STRING(result, calibration_result_name(snapshot.calibration_result));
  TEST_ASSERT_EQUAL(snapshot.calibration_result == CalibrationResult::RUNNING, snapshot.calibrating);
}

bool accept_raw_packet(void *, const RawCsiPacketView &) { return true; }

class FailingCaptureStop : public WiFiCSIReal {
 public:
  esp_err_t set_csi(bool enable) override {
    if (!enable && stop_failures_remaining > 0) {
      --stop_failures_remaining;
      return ESP_FAIL;
    }
    return WiFiCSIReal::set_csi(enable);
  }
  int stop_failures_remaining{0};
};

// A real generator whose worker runs only when the test lets it exit.
unsigned traffic_sockets_opened = 0U;
int last_traffic_socket = -1;
unsigned traffic_delay_calls = 0U;

int open_test_socket(int, int, int) {
  ++traffic_sockets_opened;
  last_traffic_socket = open("/dev/null", O_RDWR);
  return last_traffic_socket;
}

bool socket_is_open(int sock) { return fcntl(sock, F_GETFD) >= 0; }

void count_traffic_delay() { ++traffic_delay_calls; }

void run_pending_traffic_task() {
  const auto function = g_freertos_task_mock.pending_function;
  g_freertos_task_mock.pending_function = nullptr;
  if (function != nullptr) function(g_freertos_task_mock.pending_argument);
}

void prepare_deferred_traffic_task() {
  traffic_sockets_opened = 0U;
  last_traffic_socket = -1;
  traffic_delay_calls = 0U;
  g_freertos_task_mock = {};
  g_freertos_task_mock.defer_execution = true;
  g_lwip_socket_mock_factory = open_test_socket;
}

// Shuts the runtime down and lets its last worker exit and be reaped, also
// when an assertion leaves the test early. The generator's destructor waits
// for its worker, and the mock runs that worker only when told to.
struct DeferredTrafficTaskScope {
  DeferredTrafficTaskScope(EspIdfRuntime &owner, TrafficGeneratorService &traffic)
      : runtime(owner), generator(traffic) {}
  ~DeferredTrafficTaskScope() {
    runtime.shutdown();
    run_pending_traffic_task();
    generator.loop();
    g_freertos_task_mock = {};
    g_lwip_socket_mock_factory = nullptr;
  }
  EspIdfRuntime &runtime;
  TrafficGeneratorService &generator;
};

// The same guarantee for a controller that owns its traffic generator.
struct ControllerTrafficTaskScope {
  explicit ControllerTrafficTaskScope(RuntimeFrontendController &owner) : controller(owner) {}
  ~ControllerTrafficTaskScope() {
    g_freertos_delay_hook = nullptr;
    controller.shutdown();
    run_pending_traffic_task();
    controller.loop();
    g_freertos_task_mock = {};
    g_lwip_socket_mock_factory = nullptr;
  }
  RuntimeFrontendController &controller;
};

void use_sensing_protocols() {
  g_esp_wifi_mock.protocol_bitmap = WIFI_PROTOCOL_11B | WIFI_PROTOCOL_11G | WIFI_PROTOCOL_11N;
  g_esp_wifi_mock.protocols.ghz_2g = g_esp_wifi_mock.protocol_bitmap;
  g_esp_wifi_mock.protocols.ghz_5g = WIFI_PROTOCOL_11A | WIFI_PROTOCOL_11N | WIFI_PROTOCOL_11AC;
}

void set_ht20_metadata(wifi_csi_info_t &info) {
#if CONFIG_SOC_WIFI_HE_SUPPORT
  info.rx_ctrl.cur_bb_format = RX_BB_FORMAT_HT;
  info.rx_ctrl.rx_channel_estimate_info_vld = 1;
#else
  info.rx_ctrl.sig_mode = 1;
#endif
}

// Each callback counts even when its packet cannot enter the detector.
void deliver_csi_callbacks(int count) {
  for (int i = 0; i < count; ++i) {
    g_esp_wifi_mock.csi_callback(g_esp_wifi_mock.csi_callback_context, nullptr);
  }
}

void complete_csi_receive_path_refresh(EspIdfRuntime &runtime) {
  TEST_ASSERT_TRUE(runtime.csi_receive_path_refresh_in_progress_);
  wifi_event_sta_scan_done_t event{};
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_SCAN_DONE, &event);
  TEST_ASSERT_EQUAL(ESP_OK, runtime.wifi_lifecycle_.process_pending_events());
  TEST_ASSERT_FALSE(runtime.csi_receive_path_refresh_in_progress_);
}

#if defined(CONFIG_IDF_TARGET_ESP32C6) && CONFIG_IDF_TARGET_ESP32C6
constexpr bool kSupportsWifiRaw = false;
#else
constexpr bool kSupportsWifiRaw = true;
#endif

}  // namespace

void setUp(void) {
  reject_calibrator_allocation = false;
  nvs_mock_reset();
  esp_timer_mock::reset();
  esp_event_mock_reset();
  esp_netif_mock_reset();
  g_esp_netif_mock.ip_addr = 0U;
  esp_wifi_mock_reset();
}
void tearDown(void) {}

void test_runtime_healthy_startup_does_not_scan_even_when_csi_is_rejected(void) {
  for (const bool already_connected : {false, true}) {
    esp_event_mock_reset();
    esp_netif_mock_reset();
    esp_wifi_mock_reset();
    g_esp_netif_mock.ip_addr = already_connected ? 0x3701A8C0U : 0U;
    use_sensing_protocols();
    RuntimeConfig config;
    config.detection_algorithm = DetectionAlgorithm::LIGHTWEIGHT;
    FakeCsiTrafficGenerator generator;
    FakeCsiTrafficIngress ingress;
    EspIdfRuntime runtime(config, generator, ingress);
    DetectorListener listener;
    runtime.set_listener(&listener);
    TEST_ASSERT_TRUE(runtime.setup());
    if (already_connected) {
      runtime.loop();
    } else {
      esp_netif_ip_info_t ip{};
      ip.ip.addr = ip.gw.addr = 0x0101A8C0U;
      runtime.on_wifi_connected_(ip);
    }
    TEST_ASSERT_TRUE(g_esp_wifi_mock.csi_enabled);
    TEST_ASSERT_TRUE(generator.is_running());
    TEST_ASSERT_EQUAL(1, listener.calibration_starts);
    TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.scan_start_call_count);
    generator.send_successes = 1U;
    runtime.loop();
    deliver_csi_callbacks(1000);
    generator.send_successes = 1001U;
    esp_timer_mock::advance(1000000);
    runtime.loop();
    TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.scan_start_call_count);
    TEST_ASSERT_FALSE(runtime.csi_receive_path_check_pending_);
    TEST_ASSERT_EQUAL(0U, runtime.csi_pipeline_.accepted_packets_total());
    runtime.shutdown();
  }
}

void test_presence_requires_a_c5_and_accepts_all_supported_rates(void) {
  for (const bool enabled : {false, true}) {
    for (const uint32_t rate : {RUNTIME_CSI_TARGET_PPS_MIN, RUNTIME_CSI_TARGET_PPS_DEFAULT,
                                RUNTIME_CSI_TARGET_PPS_MAX}) {
      RuntimeConfig config;
      config.csi_target_pps = rate;
      config.window_size_ms = RUNTIME_WINDOW_SIZE_MS_MAX;
      if (enabled) config.experimental_presence = true;
      FakeCsiTrafficGenerator generator;
      FakeCsiTrafficIngress ingress;
      EspIdfRuntime runtime(config, generator, ingress);
      TEST_ASSERT_TRUE(runtime.setup());
#if CONFIG_IDF_TARGET_ESP32C5
      TEST_ASSERT_EQUAL(enabled, runtime.get_snapshot().presence_enabled);
#else
      TEST_ASSERT_FALSE(runtime.get_snapshot().presence_enabled);
#endif
      TEST_ASSERT_FALSE(runtime.get_snapshot().presence_known);
      runtime.shutdown();
    }
  }
  RuntimeConfig legacy;
  legacy.experimental_presence = true;
  legacy.csi_capture_policy = CsiCapturePolicy::LLTF;
  FakeCsiTrafficGenerator generator;
  FakeCsiTrafficIngress ingress;
  EspIdfRuntime runtime(legacy, generator, ingress);
  TEST_ASSERT_TRUE(runtime.setup());
#if CONFIG_IDF_TARGET_ESP32C5
  TEST_ASSERT_TRUE(runtime.get_snapshot().presence_enabled);
#else
  TEST_ASSERT_FALSE(runtime.get_snapshot().presence_enabled);
#endif
  TEST_ASSERT_EQUAL_UINT8(0U, runtime.get_snapshot().presence_warmup_s);
  runtime.shutdown();
}

#if CONFIG_IDF_TARGET_ESP32C5
namespace {
void connect_c5(EspIdfRuntime &runtime, uint8_t channel = 48U) {
  g_esp_wifi_mock.current_ap_info.primary = channel;
  esp_netif_ip_info_t ip{};
  ip.ip.addr = 0x3701A8C0U;
  ip.gw.addr = 0x0101A8C0U;
  runtime.on_wifi_connected_(ip);
}

// The same direct Null Data frame is foreign to managed IP traffic and
// valid for external capture, even when the UDP listener is silent.
enum class PeerSignal { PRIMARY, CONTRAST, ZERO, BETWEEN_BINS };
void deliver_vht_peer(unsigned count, uint32_t packet = 0U, PeerSignal signal = PeerSignal::PRIMARY,
                      bool vary_phase = false) {
  uint8_t header[24] = {0x48U};
  int8_t payload[HT20_CSI_LEN_SHORT]{};
  wifi_csi_info_t info{};
  info.hdr = header;
  info.len = sizeof(payload);
  info.rx_ctrl.sig_len = sizeof(header) + 4U;
  info.rx_ctrl.cur_bb_format = RX_BB_FORMAT_VHT;
  info.rx_ctrl.rx_channel_estimate_info_vld = 1U;
  info.rx_ctrl.channel = 48U;
  info.mac[0] = 0x02U;
  std::memcpy(info.dmac, g_esp_wifi_mock.mac, 6);
  std::memcpy(header + 4, info.dmac, 6);
  std::memcpy(header + 10, info.mac, 6);
  if (packet != 0U) info.rx_ctrl.timestamp = 3000000000U + packet * 10000U;
  if (packet != 0U && signal != PeerSignal::ZERO) {
    // MAC and callback clocks have different origins. One direct tone
    // carries a slow oscillation and a smaller alternating noise term.
    for (size_t j = 0U; j < sizeof(payload); j += 2U) payload[j] = 32;
    // At 100 packets/s, 13 cycles/min lies halfway between two native DFT bins.
    const float phase = static_cast<float>(packet) *
                        (signal == PeerSignal::BETWEEN_BINS ? 0.01361356817f : 0.01256637061f);
    const int noise = (packet & 1U) ? 1 : -1;
    if (signal == PeerSignal::CONTRAST) {
      // Exchange energy inside one third, across the first quarter boundary.
      // The primary pair stays constant even though the full profile changes.
      const int amplitude = 5 * (static_cast<int>(std::lround(3.0f * std::sin(phase))) +
                                 noise * (1 + static_cast<int>((packet - 1) / 50 % 3)));
      payload[2 * DEFAULT_SUBCARRIERS[2] - HT20_CSI_LEN_SHORT_LEFT_PAD] = static_cast<int8_t>(32 + amplitude);
      payload[2 * DEFAULT_SUBCARRIERS[3] - HT20_CSI_LEN_SHORT_LEFT_PAD] = static_cast<int8_t>(32 - amplitude);
    } else {
      payload[8] = static_cast<int8_t>(60 + std::lround(14.0f * std::sin(phase)) + noise);
    }
    // A real component on the same tone also modulates phase closure.
    if (vary_phase) payload[9] = static_cast<int8_t>(std::lround(12.0f * std::sin(phase)));
  }
  info.buf = payload;
  for (unsigned i = 0; i < count; ++i) {
    g_esp_wifi_mock.csi_callback(g_esp_wifi_mock.csi_callback_context, &info);
  }
}
void deliver_lltf_ack(uint32_t packet) {
  uint8_t header[10] = {0xD4U};
  std::memcpy(header + 4, g_esp_wifi_mock.mac, 6);
  int8_t payload[LLTF20_CSI_LEN_SHORT]{};
  for (size_t j = 0U; j < sizeof(payload); j += 2U) payload[j] = 32;
  // Compact LLTF starts at centered bin 6. Modulate bin 8 as in the VHT test.
  const float phase = static_cast<float>(packet) * 0.01256637061f;
  payload[4] = static_cast<int8_t>(60 + std::lround(14.0f * std::sin(phase)) + ((packet & 1U) ? 1 : -1));
  wifi_csi_info_t info{};
  info.hdr = header;
  info.buf = payload;
  info.len = sizeof(payload);
  info.rx_ctrl.sig_len = sizeof(header) + 4U;
  info.rx_ctrl.cur_bb_format = RX_BB_FORMAT_11G;
  info.rx_ctrl.rx_channel_estimate_info_vld = 1U;
  info.rx_ctrl.channel = 48U;
  info.rx_ctrl.timestamp = 3000000000U + packet * 10000U;
  csi_station_ack_credit().arm(static_cast<uint32_t>(esp_timer_get_time()));
  g_esp_wifi_mock.csi_callback(g_esp_wifi_mock.csi_callback_context, &info);
}
}  // namespace

void test_c5_presence_receives_shared_amplitudes_from_both_motion_detectors(void) {
  const auto replay = [](DetectionAlgorithm profile, bool vary_phase) {
    esp_timer_mock::reset(10000000, 0);
    esp_wifi_mock_reset();
    RuntimeConfig config;
    config.experimental_presence = true;
    config.detection_algorithm = profile;
    config.traffic_generator_mode = TrafficGeneratorMode::EXTERNAL_HOST;
    FakeCsiTrafficGenerator generator;
    FakeCsiTrafficIngress ingress;
    EspIdfRuntime runtime(config, generator, ingress);
    TEST_ASSERT_TRUE(runtime.setup());
    connect_c5(runtime);
    for (uint32_t slot = 1; slot <= 4010; ++slot) {
      esp_timer_mock::advance(10000);
      deliver_vht_peer(1U, slot, PeerSignal::CONTRAST, vary_phase);
      runtime.loop();
    }
    const auto result = runtime.get_snapshot();
    TEST_ASSERT_TRUE(result.presence_known && result.presence);
    TEST_ASSERT_TRUE(result.presence_score_valid);
    TEST_ASSERT_TRUE(result.presence_score > 2.0f);
    TEST_ASSERT_TRUE(result.presence_wave_valid && result.presence_wave_filtered_valid);
    // Both profiles still estimate 12 cycles/min. Lightweight reports motion
    // here, so a cold primary also needs measurable phase evidence.
    TEST_ASSERT_EQUAL_FLOAT(12.0f, runtime.csi_pipeline_.presence_->recovery_.previous());
    if (!vary_phase && profile == DetectionAlgorithm::LIGHTWEIGHT) {
      TEST_ASSERT_TRUE(runtime.csi_pipeline_.presence_->result_.e.motion);
      TEST_ASSERT_EQUAL_FLOAT(0.0f, result.presence_rates[0]);
    } else {
      TEST_ASSERT_EQUAL_FLOAT(12.0f, result.presence_rates[0]);
    }
    runtime.shutdown();
  };
  for (auto profile : {DetectionAlgorithm::LIGHTWEIGHT, DetectionAlgorithm::HIGH_ACCURACY}) {
    replay(profile, false);
    replay(profile, true);
  }
}

void test_c5_presence_tracks_ht20_vht20_and_lltf_profile_changes(void) {
  esp_wifi_mock_reset();
  CsiPipeline pipeline;
  pipeline.init(nullptr);
  auto detector = std::make_unique<PresenceDetector>();
  TEST_ASSERT_EQUAL(ESP_OK, pipeline.enable({}, CsiCaptureProfile::LLTF20));
  pipeline.set_presence_detector(detector.get());
  for (auto profile : {CsiCaptureProfile::LLTF20, CsiCaptureProfile::HT20, CsiCaptureProfile::VHT20,
                       CsiCaptureProfile::HT20, CsiCaptureProfile::LLTF20}) {
    TEST_ASSERT_EQUAL(ESP_OK, pipeline.reconfigure_capture(profile));
    TEST_ASSERT_EQUAL(profile == CsiCaptureProfile::HT20, detector->clock_.c5_ht20);
    TEST_ASSERT_EQUAL(profile == CsiCaptureProfile::VHT20, detector->clock_.c5_vht20);
    TEST_ASSERT_EQUAL(profile != CsiCaptureProfile::LLTF20, detector->shared_breathing_);
    TEST_ASSERT_EQUAL(0U, detector->clock_.core.memory.recovery);
    detector->clock_.core.memory.recovery = 12;
  }
  TEST_ASSERT_EQUAL(ESP_OK, pipeline.disable());
}

void test_c5_budget_shortens_only_early_batches_and_prioritizes_a_due_heartbeat(void) {
  SensingLoopBudget budget;
  budget.begin(0U);
  budget.activate();
  TEST_ASSERT_FALSE(budget.defer_heartbeat(4199U));
  TEST_ASSERT_TRUE(budget.defer_heartbeat(4200U));
  TEST_ASSERT_EQUAL(1U, budget.delay_ms(4200U));

  budget.begin(5200U);
  budget.activate();
  TEST_ASSERT_FALSE(budget.reserve_step(5200U, 100000U, 950U, false));
  TEST_ASSERT_TRUE(budget.reserve_step(5200U, 360000U, 950U, false));
  TEST_ASSERT_FALSE(budget.defer_heartbeat(6150U));

  // A full first preparation can still use the original 5.95 ms budget.
  budget.begin(10000U);
  budget.activate();
  TEST_ASSERT_TRUE(budget.reserve_step(12400U, 0U, 3550U, false));
  TEST_ASSERT_TRUE(budget.defer_heartbeat(13000U));

  // A service that disappears on its retry must not block later batches.
  budget.begin(14000U);
  budget.begin(24000U);
  budget.activate();
  TEST_ASSERT_TRUE(budget.reserve_step(24000U, 0U, 950U, false));
  TEST_ASSERT_TRUE(budget.reserve_step(27850U, 0U, 950U, false));
  TEST_ASSERT_FALSE(budget.reserve_step(28800U, 0U, 950U, false));
  TEST_ASSERT_EQUAL(1U, budget.delay_ms(28800U));
  TEST_ASSERT_TRUE(budget.reserve_step(28800U, 320000U, 950U, false));

  budget.begin(30000U);
  TEST_ASSERT_FALSE(budget.defer_heartbeat(34200U));
}

void test_c5_heartbeat_retries_once_without_losing_packet_counts(void) {
  esp_timer_mock::reset(10000000, 0);
  SensingLoopBudget budget;
  auto presence = std::make_unique<PresenceDetector>();
  CsiPipeline pipeline;
  pipeline.init(nullptr);
  pipeline.set_loop_budget(budget);
  pipeline.set_presence_detector(presence.get());
  std::vector<uint32_t> reports;
  TEST_ASSERT_EQUAL(ESP_OK, pipeline.enable([&](MotionState, uint32_t count) { reports.push_back(count); }));
  const uint32_t start_ms = esp_timer_get_time() / 1000U;
  pipeline.heartbeat_if_due(start_ms);
  esp_timer_mock::advance(RUNTIME_HEARTBEAT_INTERVAL_MS * 1000U);
  budget.begin(esp_timer_get_time());
  budget.activate();
  budget.note_motion();
  pipeline.packets_processed_ = 99U;
  pipeline.heartbeat_if_due(start_ms + RUNTIME_HEARTBEAT_INTERVAL_MS);
  TEST_ASSERT_TRUE(reports.empty());
  TEST_ASSERT_EQUAL(1U, budget.delay_ms(esp_timer_get_time()));

  esp_timer_mock::advance(1000U);
  budget.begin(esp_timer_get_time());
  budget.activate();
  budget.note_motion();
  ++pipeline.packets_processed_;
  pipeline.heartbeat_if_due(start_ms + RUNTIME_HEARTBEAT_INTERVAL_MS + 1U);
  TEST_ASSERT_EQUAL(1U, reports.size());
  TEST_ASSERT_EQUAL(100U, reports[0]);
  TEST_ASSERT_EQUAL(ESP_OK, pipeline.disable());
}

void test_c5_shared_budget_preserves_high_accuracy_and_finishes_each_presence_bin(void) {
  struct Sample {
    uint64_t admissions;
    float movement;
    MotionState state;
    bool ready;
  };
  std::vector<Sample> baseline;
  RuntimeSnapshot expected;
  for (bool scheduled : {false, true}) {
    esp_timer_mock::reset(10000000, 0);
    esp_wifi_mock_reset();
    RuntimeConfig config;
    config.experimental_presence = true;
    config.detection_algorithm = DetectionAlgorithm::HIGH_ACCURACY;
    config.traffic_generator_mode = TrafficGeneratorMode::EXTERNAL_HOST;
    FakeCsiTrafficGenerator generator;
    FakeCsiTrafficIngress ingress;
    SensingLoopBudget budget;
    EspIdfRuntime runtime(config, generator, ingress);
    if (scheduled) runtime.set_loop_budget(budget);
    TEST_ASSERT_TRUE(runtime.setup());
    connect_c5(runtime);
    bool waited = false, evaluated = false, processed = false;
    for (uint32_t slot = 1; slot <= 5549; ++slot) {
      esp_timer_mock::advance(10000);
      deliver_vht_peer(1U, slot, PeerSignal::CONTRAST);
      // Simulate other work consuming the start of each half-second.
      budget.begin(esp_timer_get_time() - (slot % 50 < 5 ? 5800U : 0U));
      runtime.loop();
      const auto now = runtime.get_snapshot();
      const auto count = runtime.csi_pipeline_.detector_admitted_packets_total();
      if (!scheduled) {
        baseline.push_back({count, now.movement_metric, now.motion_state, now.ready_to_publish});
        continue;
      }
      const auto &prior = baseline[slot - 1];
      TEST_ASSERT_EQUAL(prior.admissions, count);
      TEST_ASSERT_EQUAL(prior.movement, now.movement_metric);
      TEST_ASSERT_EQUAL(prior.state, now.motion_state);
      TEST_ASSERT_EQUAL(prior.ready, now.ready_to_publish);
      TEST_ASSERT_FALSE(budget.motion_ && budget.work_);
      evaluated |= budget.motion_;
      processed |= budget.work_;
      waited |= runtime.presence_->pending();
      if (slot % 50 == 49) {
        TEST_ASSERT_FALSE(runtime.presence_->pending());
        TEST_ASSERT_EQUAL(slot / 50, now.presence_sequence);
      }
    }
    const auto sample = runtime.get_snapshot();
    if (scheduled) {
      TEST_ASSERT_TRUE(waited && evaluated && processed);
      TEST_ASSERT_TRUE(sample.presence && sample.presence_wave_valid);
      TEST_ASSERT_EQUAL(expected.presence_score, sample.presence_score);
      TEST_ASSERT_EQUAL(expected.presence_wave_filtered, sample.presence_wave_filtered);
      TEST_ASSERT_EQUAL(expected.presence_rates[0], sample.presence_rates[0]);
      TEST_ASSERT_EQUAL_FLOAT(12.0f, sample.presence_rates[0]);
      // A loaded cycle leaves the next frame queued and requests a prompt retry.
      const auto accepted = runtime.csi_pipeline_.accepted_packets_total();
      for (uint32_t slot : {5550U, 5551U}) {
        esp_timer_mock::advance(10000);
        deliver_vht_peer(1U, slot, PeerSignal::CONTRAST);
      }
      budget.begin(esp_timer_get_time() - 3000U);
      runtime.loop();
      TEST_ASSERT_EQUAL(accepted + 1U, runtime.csi_pipeline_.accepted_packets_total());
      TEST_ASSERT_EQUAL(1U, budget.delay_ms(esp_timer_get_time()));
      esp_timer_mock::advance(1000);
      budget.begin(esp_timer_get_time());
      runtime.loop();
      TEST_ASSERT_EQUAL(accepted + 2U, runtime.csi_pipeline_.accepted_packets_total());
      TEST_ASSERT_EQUAL(0U, runtime.csi_pipeline_.pending_frame_drops_total());
    } else {
      expected = sample;
    }
    runtime.shutdown();
  }
}

void test_c5_presence_restarts_grid_only_after_a_full_second_of_silence(void) {
  for (const uint32_t gap_slots : {90U, 110U, 500U}) {
    esp_timer_mock::reset(10000000, 0);
    esp_wifi_mock_reset();
    RuntimeConfig config;
    config.experimental_presence = true;
    config.detection_algorithm = DetectionAlgorithm::HIGH_ACCURACY;
    config.traffic_generator_mode = TrafficGeneratorMode::EXTERNAL_HOST;
    FakeCsiTrafficGenerator generator;
    FakeCsiTrafficIngress ingress;
    EspIdfRuntime runtime(config, generator, ingress);
    TEST_ASSERT_TRUE(runtime.setup());
    connect_c5(runtime);
    uint32_t slot = 0;
    const auto feed = [&](uint32_t count) {
      while (count--) {
        esp_timer_mock::advance(10000);
        deliver_vht_peer(1U, ++slot, PeerSignal::CONTRAST);
        runtime.loop();
      }
    };
    feed(4010U);
    const auto before = runtime.get_snapshot();
    TEST_ASSERT_TRUE(before.presence_known && before.presence_score_valid);
    TEST_ASSERT_EQUAL(80U, before.presence_sequence);

    // Advance the MAC and arrival clocks together while no packet is delivered.
    slot += gap_slots;
    esp_timer_mock::advance(10000 * gap_slots);
    runtime.loop();
    const bool restarted = gap_slots >= 100U;
    TEST_ASSERT_EQUAL(!restarted, runtime.get_snapshot().presence_known);
    feed(10U);
    const auto resumed = runtime.get_snapshot();
    TEST_ASSERT_FALSE(resumed.presence_known || resumed.presence_score_valid || resumed.presence_wave_valid);
    TEST_ASSERT_EQUAL(restarted ? 0U : 82U, resumed.presence_sequence);
    TEST_ASSERT_EQUAL_UINT8(30U, resumed.presence_warmup_s);

    // A subsecond gap discards the damaged group but keeps the original grid.
    feed(3000U);
    const auto recovered = runtime.get_snapshot();
    TEST_ASSERT_EQUAL(restarted, recovered.presence_score_valid);
    TEST_ASSERT_EQUAL_UINT8(restarted ? 0U : 4U, recovered.presence_warmup_s);
    feed(500U);
    TEST_ASSERT_TRUE(runtime.get_snapshot().presence_score_valid);
    runtime.shutdown();
  }
}

void test_c5_presence_warms_up_during_motion_calibration_and_expires_on_loss(void) {
  for (auto profile : {DetectionAlgorithm::LIGHTWEIGHT, DetectionAlgorithm::HIGH_ACCURACY}) {
    esp_timer_mock::reset(10000000, 0);
    esp_wifi_mock_reset();
    RuntimeConfig config;
    config.experimental_presence = true;
    config.detection_algorithm = profile;
    config.traffic_generator_mode = TrafficGeneratorMode::EXTERNAL_HOST;
    FakeCsiTrafficGenerator generator;
    FakeCsiTrafficIngress ingress;
    EspIdfRuntime runtime(config, generator, ingress);
    TEST_ASSERT_TRUE(runtime.setup());
    connect_c5(runtime);
    const auto feed = [&runtime](uint32_t first_slot, uint32_t count) {
      for (uint32_t i = 1U; i <= count; ++i) {
        esp_timer_mock::advance(10000);
        deliver_vht_peer(1U, first_slot + i, PeerSignal::PRIMARY, true);
        runtime.loop();
        if (i <= 3000U) TEST_ASSERT_FALSE(runtime.get_snapshot().presence_score_valid);
      }
    };
    feed(0U, 4010U);
    const auto result = runtime.get_snapshot();
    TEST_ASSERT_TRUE(result.presence_enabled);
    TEST_ASSERT_TRUE(result.presence_known);
    TEST_ASSERT_TRUE(result.presence);
    TEST_ASSERT_TRUE(result.presence_score_valid);
    TEST_ASSERT_TRUE(result.presence_score > 2.0f);
    TEST_ASSERT_TRUE(result.presence_wave_valid);
    TEST_ASSERT_TRUE(result.presence_wave_filtered_valid);
    TEST_ASSERT_TRUE(std::fabs(result.presence_wave_filtered) <= 1.0f);
    TEST_ASSERT_EQUAL_FLOAT(12.0f, result.presence_rates[0]);
    esp_timer_mock::advance(1000000);
    runtime.loop();
    TEST_ASSERT_FALSE(runtime.get_snapshot().presence_known);
    TEST_ASSERT_FALSE(runtime.get_snapshot().presence_wave_valid);
    TEST_ASSERT_FALSE(runtime.get_snapshot().presence_wave_filtered_valid);
    TEST_ASSERT_EQUAL_FLOAT(0.0f, runtime.get_snapshot().presence_rates[0]);
    // Keep the MAC clock advancing through the same one-second gap.
    feed(4110U, 3010U);
    TEST_ASSERT_TRUE(runtime.get_snapshot().presence_known);
    TEST_ASSERT_TRUE(runtime.set_csi_sample_spacing(TemporalCsiSpacing::HALF_SLOT));
    TEST_ASSERT_TRUE(runtime.get_snapshot().presence_known);
    TEST_ASSERT_TRUE(runtime.set_csi_sample_spacing(TemporalCsiSpacing::DISTINCT));
    TEST_ASSERT_FALSE(runtime.get_snapshot().presence_known);
    feed(7120U, 3010U);
    TEST_ASSERT_TRUE(runtime.get_snapshot().presence_known);

    // Packets keep arriving but no usable amplitude profile reaches presence.
    for (uint32_t i = 1U; i <= 110U; ++i) {
      esp_timer_mock::advance(10000);
      deliver_vht_peer(1U, 10130U + i, PeerSignal::ZERO);
      runtime.loop();
    }
    TEST_ASSERT_FALSE(runtime.get_snapshot().presence_known);
    TEST_ASSERT_FALSE(runtime.get_snapshot().presence_wave_valid);
    // The bad group ends at 35 s. Six complete groups rebuild spectral readiness.
    feed(10240U, 3390U);
    TEST_ASSERT_TRUE(runtime.get_snapshot().presence_known);
    TEST_ASSERT_TRUE(runtime.set_traffic_generator_mode(TrafficGeneratorMode::WIFI_RAW));
    TEST_ASSERT_FALSE(runtime.get_snapshot().presence_known);
    TEST_ASSERT_FALSE(runtime.get_snapshot().presence_wave_valid);
    TEST_ASSERT_FALSE(runtime.get_snapshot().presence_wave_filtered_valid);
    TEST_ASSERT_EQUAL_UINT8(0U, runtime.get_snapshot().presence_warmup_s);
    TEST_ASSERT_EQUAL(CsiCaptureProfile::LLTF20, runtime.get_snapshot().csi_capture_profile);
    for (uint32_t i = 1; i <= 4010U; ++i) {
      esp_timer_mock::advance(10000);
      deliver_lltf_ack(13630U + i);
      runtime.loop();
      if (i == 10U) TEST_ASSERT_EQUAL_UINT8(30U, runtime.get_snapshot().presence_warmup_s);
      if (i == 1510U) TEST_ASSERT_EQUAL_UINT8(15U, runtime.get_snapshot().presence_warmup_s);
      if (i <= 3000U) TEST_ASSERT_FALSE(runtime.get_snapshot().presence_score_valid);
    }
    const auto ack = runtime.get_snapshot();
    TEST_ASSERT_EQUAL_UINT8(0U, ack.presence_warmup_s);
    TEST_ASSERT_TRUE(ack.presence_known);
    TEST_ASSERT_TRUE(ack.presence);
    TEST_ASSERT_TRUE(ack.presence_score_valid);
    TEST_ASSERT_TRUE(ack.presence_wave_valid);
    TEST_ASSERT_TRUE(ack.presence_wave_filtered_valid);
    TEST_ASSERT_EQUAL_FLOAT(12.0f, ack.presence_rates[0]);
    TEST_ASSERT_TRUE(runtime.set_traffic_generator_mode(TrafficGeneratorMode::EXTERNAL_HOST));
    TEST_ASSERT_FALSE(runtime.get_snapshot().presence_known);
    TEST_ASSERT_EQUAL_UINT8(0U, runtime.get_snapshot().presence_warmup_s);
    TEST_ASSERT_EQUAL(CsiCaptureProfile::VHT20, runtime.get_snapshot().csi_capture_profile);
    TEST_ASSERT_EQUAL_FLOAT(0.0f, runtime.get_snapshot().presence_rates[0]);
    // Return to the same channel after LLTF. The first VHT20 estimate must
    // not borrow a confirmation from either of the preceding radio paths.
    for (uint32_t i = 1; i <= 4010U; ++i) {
      esp_timer_mock::advance(10000);
      deliver_vht_peer(1U, 17640U + i, PeerSignal::BETWEEN_BINS, true);
      runtime.loop();
      if (i == 3010U) {
        TEST_ASSERT_TRUE(runtime.get_snapshot().presence_score_valid);
        TEST_ASSERT_EQUAL_FLOAT(0.0f, runtime.get_snapshot().presence_rates[0]);
      }
    }
    const auto restored = runtime.get_snapshot();
    TEST_ASSERT_TRUE(restored.presence_known && restored.presence);
    TEST_ASSERT_TRUE(std::fabs(restored.presence_rates[0] - 13.0f) < 0.5f);
    runtime.shutdown();
  }
}

void test_c5_foreign_callbacks_do_not_mask_missing_auto_vht_samples(void) {
  for (auto mode : {TrafficGeneratorMode::PING, TrafficGeneratorMode::DNS, TrafficGeneratorMode::DNS_TCP}) {
    esp_timer_mock::reset(0, 0);
    esp_wifi_mock_reset();
    RuntimeConfig config;
    config.traffic_generator_mode = mode;
    FakeCsiTrafficGenerator generator;
    FakeCsiTrafficIngress ingress;
    EspIdfRuntime runtime(config, generator, ingress);
    DetectorListener listener;
    runtime.set_listener(&listener);
    TEST_ASSERT_TRUE(runtime.setup());
    connect_c5(runtime);
    TEST_ASSERT_TRUE(generator.tracking);
    // Transmissions alone and unrelated callbacks never justify a scan.
    generator.send_successes += 300U;
    deliver_vht_peer(300U);
    esp_timer_mock::advance(3000000);
    runtime.loop();
    TEST_ASSERT_EQUAL(300U, runtime.get_diagnostics().csi.provenance_rejected_total);
    TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.scan_start_call_count);
    for (unsigned pass = 0; pass < 2; ++pass) {
      ++generator.replies;
      runtime.loop();
      for (unsigned second = 0; second < 2; ++second) {
        generator.send_successes += 100U;
        generator.replies += 100U;
        deliver_vht_peer(100U);
        esp_timer_mock::advance(1000000);
        runtime.loop();
        if (second == 0) TEST_ASSERT_TRUE(generator.tracking);
      }
      TEST_ASSERT_FALSE(generator.tracking);
      TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.scan_start_call_count);
      TEST_ASSERT_EQUAL(48, g_esp_wifi_mock.last_scan_channel);
      TEST_ASSERT_EQUAL(pass, listener.faults);
      if (pass == 0) complete_csi_receive_path_refresh(runtime);
      TEST_ASSERT_TRUE(g_esp_wifi_mock.csi_enabled);
      TEST_ASSERT_FALSE(g_esp_wifi_mock.promiscuous);
      TEST_ASSERT_EQUAL(CsiCaptureProfile::VHT20, runtime.get_snapshot().csi_capture_profile);
    }
    runtime.shutdown();
  }
}

void test_c5_external_requires_markers_and_rearms_after_mode_change(void) {
  esp_timer_mock::reset(0, 0);
  RuntimeConfig config;
  config.detection_algorithm = DetectionAlgorithm::HIGH_ACCURACY;
  config.traffic_generator_mode = TrafficGeneratorMode::EXTERNAL_HOST;
  FakeCsiTrafficGenerator generator;
  FakeCsiTrafficIngress ingress;
  EspIdfRuntime runtime(config, generator, ingress);
  DetectorListener listener;
  runtime.set_listener(&listener);
  TEST_ASSERT_TRUE(runtime.setup());
  connect_c5(runtime);
  esp_timer_mock::advance(20000000);
  runtime.loop();
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.scan_start_call_count);
  deliver_vht_peer(1U);
  runtime.loop();
  TEST_ASSERT_EQUAL(1U, runtime.get_diagnostics().csi.accepted_total);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.scan_start_call_count);

  // The new source must not inherit a peer frame still queued for the loop.
  deliver_vht_peer(1U);
  TEST_ASSERT_TRUE(runtime.set_traffic_generator_mode(TrafficGeneratorMode::PING));
  TEST_ASSERT_TRUE(generator.tracking);
  generator.replies = 1U;
  runtime.loop();
  generator.replies += 100U;
  esp_timer_mock::advance(1000000);
  runtime.loop();
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.scan_start_call_count);
  complete_csi_receive_path_refresh(runtime);
  TEST_ASSERT_TRUE(runtime.set_traffic_generator_mode(TrafficGeneratorMode::EXTERNAL_HOST));
  TEST_ASSERT_FALSE(generator.tracking);
  ingress.packets_received = 1U;
  runtime.loop();
  ++ingress.packets_received;
  esp_timer_mock::advance(50000);
  runtime.loop();
  esp_timer_mock::advance(950000);
  runtime.loop();
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.scan_start_call_count);
  ++ingress.packets_received;
  runtime.loop();
  ingress.packets_received += 40U;
  esp_timer_mock::advance(1000000);
  runtime.loop();
  TEST_ASSERT_EQUAL(2, g_esp_wifi_mock.scan_start_call_count);
  complete_csi_receive_path_refresh(runtime);
  ++ingress.packets_received;
  runtime.loop();
  const auto accepted = runtime.get_diagnostics().csi.accepted_total;
  for (unsigned i = 0; i < 10; ++i) {
    ingress.packets_received += 10U;
    esp_timer_mock::advance(100000);
    deliver_vht_peer(1U);
    runtime.loop();
  }
  TEST_ASSERT_EQUAL(accepted + 10U, runtime.get_diagnostics().csi.accepted_total);
  TEST_ASSERT_FALSE(runtime.csi_receive_path_check_pending_);
  TEST_ASSERT_EQUAL(2, g_esp_wifi_mock.scan_start_call_count);
  TEST_ASSERT_EQUAL(0, listener.faults);
  runtime.shutdown();
}

void test_c5_one_accepted_vht_sample_does_not_hide_a_stalled_receiver(void) {
  esp_timer_mock::reset(0, 0);
  RuntimeConfig config;
  config.traffic_generator_mode = TrafficGeneratorMode::EXTERNAL_HOST;
  FakeCsiTrafficGenerator generator;
  FakeCsiTrafficIngress ingress;
  EspIdfRuntime runtime(config, generator, ingress);
  DetectorListener listener;
  runtime.set_listener(&listener);
  TEST_ASSERT_TRUE(runtime.setup());
  connect_c5(runtime);
  for (unsigned pass = 0; pass < 2; ++pass) {
    ++ingress.packets_received;
    runtime.loop();
    const auto accepted = runtime.get_diagnostics().csi.accepted_total;
    deliver_vht_peer(1U);
    runtime.loop();
    TEST_ASSERT_EQUAL(accepted + 1U, runtime.get_diagnostics().csi.accepted_total);
    ingress.packets_received += 100U;
    esp_timer_mock::advance(1000000);
    runtime.loop();
    TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.scan_start_call_count);
    TEST_ASSERT_EQUAL(pass, listener.faults);
    if (pass == 0) complete_csi_receive_path_refresh(runtime);
  }
  runtime.shutdown();
}

void test_c5_inconclusive_reception_stops_tracking_without_recovery(void) {
  esp_timer_mock::reset(0, 0);
  RuntimeConfig config;
  FakeCsiTrafficGenerator generator;
  FakeCsiTrafficIngress ingress;
  EspIdfRuntime runtime(config, generator, ingress);
  TEST_ASSERT_TRUE(runtime.setup());
  connect_c5(runtime);
  generator.replies = 1U;
  runtime.loop();
  generator.replies += 100U;
  wifi_csi_info_t bad{};
  bad.rx_ctrl.rx_state = 1U;
  g_esp_wifi_mock.csi_callback(g_esp_wifi_mock.csi_callback_context, &bad);
  esp_timer_mock::advance(1000000);
  runtime.loop();
  TEST_ASSERT_TRUE(generator.tracking);
  generator.send_successes += 1500U;
  esp_timer_mock::advance(15000000);
  runtime.loop();
  TEST_ASSERT_FALSE(generator.tracking);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.scan_start_call_count);
  runtime.shutdown();
}

void test_c5_only_tracks_replies_for_auto_vht20(void) {
  for (auto policy : {CsiCapturePolicy::AUTO, CsiCapturePolicy::HT_VHT, CsiCapturePolicy::LLTF}) {
    esp_wifi_mock_reset();
    RuntimeConfig config;
    config.csi_capture_policy = policy;
    FakeCsiTrafficGenerator generator;
    FakeCsiTrafficIngress ingress;
    EspIdfRuntime runtime(config, generator, ingress);
    TEST_ASSERT_TRUE(runtime.setup());
    connect_c5(runtime);
    TEST_ASSERT_EQUAL(policy == CsiCapturePolicy::AUTO, generator.tracking);
    runtime.on_wifi_disconnected_();
    TEST_ASSERT_FALSE(generator.tracking);
    connect_c5(runtime, 3U);
    TEST_ASSERT_FALSE(generator.tracking);
    TEST_ASSERT_EQUAL(policy == CsiCapturePolicy::LLTF ? CsiCaptureProfile::LLTF20 : CsiCaptureProfile::HT20,
                      runtime.get_snapshot().csi_capture_profile);
    runtime.shutdown();
  }
}
#endif

void test_runtime_silent_startup_refreshes_once_then_resumes_on_failure_or_timeout(void) {
  for (const int completion : {0, 1, 2}) {
    esp_timer_mock::reset(0, 0);
    esp_event_mock_reset();
    esp_wifi_mock_reset();
    RuntimeConfig config;
    config.detection_algorithm = DetectionAlgorithm::LIGHTWEIGHT;
    FakeCsiTrafficGenerator generator;
    FakeCsiTrafficIngress ingress;
    EspIdfRuntime runtime(config, generator, ingress);
    TEST_ASSERT_TRUE(runtime.setup());
    esp_netif_ip_info_t ip{};
    ip.ip.addr = ip.gw.addr = 0x0101A8C0U;
    runtime.on_wifi_connected_(ip);
    generator.send_successes = 1U;
    runtime.check_csi_receive_path_();
    generator.send_successes = 100U;
    esp_timer_mock::advance(999000);
    runtime.check_csi_receive_path_();
    TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.scan_start_call_count);
    TEST_ASSERT_TRUE(generator.is_running());
    esp_timer_mock::advance(1000);
    runtime.check_csi_receive_path_();
    TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.scan_start_call_count);
    TEST_ASSERT_FALSE(generator.is_running());
    TEST_ASSERT_FALSE(g_esp_wifi_mock.csi_enabled);
    if (completion < 2) {
      wifi_event_sta_scan_done_t event{};
      event.status = completion;
      esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_SCAN_DONE, &event);
    } else {
      esp_timer_mock::advance(30001000);
    }
    runtime.loop();
    TEST_ASSERT_FALSE(runtime.csi_receive_path_refresh_in_progress_);
    TEST_ASSERT_TRUE(generator.is_running());
    TEST_ASSERT_TRUE(g_esp_wifi_mock.csi_enabled);
    TEST_ASSERT_TRUE(runtime.is_calibrating());
    generator.send_successes += 1000U;
    esp_timer_mock::advance(60000000);
    runtime.loop();
    TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.scan_start_call_count);
    runtime.shutdown();
  }
}

void test_runtime_stray_callbacks_do_not_hide_a_silent_receive_path(void) {
  // S3 can deliver one callback right after a reconnect and then stay silent.
  for (const int callbacks : {0, 9, 10}) {
    esp_timer_mock::reset(0, 0);
    esp_event_mock_reset();
    esp_wifi_mock_reset();
    RuntimeConfig config;
    FakeCsiTrafficGenerator generator;
    FakeCsiTrafficIngress ingress;
    EspIdfRuntime runtime(config, generator, ingress);
    TEST_ASSERT_TRUE(runtime.setup());
    esp_netif_ip_info_t ip{};
    ip.ip.addr = ip.gw.addr = 0x0101A8C0U;
    runtime.on_wifi_connected_(ip);
    deliver_csi_callbacks(1);
    generator.send_successes = 1U;
    runtime.check_csi_receive_path_();
    deliver_csi_callbacks(callbacks);
    generator.send_successes = 101U;
    esp_timer_mock::advance(1000000);
    runtime.check_csi_receive_path_();
    TEST_ASSERT_EQUAL(callbacks < 10 ? 1 : 0, g_esp_wifi_mock.scan_start_call_count);
    TEST_ASSERT_FALSE(runtime.csi_receive_path_check_pending_);
    if (callbacks < 10) complete_csi_receive_path_refresh(runtime);
    runtime.shutdown();
  }
}

void test_runtime_absent_or_stopped_traffic_does_not_trigger_a_refresh(void) {
  for (const auto mode : {TrafficGeneratorMode::PING, TrafficGeneratorMode::EXTERNAL_HOST}) {
    esp_timer_mock::reset(0, 0);
    esp_event_mock_reset();
    esp_wifi_mock_reset();
    RuntimeConfig config;
    config.traffic_generator_mode = mode;
    FakeCsiTrafficGenerator generator;
    FakeCsiTrafficIngress ingress;
    EspIdfRuntime runtime(config, generator, ingress);
    TEST_ASSERT_TRUE(runtime.setup());
    esp_netif_ip_info_t ip{};
    ip.ip.addr = ip.gw.addr = 0x0101A8C0U;
    runtime.on_wifi_connected_(ip);
    esp_timer_mock::advance(60000000);
    runtime.loop();
    TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.scan_start_call_count);
    generator.send_successes = 1U;
    ingress.packets_received = 1U;
    runtime.check_csi_receive_path_();
    esp_timer_mock::advance(500000);
    generator.send_successes = 20U;
    ingress.packets_received = 20U;
    runtime.check_csi_receive_path_();
    esp_timer_mock::advance(1000000);
    runtime.check_csi_receive_path_();
    TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.scan_start_call_count);
    generator.send_successes++;
    ingress.packets_received++;
    runtime.check_csi_receive_path_();
    esp_timer_mock::advance(1000000);
    generator.send_successes++;
    ingress.packets_received++;
    runtime.check_csi_receive_path_();
    TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.scan_start_call_count);
    complete_csi_receive_path_refresh(runtime);
    runtime.shutdown();
  }
}

void test_runtime_external_wifi_stack_owns_recovery_scan_results(void) {
  for (const int completion : {0, 1, 2}) {
    esp_timer_mock::reset(0, 0);
    esp_event_mock_reset();
    esp_wifi_mock_reset();
    RuntimeConfig config;
    config.wifi_scan_results_managed_externally = true;
    FakeCsiTrafficGenerator generator;
    FakeCsiTrafficIngress ingress;
    EspIdfRuntime runtime(config, generator, ingress);
    TEST_ASSERT_TRUE(runtime.setup());
    esp_netif_ip_info_t ip{};
    ip.ip.addr = ip.gw.addr = 0x0101A8C0U;
    runtime.on_wifi_connected_(ip);
    generator.send_successes = 1U;
    runtime.check_csi_receive_path_();
    generator.send_successes++;
    esp_timer_mock::advance(5000000);
    runtime.check_csi_receive_path_();
    TEST_ASSERT_TRUE(runtime.csi_receive_path_refresh_in_progress_);
    g_esp_wifi_mock.scan_ap_count = 6U;
    if (completion < 2) {
      wifi_event_sta_scan_done_t event{};
      event.status = completion;
      esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_SCAN_DONE, &event);
    } else {
      esp_timer_mock::advance(30001000);
    }
    runtime.loop();
    runtime.loop();
    TEST_ASSERT_FALSE(runtime.csi_receive_path_refresh_in_progress_);
    TEST_ASSERT_TRUE(generator.is_running());
    TEST_ASSERT_TRUE(g_esp_wifi_mock.csi_enabled);
    TEST_ASSERT_FALSE(WiFiLifecycleManager::csi_receive_path_refresh_active());
    runtime.shutdown();
    TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.clear_ap_list_call_count);
    TEST_ASSERT_EQUAL(6U, g_esp_wifi_mock.scan_ap_count);
  }
}

void test_runtime_defers_busy_refresh_with_capture_running_and_a_bounded_request_window(void) {
  esp_timer_mock::reset(0, 0);
  RuntimeConfig config;
  FakeCsiTrafficGenerator generator;
  FakeCsiTrafficIngress ingress;
  EspIdfRuntime runtime(config, generator, ingress);
  TEST_ASSERT_TRUE(runtime.setup());
  esp_netif_ip_info_t ip{};
  ip.ip.addr = ip.gw.addr = 0x0101A8C0U;
  runtime.on_wifi_connected_(ip);
  generator.send_successes = 1U;
  runtime.check_csi_receive_path_();
  g_esp_wifi_mock.set_scan_parameters_result = ESP_ERR_INVALID_STATE;
  generator.send_successes = 1000U;
  esp_timer_mock::advance(5000000);
  runtime.check_csi_receive_path_();
  TEST_ASSERT_TRUE(generator.is_running());
  TEST_ASSERT_TRUE(g_esp_wifi_mock.csi_enabled);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.scan_start_call_count);
  esp_timer_mock::advance(10000000);
  runtime.check_csi_receive_path_();
  TEST_ASSERT_FALSE(runtime.csi_receive_path_check_pending_);
  g_esp_wifi_mock.set_scan_parameters_result = ESP_OK;
  esp_timer_mock::advance(1000000);
  runtime.check_csi_receive_path_();
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.scan_start_call_count);
  runtime.shutdown();
}

void test_runtime_profile_change_rechecks_the_receive_path(void) {
  if (!kSupportsWifiRaw) TEST_IGNORE_MESSAGE("wifi_raw is not supported on this target");
  for (const bool callbacks : {false, true}) {
    esp_timer_mock::reset(0, 0);
    esp_event_mock_reset();
    esp_wifi_mock_reset();
    nvs_mock_reset();
    RuntimeConfig config;
    config.traffic_generator_mode = TrafficGeneratorMode::WIFI_RAW;
    FakeCsiTrafficGenerator generator;
    FakeCsiTrafficIngress ingress;
    EspIdfRuntime runtime(config, generator, ingress);
    TEST_ASSERT_TRUE(runtime.setup());
    esp_netif_ip_info_t ip{};
    ip.ip.addr = ip.gw.addr = 0x0101A8C0U;
    runtime.on_wifi_connected_(ip);
    TEST_ASSERT_EQUAL(CsiCaptureProfile::LLTF20, runtime.get_snapshot().csi_capture_profile);
    // LLTF20 delivers from the first arm, which closes the startup check.
    generator.send_successes++;
    runtime.check_csi_receive_path_();
    deliver_csi_callbacks(100);
    generator.send_successes += 100U;
    esp_timer_mock::advance(1000000);
    runtime.check_csi_receive_path_();
    TEST_ASSERT_FALSE(runtime.csi_receive_path_check_pending_);
    TEST_ASSERT_TRUE(runtime.set_traffic_generator_mode(TrafficGeneratorMode::PING));
    TEST_ASSERT_EQUAL(CsiCaptureProfile::HT20, runtime.get_snapshot().csi_capture_profile);
    TEST_ASSERT_TRUE(runtime.csi_receive_path_check_pending_);
    generator.send_successes++;
    runtime.check_csi_receive_path_();
    if (callbacks) deliver_csi_callbacks(100);
    generator.send_successes += 100U;
    esp_timer_mock::advance(1000000);
    runtime.check_csi_receive_path_();
    TEST_ASSERT_EQUAL(callbacks ? 0 : 1, g_esp_wifi_mock.scan_start_call_count);
    if (!callbacks) complete_csi_receive_path_refresh(runtime);
    runtime.shutdown();
  }
}

void test_runtime_reports_a_receive_path_still_silent_after_its_refresh(void) {
  for (const bool callbacks : {false, true}) {
    esp_timer_mock::reset(0, 0);
    esp_event_mock_reset();
    esp_wifi_mock_reset();
    RuntimeConfig config;
    FakeCsiTrafficGenerator generator;
    FakeCsiTrafficIngress ingress;
    EspIdfRuntime runtime(config, generator, ingress);
    DetectorListener listener;
    runtime.set_listener(&listener);
    TEST_ASSERT_TRUE(runtime.setup());
    esp_netif_ip_info_t ip{};
    ip.ip.addr = ip.gw.addr = 0x0101A8C0U;
    runtime.on_wifi_connected_(ip);
    generator.send_successes++;
    runtime.check_csi_receive_path_();
    generator.send_successes++;
    esp_timer_mock::advance(1000000);
    runtime.check_csi_receive_path_();
    complete_csi_receive_path_refresh(runtime);
    TEST_ASSERT_TRUE(generator.is_running());
    TEST_ASSERT_TRUE(runtime.csi_receive_path_check_pending_);
    generator.send_successes++;
    runtime.check_csi_receive_path_();
    if (callbacks) deliver_csi_callbacks(100);
    generator.send_successes += 100U;
    esp_timer_mock::advance(999000);
    runtime.check_csi_receive_path_();
    TEST_ASSERT_EQUAL(0, listener.faults);
    esp_timer_mock::advance(1000);
    runtime.check_csi_receive_path_();
    TEST_ASSERT_EQUAL(callbacks ? 0 : 1, listener.faults);
    TEST_ASSERT_FALSE(runtime.csi_receive_path_check_pending_);
    // The fault is reported once, and the refresh is never repeated.
    generator.send_successes += 1000U;
    esp_timer_mock::advance(60000000);
    runtime.loop();
    TEST_ASSERT_EQUAL(callbacks ? 0 : 1, listener.faults);
    TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.scan_start_call_count);
    runtime.shutdown();
  }
}

void test_runtime_detector_switch_preserves_state_when_calibrator_allocation_fails(void) {
  RuntimeConfig config;
  config.runtime_detector_selection_enabled = true;
  config.detection_algorithm = DetectionAlgorithm::HIGH_ACCURACY;
  EspIdfRuntime runtime(config);
  DetectorListener listener;
  runtime.set_listener(&listener);
  TEST_ASSERT_TRUE(runtime.configure_detector_());
  runtime.csi_pipeline_.init(runtime.detector_.get());
  runtime.csi_pipeline_.enabled_ = true;
  TEST_ASSERT_EQUAL(ESP_OK, save_runtime_detection_algorithm(DetectionAlgorithm::HIGH_ACCURACY));
  TEST_ASSERT_TRUE(runtime.set_threshold(0.75f));
  const int threshold_changes = listener.threshold_changes;

  reject_calibrator_allocation = true;
  const bool changed = runtime.set_detection_algorithm(DetectionAlgorithm::LIGHTWEIGHT);
  reject_calibrator_allocation = false;
  TEST_ASSERT_FALSE(changed);
  TEST_ASSERT_EQUAL_STRING("high_accuracy", runtime.get_snapshot().detector_name);
  TEST_ASSERT_EQUAL_FLOAT(0.75f, runtime.get_snapshot().threshold);
  TEST_ASSERT_FALSE(runtime.is_calibrating());
  TEST_ASSERT_EQUAL(0, listener.detector_changes);
  TEST_ASSERT_EQUAL(0, listener.calibration_starts);
  TEST_ASSERT_EQUAL(threshold_changes, listener.threshold_changes);
  TEST_ASSERT_EQUAL(1, listener.faults);
  DetectionAlgorithm stored = DetectionAlgorithm::LIGHTWEIGHT;
  bool has_stored = false;
  TEST_ASSERT_EQUAL(ESP_OK, load_runtime_detection_algorithm(&stored, &has_stored));
  TEST_ASSERT_TRUE(has_stored);
  TEST_ASSERT_TRUE(stored == DetectionAlgorithm::HIGH_ACCURACY);
  TEST_ASSERT_TRUE(runtime.set_detection_algorithm(DetectionAlgorithm::LIGHTWEIGHT));
  TEST_ASSERT_TRUE(runtime.is_calibrating());
}

void test_runtime_calibration_can_restart_from_completion_callback(void) {
  class RetryListener : public DetectorListener {
   public:
    EspIdfRuntime *runtime{nullptr};
    bool restart_on_threshold{false};
    bool restarted{false};
    void on_threshold_changed(const RuntimeSnapshot &snapshot) override {
      DetectorListener::on_threshold_changed(snapshot);
      if (restart_on_threshold && !restarted) restarted = runtime->trigger_recalibration();
    }
    void on_calibration_finished(const RuntimeSnapshot &snapshot, bool success) override {
      TEST_ASSERT_FALSE(snapshot.calibrating);
      DetectorListener::on_calibration_finished(snapshot, success);
      if (!restart_on_threshold && !restarted) restarted = runtime->trigger_recalibration();
    }
  };
  for (bool success : {false, true}) {
    for (bool restart_on_threshold : {false, true}) {
      if (restart_on_threshold && !success) continue;
      EspIdfRuntime runtime(RuntimeConfig{});
      RetryListener listener;
      listener.runtime = &runtime;
      listener.restart_on_threshold = restart_on_threshold;
      runtime.set_listener(&listener);
      TEST_ASSERT_TRUE(runtime.configure_detector_());
      runtime.csi_pipeline_.init(runtime.detector_.get());
      TEST_ASSERT_TRUE(runtime.trigger_recalibration());
      runtime.finish_threshold_calibration_(success);
      TEST_ASSERT_TRUE(listener.restarted);
      TEST_ASSERT_TRUE(runtime.is_calibrating());
      assert_calibration(listener.last_finish, 1U, "manual", success ? "success" : "failure");
      assert_calibration(listener.last_start, 2U, "manual", "running");
      assert_calibration(runtime.get_snapshot(), 2U, "manual", "running");
      int8_t csi[HT20_CSI_LEN]{};
      TEST_ASSERT_TRUE(runtime.handle_threshold_calibration_packet_(
          csi, sizeof(csi), -50, false, 1U, false));
      runtime.finish_threshold_calibration_(false);
      TEST_ASSERT_FALSE(runtime.is_calibrating());
      assert_calibration(listener.last_finish, 2U, "manual", "failure");
      TEST_ASSERT_EQUAL(2, listener.calibration_starts);
      TEST_ASSERT_EQUAL(2, listener.calibration_finishes);
    }
  }
}

void test_runtime_calibration_allocation_failure_does_not_emit_started(void) {
  EspIdfRuntime runtime(RuntimeConfig{});
  DetectorListener listener;
  runtime.set_listener(&listener);
  TEST_ASSERT_TRUE(runtime.configure_detector_());
  runtime.csi_pipeline_.init(runtime.detector_.get());
  const auto before = runtime.get_snapshot();
  reject_calibrator_allocation = true;
  const bool started = runtime.trigger_recalibration();
  reject_calibrator_allocation = false;
  TEST_ASSERT_FALSE(started);
  TEST_ASSERT_FALSE(runtime.is_calibrating());
  assert_calibration(runtime.get_snapshot(), 0U, "none", "none");
  TEST_ASSERT_EQUAL_FLOAT(before.threshold, runtime.get_snapshot().threshold);
  TEST_ASSERT_EQUAL(0, listener.calibration_starts);
  TEST_ASSERT_EQUAL(1, listener.faults);
  TEST_ASSERT_TRUE(runtime.trigger_recalibration());
  assert_calibration(runtime.get_snapshot(), 1U, "manual", "running");
}

void test_runtime_calibration_id_wrap_skips_the_uninitialized_value(void) {
  EspIdfRuntime runtime(RuntimeConfig{});
  TEST_ASSERT_TRUE(runtime.configure_detector_());
  runtime.csi_pipeline_.init(runtime.detector_.get());
  runtime.snapshot_.calibration_id = UINT32_MAX - 1U;
  TEST_ASSERT_TRUE(runtime.trigger_recalibration());
  assert_calibration(runtime.get_snapshot(), UINT32_MAX, "manual", "running");
  runtime.cancel_calibration_(true);
  assert_calibration(runtime.get_snapshot(), UINT32_MAX, "manual", "cancelled");
  TEST_ASSERT_TRUE(runtime.trigger_recalibration());
  assert_calibration(runtime.get_snapshot(), 1U, "manual", "running");
}

void test_runtime_detector_switch_updates_pipeline_threshold_and_calibration(void) {
  RuntimeConfig config;
  config.runtime_detector_selection_enabled = true;
  config.detection_algorithm = DetectionAlgorithm::LIGHTWEIGHT;
  EspIdfRuntime runtime(config);
  class RetryOnCancellation : public DetectorListener {
   public:
    EspIdfRuntime *runtime{nullptr};
    void on_calibration_finished(const RuntimeSnapshot &snapshot, bool success) override {
      DetectorListener::on_calibration_finished(snapshot, success);
      if (!success) TEST_ASSERT_FALSE(runtime->trigger_recalibration());
    }
  } listener;
  listener.runtime = &runtime;
  runtime.set_listener(&listener);
  TEST_ASSERT_TRUE(runtime.configure_detector_());
  runtime.csi_pipeline_.init(runtime.detector_.get());

  TEST_ASSERT_TRUE(runtime.set_detection_algorithm(DetectionAlgorithm::HIGH_ACCURACY));
  TEST_ASSERT_EQUAL_STRING("high_accuracy", runtime.get_snapshot().detector_name);
  TEST_ASSERT_EQUAL_FLOAT(HIGH_ACCURACY_DEFAULT_THRESHOLD, runtime.get_snapshot().threshold);
  TEST_ASSERT_FALSE(runtime.is_calibrating());
  assert_calibration(runtime.get_snapshot(), 0U, "none", "none");
  TEST_ASSERT_EQUAL(1, listener.detector_changes);
  TEST_ASSERT_EQUAL(1, listener.threshold_changes);

  runtime.csi_pipeline_.enabled_ = true;
  TEST_ASSERT_TRUE(runtime.set_detection_algorithm(DetectionAlgorithm::LIGHTWEIGHT));
  TEST_ASSERT_EQUAL_STRING("lightweight", runtime.get_snapshot().detector_name);
  TEST_ASSERT_EQUAL_FLOAT(LIGHTWEIGHT_DEFAULT_THRESHOLD, runtime.get_snapshot().threshold);
  TEST_ASSERT_TRUE(runtime.is_calibrating());
  TEST_ASSERT_EQUAL(1, listener.calibration_starts);
  assert_calibration(listener.last_start, 1U, "settings_change", "running");

  TEST_ASSERT_TRUE(runtime.set_detection_algorithm(DetectionAlgorithm::HIGH_ACCURACY));
  TEST_ASSERT_FALSE(runtime.is_calibrating());
  assert_calibration(listener.last_finish, 1U, "settings_change", "cancelled");
  assert_calibration(runtime.get_snapshot(), 1U, "settings_change", "cancelled");
  TEST_ASSERT_EQUAL(1, listener.calibration_finishes);
  TEST_ASSERT_FALSE(listener.last_calibration_success);

  TEST_ASSERT_TRUE(runtime.set_threshold(0.75f));
  TEST_ASSERT_EQUAL_FLOAT(0.75f, runtime.get_snapshot().threshold);
  TEST_ASSERT_TRUE(runtime.trigger_recalibration());
  TEST_ASSERT_EQUAL_FLOAT(HIGH_ACCURACY_DEFAULT_THRESHOLD, runtime.get_snapshot().threshold);
  TEST_ASSERT_TRUE(listener.last_calibration_success);
  // High Accuracy resets the threshold synchronously and never starts a new
  // Lightweight calibration.
  assert_calibration(runtime.get_snapshot(), 1U, "settings_change", "cancelled");
}

namespace {

struct MotionListener : DetectorListener {
  void on_motion_state_changed(const RuntimeSnapshot &snapshot) override {
    if (snapshot.ready_to_publish) {
      ++changes;
      last = snapshot;
    }
  }
  unsigned changes{0};
  RuntimeSnapshot last{};
};

void feed_motion_frame(EspIdfRuntime &runtime, bool moving, unsigned index, uint32_t spacing_us = 10000U,
                       uint8_t channel = 1U) {
  int8_t payload[HT20_CSI_LEN]{};
  const float swing = moving ? 10.0f * (1.0f + std::sin(0.15f * index)) : 0.0f;
  for (size_t j = 0; j < sizeof(payload); j += 2) {
    payload[j] = static_cast<int8_t>(40.0f + ((j / 2) % 2 ? swing : -swing));
  }
  for (uint8_t bin : HT20_CENTERED_ONLY_NULL_BINS) {
    payload[bin * 2] = 0;
  }
  wifi_csi_info_t info{};
  info.buf = payload;
  info.len = sizeof(payload);
  set_ht20_metadata(info);
  uint8_t header[24] = {0x48U};
  if (runtime.effective_config().traffic_generator_mode == TrafficGeneratorMode::EXTERNAL_HOST) {
    // Direct Null Data frames from a peer, with distinct sequence numbers.
    info.rx_ctrl.sig_len = sizeof(header) + 4U;
    info.mac[0] = 0x06U;
    std::memcpy(info.dmac, g_esp_wifi_mock.mac, 6);
    std::memcpy(header + 4, info.dmac, 6);
    std::memcpy(header + 10, info.mac, 6);
    header[22] = static_cast<uint8_t>(index << 4);
    header[23] = static_cast<uint8_t>(index >> 4);
    info.hdr = header;
  }
  info.rx_ctrl.channel = channel;
#if CONFIG_IDF_TARGET_ESP32C5
  if (channel > 14U) info.rx_ctrl.cur_bb_format = RX_BB_FORMAT_VHT;
#endif
  info.rx_ctrl.rssi = -40;
  esp_timer_mock::advance(spacing_us);
  info.rx_ctrl.timestamp = static_cast<uint32_t>(esp_timer_mock::time_us);
  runtime.csi_pipeline_.capture_service_.process_packet(&info);
  runtime.loop();
}

}  // namespace

#if CONFIG_IDF_TARGET_ESP32C5
void test_c5_vht20_presence_observes_motion_without_changing_its_transitions(void) {
  unsigned expected_start = 0, expected_end = 0;
  for (bool presence : {false, true}) {
    esp_timer_mock::reset(10000000, 0);
    esp_event_mock_reset();
    esp_wifi_mock_reset();
    RuntimeConfig config;
    config.experimental_presence = presence;
    config.detection_algorithm = DetectionAlgorithm::HIGH_ACCURACY;
    config.traffic_generator_mode = TrafficGeneratorMode::EXTERNAL_HOST;
    config.motion_on_hits = config.motion_off_hits = 1U;
    FakeCsiTrafficGenerator generator;
    FakeCsiTrafficIngress ingress;
    EspIdfRuntime runtime(config, generator, ingress);
    TEST_ASSERT_TRUE(runtime.setup());
    connect_c5(runtime);
    TEST_ASSERT_EQUAL(CsiCaptureProfile::VHT20, runtime.get_snapshot().csi_capture_profile);
    unsigned start = 0, end = 0;
    for (unsigned i = 1; i <= 610U; ++i) {
      feed_motion_frame(runtime, i > 200U && i <= 400U, i, 10000U, 48U);
      const auto sample = runtime.get_snapshot();
      if (!sample.ready_to_publish) continue;
      if (!start && sample.motion_state == MotionState::MOTION) start = i;
      if (start && !end && sample.motion_state == MotionState::IDLE) end = i;
    }
    TEST_ASSERT_TRUE(start > 200U && end > start);
    if (!presence) {
      expected_start = start;
      expected_end = end;
    } else {
      TEST_ASSERT_EQUAL(expected_start, start);
      TEST_ASSERT_EQUAL(expected_end, end);
      // The completed five-second vote includes the earlier motion pulse,
      // while the motion state has already returned to idle.
      const auto result = runtime.get_snapshot();
      TEST_ASSERT_EQUAL(MotionState::IDLE, result.motion_state);
      TEST_ASSERT_TRUE(result.presence_known && result.presence);
      TEST_ASSERT_FALSE(result.presence_score_valid);
      TEST_ASSERT_EQUAL_FLOAT(0.0f, result.presence_rates[0]);
    }
    runtime.shutdown();
  }
}

void test_c5_presence_at_50_pps_without_live_telemetry_rejects_sparse_input(void) {
  esp_timer_mock::reset(10000000, 0);
  RuntimeConfig config;
  config.experimental_presence = true;
  config.csi_target_pps = 50U;
  config.traffic_generator_mode = TrafficGeneratorMode::EXTERNAL_HOST;
  config.detection_algorithm = DetectionAlgorithm::HIGH_ACCURACY;
  FakeCsiTrafficGenerator generator;
  FakeCsiTrafficIngress ingress;
  EspIdfRuntime runtime(config, generator, ingress);
  runtime.set_live_telemetry_enabled(false);
  TEST_ASSERT_TRUE(runtime.setup());
  esp_netif_ip_info_t ip{};
  ip.ip.addr = 0x3701A8C0U;
  ip.gw.addr = 0x0101A8C0U;
  runtime.on_wifi_connected_(ip);

  const uint32_t spacing_us = 1000000U / config.csi_target_pps;
  unsigned packet = 0U;
  for (; packet < 30U * config.csi_target_pps; ++packet) {
    feed_motion_frame(runtime, true, packet, spacing_us);
    TEST_ASSERT_FALSE(runtime.get_snapshot().presence_score_valid);
  }
  for (unsigned i = 0; i < 5U; ++i) feed_motion_frame(runtime, true, packet++, spacing_us);
  TEST_ASSERT_TRUE(runtime.get_snapshot().presence_known);
  TEST_ASSERT_EQUAL_UINT8(0U, runtime.get_snapshot().presence_warmup_s);

  // Keep the link active at five packets per half-second, below the minimum.
  for (unsigned i = 0; i < 12U; ++i) feed_motion_frame(runtime, true, packet++, 100000U);
  TEST_ASSERT_TRUE(runtime.get_snapshot().presence_enabled);
  TEST_ASSERT_FALSE(runtime.get_snapshot().presence_known);
  runtime.shutdown();
}
#endif

void test_runtime_motion_callback_includes_the_transition_score(void) {
  for (bool telemetry : {false, true}) {
    esp_timer_mock::reset(10000000, 0);
    esp_event_mock_reset();
    esp_wifi_mock_reset();
    RuntimeConfig config;
    config.detection_algorithm = DetectionAlgorithm::HIGH_ACCURACY;
    config.motion_on_hits = config.motion_off_hits = 1U;
    FakeCsiTrafficGenerator generator;
    FakeCsiTrafficIngress ingress;
    MotionListener listener;
    EspIdfRuntime runtime(config, generator, ingress);
    runtime.set_listener(&listener);
    runtime.set_live_telemetry_enabled(telemetry);
    TEST_ASSERT_TRUE(runtime.setup());
    esp_netif_ip_info_t ip{};
    ip.ip.addr = ip.gw.addr = 0x0101A8C0U;
    runtime.on_wifi_connected_(ip);
    runtime.csi_pipeline_.traffic_filter_configured_ = false;

    const auto feed_until_ready_state = [&](bool moving) {
      const auto expected = moving ? MotionState::MOTION : MotionState::IDLE;
      for (unsigned i = 0; i < 250; ++i) {
        feed_motion_frame(runtime, moving, i);
        const auto snapshot = runtime.get_snapshot();
        if (snapshot.ready_to_publish && snapshot.motion_state == expected) {
          return;
        }
      }
    };
    feed_until_ready_state(false);
    TEST_ASSERT_TRUE(runtime.get_snapshot().ready_to_publish);
    TEST_ASSERT_EQUAL(0U, listener.changes);
    // One hit makes a stale score observable on both edges.
    for (bool moving : {true, false}) {
      const unsigned before = listener.changes;
      feed_until_ready_state(moving);
      TEST_ASSERT_EQUAL(before + 1U, listener.changes);
      TEST_ASSERT_EQUAL(moving, listener.last.motion_state == MotionState::MOTION);
      TEST_ASSERT_EQUAL(moving, listener.last.movement_metric > listener.last.threshold);
      TEST_ASSERT_EQUAL_FLOAT(runtime.detector_->get_motion_metric(), listener.last.movement_metric);
    }
    runtime.shutdown();
  }
}

void test_runtime_motion_callback_uses_the_threshold_that_just_settled(void) {
  for (bool telemetry : {false, true}) {
    esp_timer_mock::reset(10000000, 0);
    esp_event_mock_reset();
    esp_wifi_mock_reset();
    RuntimeConfig config;
    config.detection_algorithm = DetectionAlgorithm::LIGHTWEIGHT;
    config.threshold = LIGHTWEIGHT_MAX_THRESHOLD;
    config.motion_on_hits = 1U;
    config.evaluation_interval_ms = 50U;
    FakeCsiTrafficGenerator generator;
    FakeCsiTrafficIngress ingress;
    MotionListener listener;
    EspIdfRuntime runtime(config, generator, ingress);
    runtime.set_listener(&listener);
    runtime.set_live_telemetry_enabled(telemetry);
    TEST_ASSERT_TRUE(runtime.setup());
    esp_netif_ip_info_t ip{};
    ip.ip.addr = ip.gw.addr = 0x0101A8C0U;
    runtime.on_wifi_connected_(ip);
    runtime.csi_pipeline_.traffic_filter_configured_ = false;
    // A rejected startup keeps the configured threshold and allows it to settle.
    runtime.finish_threshold_calibration_(false);
    const int before = listener.threshold_changes;
    const unsigned block_packets =
        LIGHTWEIGHT_SETTLE_BLOCK_EVALUATIONS * config.evaluation_interval_ms * config.csi_target_pps / 1000U;
    const unsigned warmup = temporal_window_slots(config.csi_target_pps, config.window_size_ms);
    for (unsigned i = 0; i < warmup + (LIGHTWEIGHT_SETTLE_BLOCKS - 2U) * block_packets; ++i) {
      feed_motion_frame(runtime, false, i);
    }
    TEST_ASSERT_TRUE(runtime.get_snapshot().ready_to_publish);
    TEST_ASSERT_EQUAL_FLOAT(config.threshold, runtime.get_snapshot().threshold);
    // Movement in the last two blocks can cross only the lowered threshold.
    for (unsigned i = 0; i < 3U * block_packets && listener.changes == 0U; ++i) {
      feed_motion_frame(runtime, true, i);
    }
    TEST_ASSERT_EQUAL(1U, listener.changes);
    TEST_ASSERT_EQUAL(MotionState::MOTION, listener.last.motion_state);
    TEST_ASSERT_TRUE(listener.last.movement_metric > listener.last.threshold);
    TEST_ASSERT_EQUAL_FLOAT(runtime.get_snapshot().threshold, listener.last.threshold);
    TEST_ASSERT_EQUAL_FLOAT(listener.last.threshold, listener.last_threshold);
    TEST_ASSERT_EQUAL(before + 1, listener.threshold_changes);
    runtime.shutdown();
  }
}

void test_runtime_two_packets_per_second_stay_ready_until_input_expires(void) {
  esp_timer_mock::reset(10000000, 0);
  RuntimeConfig config;
  config.detection_algorithm = DetectionAlgorithm::HIGH_ACCURACY;
  config.csi_target_pps = 2U;
  config.window_size_ms = 1000U;
  FakeCsiTrafficGenerator generator;
  FakeCsiTrafficIngress ingress;
  EspIdfRuntime runtime(config, generator, ingress);
  TEST_ASSERT_TRUE(runtime.setup());
  esp_netif_ip_info_t ip{};
  ip.ip.addr = ip.gw.addr = 0x0101A8C0U;
  runtime.on_wifi_connected_(ip);
  runtime.csi_pipeline_.traffic_filter_configured_ = false;
  const uint32_t spacing_us = 1000000U / config.csi_target_pps;
  for (unsigned i = 0; i < 3U; ++i) {
    feed_motion_frame(runtime, false, i, spacing_us);
  }
  runtime.loop();
  TEST_ASSERT_TRUE(runtime.get_snapshot().ready_to_publish);
  for (unsigned i = 0; i < 6U; ++i) {
    // The arriving packet commits the previous one just as the older input expires.
    feed_motion_frame(runtime, false, i, spacing_us);
    TEST_ASSERT_TRUE(runtime.get_snapshot().ready_to_publish);
    TEST_ASSERT_EQUAL(2U, runtime.get_diagnostics().csi.occupancy_slots);
  }
  // The first late packet leaves the previous input at its deadline.
  const auto admitted = runtime.get_diagnostics().csi.admitted_total;
  esp_timer_mock::advance(spacing_us - 1U);
  runtime.loop();
  TEST_ASSERT_TRUE(runtime.get_snapshot().ready_to_publish);
  TEST_ASSERT_EQUAL(admitted, runtime.get_diagnostics().csi.admitted_total);
  esp_timer_mock::advance(1);
  runtime.loop();
  TEST_ASSERT_TRUE(runtime.get_snapshot().ready_to_publish);
  TEST_ASSERT_EQUAL(admitted + 1U, runtime.get_diagnostics().csi.admitted_total);
  TEST_ASSERT_EQUAL(2U, runtime.get_diagnostics().csi.occupancy_slots);

  // Resume the original cadence after a single 5 ms delay.
  constexpr uint32_t delay_us = 5000U;
  feed_motion_frame(runtime, false, 9U, delay_us);
  TEST_ASSERT_TRUE(runtime.get_snapshot().ready_to_publish);
  feed_motion_frame(runtime, false, 10U, spacing_us - delay_us);
  TEST_ASSERT_TRUE(runtime.get_snapshot().ready_to_publish);

  // Traffic stops. A late loop must not extend the final sample's lifetime.
  esp_timer_mock::advance(config.window_size_ms * 1000U - 1U);
  runtime.loop();
  TEST_ASSERT_TRUE(runtime.get_snapshot().ready_to_publish);
  TEST_ASSERT_EQUAL(admitted + 3U, runtime.get_diagnostics().csi.admitted_total);
  esp_timer_mock::advance(1);
  runtime.loop();
  TEST_ASSERT_FALSE(runtime.get_snapshot().ready_to_publish);
  TEST_ASSERT_EQUAL(0U, runtime.get_diagnostics().csi.occupancy_slots);
  runtime.shutdown();
}

void test_runtime_pending_sample_keeps_readiness_across_a_heartbeat_deadline(void) {
  struct HeartbeatListener : DetectorListener {
    void on_periodic_update(const RuntimeSnapshot &, uint32_t) override {
      esp_timer_mock::advance(200);
    }
  } listener;
  esp_timer_mock::reset(10000000, 0);
  RuntimeConfig config;
  config.detection_algorithm = DetectionAlgorithm::HIGH_ACCURACY;
  config.csi_target_pps = 2U;
  config.window_size_ms = 1000U;
  FakeCsiTrafficGenerator generator;
  FakeCsiTrafficIngress ingress;
  EspIdfRuntime runtime(config, generator, ingress);
  TEST_ASSERT_TRUE(runtime.setup());
  esp_netif_ip_info_t ip{};
  ip.ip.addr = ip.gw.addr = 0x0101A8C0U;
  runtime.on_wifi_connected_(ip);
  runtime.csi_pipeline_.traffic_filter_configured_ = false;
  for (unsigned i = 0; i < 3U; ++i) {
    feed_motion_frame(runtime, false, i, 500000U);
  }
  TEST_ASSERT_TRUE(runtime.get_snapshot().ready_to_publish);
  const auto last_arrival_us = esp_timer_mock::time_us;
  runtime.set_listener(&listener);

  // Capture sees the previous sample at 999.9 ms. The heartbeat pushes
  // the final snapshot past 1 s while the pending sample is only 500.1 ms old.
  esp_timer_mock::advance(499900);
  runtime.csi_pipeline_.last_heartbeat_ms_ = esp_timer_mock::time_us / 1000 - RUNTIME_HEARTBEAT_INTERVAL_MS;
  runtime.loop();
  TEST_ASSERT_EQUAL(last_arrival_us + 500100, esp_timer_mock::time_us);
  TEST_ASSERT_TRUE(runtime.get_snapshot().ready_to_publish);
  TEST_ASSERT_EQUAL(2U, runtime.get_diagnostics().csi.occupancy_slots);
  runtime.loop();
  TEST_ASSERT_EQUAL(3U, runtime.get_diagnostics().csi.admitted_total);
  esp_timer_mock::advance(499899);
  TEST_ASSERT_TRUE(runtime.get_snapshot().ready_to_publish);
  esp_timer_mock::advance(1);
  TEST_ASSERT_FALSE(runtime.get_snapshot().ready_to_publish);
  runtime.shutdown();
}

static void check_sparse_csi_readiness(uint32_t pps, uint32_t window_ms, uint32_t spacing_us) {
  esp_timer_mock::reset(10000000, 0);
  RuntimeConfig config;
  config.detection_algorithm = DetectionAlgorithm::HIGH_ACCURACY;
  config.csi_target_pps = pps;
  config.window_size_ms = window_ms;
  FakeCsiTrafficGenerator generator;
  FakeCsiTrafficIngress ingress;
  EspIdfRuntime runtime(config, generator, ingress);
  TEST_ASSERT_TRUE(runtime.setup());
  esp_netif_ip_info_t ip{};
  ip.ip.addr = ip.gw.addr = 0x0101A8C0U;
  runtime.on_wifi_connected_(ip);
  runtime.csi_pipeline_.traffic_filter_configured_ = false;

  // Poll between callbacks, including the instant the preceding input expires.
  constexpr uint32_t tick_us = 5000U;
  const unsigned slots = temporal_window_slots(pps, window_ms);
  for (unsigned i = 0; i < 12U; ++i) {
    for (uint32_t t = tick_us; t < spacing_us; t += tick_us) {
      esp_timer_mock::advance(tick_us);
      runtime.loop();
      if (i > slots) {
        TEST_ASSERT_TRUE(runtime.get_snapshot().ready_to_publish);
      }
    }
    feed_motion_frame(runtime, false, i, tick_us);
    if (i >= slots) {
      TEST_ASSERT_TRUE(runtime.get_snapshot().ready_to_publish);
      TEST_ASSERT_EQUAL(slots, runtime.get_diagnostics().csi.occupancy_slots);
    }
  }

  // The final sample expires exactly one window after its callback.
  esp_timer_mock::advance(window_ms * 1000U - 1U);
  runtime.loop();
  TEST_ASSERT_TRUE(runtime.get_snapshot().ready_to_publish);
  TEST_ASSERT_EQUAL(12U, runtime.get_diagnostics().csi.admitted_total);
  esp_timer_mock::advance(1);
  runtime.loop();
  TEST_ASSERT_FALSE(runtime.get_snapshot().ready_to_publish);
  TEST_ASSERT_EQUAL(0U, runtime.get_diagnostics().csi.occupancy_slots);

  // If the loop stalls until the retained sample itself expires, it must
  // neither be admitted on that deadline nor restore readiness.
  for (unsigned i = 12U; i <= 12U + slots; ++i) {
    feed_motion_frame(runtime, false, i, spacing_us);
  }
  TEST_ASSERT_TRUE(runtime.get_snapshot().ready_to_publish);
  const auto admitted = runtime.get_diagnostics().csi.admitted_total;
  esp_timer_mock::advance(window_ms * 1000U);
  runtime.loop();
  TEST_ASSERT_FALSE(runtime.get_snapshot().ready_to_publish);
  TEST_ASSERT_EQUAL(admitted, runtime.get_diagnostics().csi.admitted_total);
  runtime.shutdown();
}

void test_runtime_one_packet_per_second_keeps_a_1500_ms_window_ready(void) {
  check_sparse_csi_readiness(1U, 1500U, 1000000U);
}

void test_runtime_two_packets_per_second_with_jitter_stay_ready_between_callbacks(void) {
  check_sparse_csi_readiness(2U, 1000U, 505000U);
  check_sparse_csi_readiness(2U, 1001U, 505000U);
}

void test_runtime_readiness_requires_valid_recent_csi_and_recovers_after_quality_gap(void) {
  RuntimeConfig config;
  config.detection_algorithm = DetectionAlgorithm::HIGH_ACCURACY;
  FakeCsiTrafficGenerator generator;
  FakeCsiTrafficIngress ingress;
  EspIdfRuntime runtime(config, generator, ingress);
  DetectorListener listener;
  runtime.set_listener(&listener);
  TEST_ASSERT_TRUE(runtime.setup());
  runtime.set_live_telemetry_enabled(true);
  esp_netif_ip_info_t ip_info{};
  ip_info.ip.addr = ip_info.gw.addr = 0x0101A8C0U;
  runtime.on_wifi_connected_(ip_info);
  TEST_ASSERT_FALSE(runtime.get_snapshot().ready_to_publish);
  // This test isolates hardware admission and availability. Frame provenance
  // has its own suite, so the synthetic callback needs no fabricated IP header.
  runtime.csi_pipeline_.traffic_filter_configured_ = false;
  int8_t payload[128];
  std::fill_n(payload, 128, int8_t{20});
  for (uint8_t bin : HT20_CENTERED_ONLY_NULL_BINS) {
    payload[bin * 2] = payload[bin * 2 + 1] = 0;
  }
  wifi_csi_info_t info{};
  info.buf = payload;
  info.len = sizeof(payload);
  set_ht20_metadata(info);
  info.rx_ctrl.channel = 1;
  info.rx_ctrl.rssi = -40;
  esp_timer_mock::reset(10000000, 0);
  const auto feed = [&](unsigned count) {
    for (unsigned i = 0; i < count; ++i) {
      esp_timer_mock::advance(10000);
      info.rx_ctrl.timestamp = static_cast<uint32_t>(esp_timer_mock::time_us);
      runtime.csi_pipeline_.capture_service_.process_packet(&info);
      runtime.loop();
    }
  };
  feed(125);
  TEST_ASSERT_TRUE(runtime.get_snapshot().ready_to_publish);
  const int live_updates = listener.live_updates;
  TEST_ASSERT_TRUE(live_updates > 0);
  const float last_score = runtime.get_snapshot().movement_metric;
  info.rx_ctrl.rx_state = 1;
  feed(110);
  TEST_ASSERT_FALSE(runtime.get_snapshot().ready_to_publish);
  TEST_ASSERT_EQUAL(live_updates, listener.live_updates);
  TEST_ASSERT_EQUAL_FLOAT(last_score, runtime.get_snapshot().movement_metric);
  TEST_ASSERT_EQUAL(110, runtime.csi_pipeline_.capture_service_.rx_error_packets());
  info.rx_ctrl.rx_state = 0;
  feed(125);
  TEST_ASSERT_TRUE(runtime.get_snapshot().ready_to_publish);
  TEST_ASSERT_TRUE(listener.live_updates > live_updates);
}

void test_runtime_readiness_holds_brief_coverage_dips_and_drops_on_real_loss(void) {
  RuntimeConfig config;
  config.detection_algorithm = DetectionAlgorithm::HIGH_ACCURACY;
  FakeCsiTrafficGenerator generator;
  FakeCsiTrafficIngress ingress;
  EspIdfRuntime runtime(config, generator, ingress);
  TEST_ASSERT_TRUE(runtime.setup());
  esp_netif_ip_info_t ip_info{};
  ip_info.ip.addr = ip_info.gw.addr = 0x0101A8C0U;
  runtime.on_wifi_connected_(ip_info);
  runtime.csi_pipeline_.traffic_filter_configured_ = false;
  int8_t payload[128];
  std::fill_n(payload, 128, int8_t{20});
  for (uint8_t bin : HT20_CENTERED_ONLY_NULL_BINS) {
    payload[bin * 2] = payload[bin * 2 + 1] = 0;
  }
  wifi_csi_info_t info{};
  info.buf = payload;
  info.len = sizeof(payload);
  set_ht20_metadata(info);
  info.rx_ctrl.channel = 1;
  info.rx_ctrl.rssi = -40;
  esp_timer_mock::reset(10000000, 0);
  unsigned unready_loops = 0U;
  unsigned held_heartbeats = 0U;
  const auto feed = [&](unsigned count, uint32_t spacing_us) {
    for (unsigned i = 0; i < count; ++i) {
      esp_timer_mock::advance(spacing_us);
      info.rx_ctrl.timestamp = static_cast<uint32_t>(esp_timer_mock::time_us);
      const uint32_t heartbeat_ms = runtime.csi_pipeline_.last_heartbeat_ms_;
      const float metric = runtime.snapshot_.movement_metric;
      runtime.csi_pipeline_.capture_service_.process_packet(&info);
      runtime.loop();
      const RuntimeSnapshot snapshot = runtime.get_snapshot();
      if (!snapshot.ready_to_publish) {
        unready_loops++;
      } else if (!runtime.detector_->is_ready() &&
                 runtime.csi_pipeline_.last_heartbeat_ms_ != heartbeat_ms) {
        // A heartbeat inside a held dip keeps the last metric instead of
        // publishing the one the detector cleared.
        held_heartbeats++;
        TEST_ASSERT_EQUAL_FLOAT(metric, snapshot.movement_metric);
      }
    }
  };
  feed(125, 10000U);
  TEST_ASSERT_TRUE(runtime.get_snapshot().ready_to_publish);

  // A 400 ms hole leaves the window at 60% valid slots, under the 70% floor,
  // for most of a second while input keeps arriving: readiness holds.
  unready_loops = 0U;
  esp_timer_mock::advance(400000);
  runtime.loop();
  // Stand in for the last published metric, which this flat input keeps at 0.
  runtime.snapshot_.movement_metric = 0.5f;
  feed(120, 10000U);
  TEST_ASSERT_EQUAL(0, unready_loops);
  TEST_ASSERT_TRUE(held_heartbeats > 0U);
  TEST_ASSERT_TRUE(runtime.detector_->is_ready());

  // Coverage that stays under the floor clears readiness one window after it
  // first dips: half rate reaches the floor after 600 ms, then 1 s of grace.
  unready_loops = 0U;
  feed(90, 20000U);
  TEST_ASSERT_TRUE(unready_loops > 0U && unready_loops <= 15U);
  TEST_ASSERT_FALSE(runtime.detector_->is_ready());
  TEST_ASSERT_FALSE(runtime.get_snapshot().ready_to_publish);
  TEST_ASSERT_TRUE(runtime.readiness_gate_.reason() == SensingReadinessReason::LOW_COVERAGE);
  feed(125, 10000U);
  TEST_ASSERT_TRUE(runtime.get_snapshot().ready_to_publish);

  // Input that stops clears readiness once it is one window old.
  esp_timer_mock::advance(1000000);
  runtime.loop();
  TEST_ASSERT_FALSE(runtime.get_snapshot().ready_to_publish);
  TEST_ASSERT_TRUE(runtime.readiness_gate_.reason() == SensingReadinessReason::INPUT_STALE);
  runtime.shutdown();
}

void test_runtime_detector_configuration_preserves_the_requested_threshold(void) {
  RuntimeConfig config;
  config.detection_algorithm = DetectionAlgorithm::HIGH_ACCURACY;
  config.threshold = 0.73f;
  FakeCsiTrafficGenerator traffic_generator;
  FakeCsiTrafficIngress traffic_ingress;
  EspIdfRuntime runtime(config, traffic_generator, traffic_ingress);

  TEST_ASSERT_TRUE(runtime.setup());
  TEST_ASSERT_EQUAL_FLOAT(0.73f, runtime.config_.threshold);
  TEST_ASSERT_EQUAL_FLOAT(0.73f, runtime.get_snapshot().threshold);
  TEST_ASSERT_EQUAL_FLOAT(0.73f, runtime.detector_->get_threshold());

  esp_netif_ip_info_t ip_info{};
  ip_info.ip.addr = 0x0101A8C0U;
  ip_info.gw.addr = 0x0101A8C0U;
  runtime.on_wifi_connected_(ip_info);
  TEST_ASSERT_FALSE(runtime.get_snapshot().ready_to_publish);
  TEST_ASSERT_EQUAL_FLOAT(0.73f, runtime.get_snapshot().threshold);
  TEST_ASSERT_EQUAL_FLOAT(0.73f, runtime.detector_->get_threshold());

  TEST_ASSERT_TRUE(runtime.set_threshold(0.68f));
  runtime.on_wifi_disconnected_();
  runtime.on_wifi_connected_(ip_info);
  wifi_event_sta_scan_done_t scan_done{};
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_SCAN_DONE, &scan_done);
  TEST_ASSERT_EQUAL(ESP_OK, runtime.wifi_lifecycle_.process_pending_events());
  TEST_ASSERT_FALSE(runtime.get_snapshot().ready_to_publish);
  TEST_ASSERT_EQUAL_FLOAT(0.68f, runtime.get_snapshot().threshold);
  TEST_ASSERT_EQUAL_FLOAT(0.68f, runtime.detector_->get_threshold());

  TEST_ASSERT_TRUE(runtime.start_raw_collection(&accept_raw_packet, nullptr));
  TEST_ASSERT_TRUE(runtime.stop_raw_collection(RawCsiStopReason::REQUESTED));
  TEST_ASSERT_EQUAL_FLOAT(0.68f, runtime.get_snapshot().threshold);
  TEST_ASSERT_EQUAL_FLOAT(0.68f, runtime.detector_->get_threshold());
  runtime.shutdown();
}

void test_runtime_calibration_consumes_evaluations_resets_on_gaps_and_finishes(void) {
  RuntimeConfig config;
  config.detection_algorithm = DetectionAlgorithm::LIGHTWEIGHT;
  FakeCsiTrafficGenerator traffic_generator;
  FakeCsiTrafficIngress traffic_ingress;
  EspIdfRuntime runtime(config, traffic_generator, traffic_ingress);
  DetectorListener listener;
  runtime.set_listener(&listener);
  TEST_ASSERT_TRUE(runtime.setup());
  esp_netif_ip_info_t ip_info{};
  ip_info.ip.addr = 0x0101A8C0U;
  ip_info.gw.addr = 0x0101A8C0U;
  runtime.on_wifi_connected_(ip_info);
  TEST_ASSERT_TRUE(runtime.is_calibrating());
  const uint16_t target = runtime.get_snapshot().calibration_target_packets;
  int8_t csi[HT20_CSI_LEN];
  std::fill(std::begin(csi), std::end(csi), 8);
  TEST_ASSERT_FALSE(EspIdfRuntime::threshold_calibration_packet_callback_(
      nullptr, csi, sizeof(csi), -50, true, 1U, false));
  TEST_ASSERT_TRUE(runtime.handle_threshold_calibration_packet_(csi, sizeof(csi), -50, false, 1U, false));
  TEST_ASSERT_EQUAL(0, runtime.get_snapshot().calibration_packets);
  // An evaluation cannot count calibration packets before the detector is ready.
  TEST_ASSERT_TRUE(runtime.handle_threshold_calibration_packet_(csi, sizeof(csi), -50, true, 1U, false));
  TEST_ASSERT_EQUAL(0, runtime.get_snapshot().calibration_packets);
  for (uint32_t index = 0; index < target && runtime.get_snapshot().calibration_packets < 2U; ++index) {
    TEST_ASSERT_TRUE(EspIdfRuntime::threshold_calibration_packet_callback_(
        &runtime, csi, sizeof(csi), -50, true, 1U, false));
  }
  TEST_ASSERT_EQUAL(2, runtime.get_snapshot().calibration_packets);
  TEST_ASSERT_TRUE(runtime.handle_threshold_calibration_packet_(csi, sizeof(csi), -50, true, 1U, true));
  TEST_ASSERT_EQUAL(1, runtime.get_snapshot().calibration_packets);
  for (uint32_t index = 0; index < target && runtime.threshold_calibration_active_.load(); ++index) {
    TEST_ASSERT_TRUE(runtime.handle_threshold_calibration_packet_(csi, sizeof(csi), -50, true, 1U, false));
  }
  TEST_ASSERT_FALSE(runtime.threshold_calibration_active_.load());
  TEST_ASSERT_EQUAL(target, runtime.get_snapshot().calibration_packets);
  runtime.loop();
  TEST_ASSERT_FALSE(runtime.is_calibrating());
  TEST_ASSERT_EQUAL(1, listener.calibration_finishes);
  TEST_ASSERT_TRUE(listener.last_calibration_success);
  TEST_ASSERT_EQUAL_FLOAT(runtime.detector_->get_threshold(), runtime.get_snapshot().threshold);
  TEST_ASSERT_EQUAL_FLOAT(runtime.get_snapshot().threshold, runtime.get_snapshot().startup_threshold);
  TEST_ASSERT_EQUAL(0, runtime.get_snapshot().calibration_target_packets);
  TEST_ASSERT_FALSE(runtime.handle_threshold_calibration_packet_(csi, sizeof(csi), -50, true, 1U, false));
  runtime.loop();
  TEST_ASSERT_EQUAL(1, listener.calibration_finishes);
  runtime.shutdown();
}

// One calibration evaluation of `kCalibrationStep` packets: flat CSI is a quiet
// room, and a slowly swinging spread across subcarriers is someone moving.
constexpr uint32_t kCalibrationStep = 25U;

void feed_calibration_evaluation(EspIdfRuntime &runtime, bool motion, uint32_t &packet_index) {
  int8_t csi[HT20_CSI_LEN];
  for (uint32_t step = 0U; step < kCalibrationStep; ++step, ++packet_index) {
    const float swing = motion ? 10.0f * (1.0f + std::sin(0.15f * static_cast<float>(packet_index))) : 0.0f;
    for (size_t index = 0U; index < sizeof(csi); ++index) {
      const float spread = ((index / 2U) % 2U == 0U) ? swing : -swing;
      csi[index] = static_cast<int8_t>(index % 2U == 0U ? 40.0f + spread : 0.0f);
    }
    (void) runtime.handle_threshold_calibration_packet_(
        csi, sizeof(csi), -50, step + 1U == kCalibrationStep, kCalibrationStep, false);
  }
}

void feed_quiet_calibration(EspIdfRuntime &runtime, uint32_t &packet_index) {
  for (uint32_t guard = 0U; guard < 400U && runtime.threshold_calibration_active_.load(); ++guard) {
    feed_calibration_evaluation(runtime, false, packet_index);
  }
}

float run_quiet_startup_calibration(EspIdfRuntime &runtime, uint32_t &packet_index) {
  feed_quiet_calibration(runtime, packet_index);
  runtime.loop();
  TEST_ASSERT_FALSE(runtime.is_calibrating());
  return runtime.detector_->get_threshold();
}

void test_runtime_recalibration_during_motion_keeps_the_live_threshold(void) {
  RuntimeConfig config;
  config.runtime_detector_selection_enabled = true;
  config.detection_algorithm = DetectionAlgorithm::LIGHTWEIGHT;
  FakeCsiTrafficGenerator traffic_generator;
  FakeCsiTrafficIngress traffic_ingress;
  EspIdfRuntime runtime(config, traffic_generator, traffic_ingress);
  DetectorListener listener;
  runtime.set_listener(&listener);
  TEST_ASSERT_TRUE(runtime.setup());
  esp_netif_ip_info_t ip_info{};
  ip_info.ip.addr = 0x0101A8C0U;
  ip_info.gw.addr = 0x0101A8C0U;
  runtime.on_wifi_connected_(ip_info);
  // Startup calibration has no trusted threshold; the detector ceiling guards it.
  TEST_ASSERT_TRUE(runtime.calibration_motion_guard_.active());
  TEST_ASSERT_EQUAL_FLOAT(runtime.detector_->calibration_motion_ceiling(),
                          runtime.calibration_motion_guard_.reference_threshold());
  uint32_t packet_index = 0U;
  const float live_threshold = run_quiet_startup_calibration(runtime, packet_index);
  TEST_ASSERT_TRUE(listener.last_calibration_success);
  assert_calibration(listener.last_start, 1U, "boot", "running");
  assert_calibration(listener.last_finish, 1U, "boot", "success");
  assert_calibration(runtime.get_snapshot(), 1U, "boot", "success");
  TEST_ASSERT_TRUE(live_threshold < 0.5f);

  // Someone keeps moving after pressing Recalibrate: every window restarts
  // until no full window fits in the budget, then the live threshold stays.
  TEST_ASSERT_TRUE(runtime.trigger_recalibration());
  const uint32_t target = runtime.get_snapshot().calibration_target_packets;
  uint32_t evaluations = 0U;
  for (; evaluations < 1000U && runtime.threshold_calibration_active_.load(); ++evaluations) {
    feed_calibration_evaluation(runtime, true, packet_index);
  }
  runtime.loop();
  TEST_ASSERT_FALSE(runtime.is_calibrating());
  TEST_ASSERT_EQUAL_FLOAT(live_threshold, runtime.detector_->get_threshold());
  TEST_ASSERT_FALSE(listener.last_calibration_success);
  assert_calibration(listener.last_finish, 2U, "manual", "failure");
  assert_calibration(runtime.get_snapshot(), 2U, "manual", "failure");
  TEST_ASSERT_TRUE(evaluations * kCalibrationStep <= CALIBRATION_MOTION_BUDGET_WINDOWS * target);
  TEST_ASSERT_EQUAL_FLOAT(live_threshold, runtime.get_snapshot().threshold);

  // Motion at the start restarts the window; the quiet remainder calibrates.
  TEST_ASSERT_TRUE(runtime.trigger_recalibration());
  for (uint32_t index = 0U; index < 12U; ++index) {
    feed_calibration_evaluation(runtime, true, packet_index);
  }
  TEST_ASSERT_TRUE(runtime.calibration_motion_guard_.restarts() > 0U);
  assert_calibration(runtime.get_snapshot(), 3U, "manual", "running");
  const float recalibrated = run_quiet_startup_calibration(runtime, packet_index);
  TEST_ASSERT_TRUE(listener.last_calibration_success);
  assert_calibration(listener.last_finish, 3U, "manual", "success");
  TEST_ASSERT_FLOAT_WITHIN(1e-4f, live_threshold, recalibrated);
  TEST_ASSERT_FALSE(runtime.calibration_motion_guard_.active());

  // A detector switch drops the live reference; the ceiling still guards.
  TEST_ASSERT_TRUE(runtime.set_detection_algorithm(DetectionAlgorithm::HIGH_ACCURACY));
  TEST_ASSERT_TRUE(runtime.set_detection_algorithm(DetectionAlgorithm::LIGHTWEIGHT));
  TEST_ASSERT_TRUE(runtime.is_calibrating());
  TEST_ASSERT_EQUAL_FLOAT(runtime.detector_->calibration_motion_ceiling(),
                          runtime.calibration_motion_guard_.reference_threshold());
  runtime.shutdown();
}

void test_runtime_traffic_change_restarts_a_running_calibration(void) {
  RuntimeConfig config;
  config.detection_algorithm = DetectionAlgorithm::LIGHTWEIGHT;
  FakeCsiTrafficGenerator traffic_generator;
  FakeCsiTrafficIngress traffic_ingress;
  EspIdfRuntime runtime(config, traffic_generator, traffic_ingress);
  DetectorListener listener;
  runtime.set_listener(&listener);
  TEST_ASSERT_TRUE(runtime.setup());
  esp_netif_ip_info_t ip_info{};
  ip_info.ip.addr = 0x0101A8C0U;
  ip_info.gw.addr = 0x0101A8C0U;
  runtime.on_wifi_connected_(ip_info);
  TEST_ASSERT_TRUE(runtime.is_calibrating());
  uint32_t packet_index = 0U;
  for (uint32_t guard = 0U; guard < 40U && runtime.get_snapshot().calibration_packets == 0U; ++guard) {
    feed_calibration_evaluation(runtime, false, packet_index);
  }
  TEST_ASSERT_TRUE(runtime.get_snapshot().calibration_packets > 0U);

  // PING and DNS share the capture profile, so nothing else cancels the
  // calibration: its ping evidence must not become the DNS baseline.
  assert_calibration(runtime.get_snapshot(), 1U, "boot", "running");
  TEST_ASSERT_TRUE(runtime.set_traffic_generator_mode(TrafficGeneratorMode::DNS));
  assert_calibration(runtime.get_snapshot(), 2U, "settings_change", "running");
  runtime.loop();
  TEST_ASSERT_TRUE(runtime.is_calibrating());
  TEST_ASSERT_EQUAL(0, runtime.get_snapshot().calibration_packets);
  TEST_ASSERT_EQUAL(1, listener.calibration_starts);
  TEST_ASSERT_EQUAL(0, listener.calibration_finishes);
  // A manual request during calibration is still refused.
  TEST_ASSERT_FALSE(runtime.trigger_recalibration());
  TEST_ASSERT_TRUE(runtime.set_traffic_generator_mode(TrafficGeneratorMode::DNS));
  assert_calibration(runtime.get_snapshot(), 2U, "settings_change", "running");

  run_quiet_startup_calibration(runtime, packet_index);
  TEST_ASSERT_TRUE(listener.last_calibration_success);
  TEST_ASSERT_EQUAL(1, listener.calibration_finishes);
  TEST_ASSERT_TRUE(runtime.calibrated_setup_.traffic_generator_mode == TrafficGeneratorMode::DNS);
  assert_calibration(listener.last_finish, 2U, "settings_change", "success");
  TEST_ASSERT_FALSE(listener.last_finish.ready_to_publish);
  TEST_ASSERT_FALSE(runtime.get_snapshot().ready_to_publish);
  runtime.shutdown();
  assert_calibration(runtime.get_snapshot(), 2U, "settings_change", "success");
}

void test_runtime_calibration_id_follows_only_effective_source_changes(void) {
  RuntimeConfig config;
  config.detection_algorithm = DetectionAlgorithm::LIGHTWEIGHT;
  FakeCsiTrafficGenerator generator;
  FakeCsiTrafficIngress ingress;
  EspIdfRuntime runtime(config, generator, ingress);
  TEST_ASSERT_TRUE(runtime.setup());
  TEST_ASSERT_TRUE(runtime.set_traffic_generator_mode(TrafficGeneratorMode::DNS));
  assert_calibration(runtime.get_snapshot(), 0U, "none", "none");
  esp_netif_ip_info_t ip{};
  ip.ip.addr = ip.gw.addr = 0x0101A8C0U;
  runtime.on_wifi_connected_(ip);
  assert_calibration(runtime.get_snapshot(), 1U, "boot", "running");
  const char *target = "10:b4:1d:e8:ec:00";
  TEST_ASSERT_EQUAL(kSupportsWifiRaw, runtime.set_traffic_generator_target_mac(target));
  assert_calibration(runtime.get_snapshot(), 1U, "boot", "running");
  if (kSupportsWifiRaw) {
    TEST_ASSERT_TRUE(runtime.set_traffic_generator_mode(TrafficGeneratorMode::WIFI_RAW));
    assert_calibration(runtime.get_snapshot(), 2U, "settings_change", "running");
    TEST_ASSERT_TRUE(runtime.set_traffic_generator_target_mac("auto"));
    assert_calibration(runtime.get_snapshot(), 3U, "settings_change", "running");
    TEST_ASSERT_TRUE(runtime.set_traffic_generator_target_mac("auto"));
    assert_calibration(runtime.get_snapshot(), 3U, "settings_change", "running");
  }
  const uint32_t id = runtime.get_snapshot().calibration_id;
  TEST_ASSERT_TRUE(runtime.start_raw_collection(&accept_raw_packet, nullptr));
  assert_calibration(runtime.get_snapshot(), id, kSupportsWifiRaw ? "settings_change" : "boot", "cancelled");
  TEST_ASSERT_TRUE(runtime.stop_raw_collection(RawCsiStopReason::REQUESTED));
  assert_calibration(runtime.get_snapshot(), id + 1U, "automatic", "running");
  TEST_ASSERT_TRUE(runtime.start_raw_collection(&accept_raw_packet, nullptr));
  assert_calibration(runtime.get_snapshot(), id + 1U, "automatic", "cancelled");
  runtime.shutdown();
  assert_calibration(runtime.get_snapshot(), id + 1U, "automatic", "cancelled");
}

void test_runtime_detector_cancellation_rejects_reentrant_source_changes(void) {
  class ChangeSource : public DetectorListener {
   public:
    EspIdfRuntime *runtime{nullptr};
    void on_calibration_finished(const RuntimeSnapshot &snapshot, bool success) override {
      DetectorListener::on_calibration_finished(snapshot, success);
      if (success) return;
      if (kSupportsWifiRaw) {
        TEST_ASSERT_FALSE(runtime->set_traffic_generator_target_mac("10:b4:1d:e8:ec:00"));
      }
      TEST_ASSERT_FALSE(runtime->set_traffic_generator_mode(TrafficGeneratorMode::DNS));
    }
  } listener;
  RuntimeConfig config;
  config.runtime_detector_selection_enabled = true;
  if (kSupportsWifiRaw) config.traffic_generator_mode = TrafficGeneratorMode::WIFI_RAW;
  FakeCsiTrafficGenerator generator;
  FakeCsiTrafficIngress ingress;
  EspIdfRuntime runtime(config, generator, ingress);
  listener.runtime = &runtime;
  runtime.set_listener(&listener);
  TEST_ASSERT_TRUE(runtime.setup());
  esp_netif_ip_info_t ip{};
  ip.ip.addr = ip.gw.addr = 0x0101A8C0U;
  runtime.on_wifi_connected_(ip);
  TEST_ASSERT_TRUE(runtime.set_detection_algorithm(DetectionAlgorithm::HIGH_ACCURACY));
  TEST_ASSERT_EQUAL(config.traffic_generator_mode, runtime.effective_config().traffic_generator_mode);
  TEST_ASSERT_EQUAL_STRING(config.traffic_generator_target_mac.c_str(),
                           runtime.effective_config().traffic_generator_target_mac.c_str());
  TEST_ASSERT_EQUAL_STRING("high_accuracy", runtime.get_snapshot().detector_name);
  assert_calibration(runtime.get_snapshot(), 1U, "boot", "cancelled");
  TEST_ASSERT_EQUAL(1, listener.calibration_starts);
  TEST_ASSERT_EQUAL(1, listener.calibration_finishes);
  TEST_ASSERT_TRUE(runtime.set_traffic_generator_mode(TrafficGeneratorMode::DNS));
  runtime.shutdown();
}

class RearmOnCancellation : public DetectorListener {
 public:
  RuntimeFrontendController *owner{nullptr};
  std::string events;
  void on_calibration_started(const RuntimeSnapshot &state) override {
    DetectorListener::on_calibration_started(state);
    events += "start" + std::to_string(state.calibration_id);
  }
  void on_calibration_finished(const RuntimeSnapshot &state, bool success) override {
    DetectorListener::on_calibration_finished(state, success);
    if (success) return;
    events += "end" + std::to_string(state.calibration_id);
    auto *controller = owner;
    owner = nullptr;
    if (controller == nullptr) return;
    controller->set_services_armed(false);
    controller->set_services_armed(true);
  }
  void on_motion_state_changed(const RuntimeSnapshot &state) override {
    events += "idle" + std::to_string(state.calibration_id);
  }
};

// An external source stops synchronously. An asynchronous worker waiting
// to exit would mask a premature rearm from inside the cancellation.
void start_external_sensing(RuntimeFrontendController &controller, FakeUdpDatagramSocket &socket,
                            RearmOnCancellation &listener, RearmOnCancellation &observer) {
  g_esp_netif_mock.ip_addr = 0x3701A8C0U;
  g_esp_netif_mock.gw_addr = 0x0101A8C0U;
  use_sensing_protocols();
  controller.config().runtime_detector_selection_enabled = true;
  controller.config().traffic_generator_mode = TrafficGeneratorMode::EXTERNAL_HOST;
  listener.owner = &controller;
  TEST_ASSERT_TRUE(controller.set_observer(&observer));
  TEST_ASSERT_TRUE(controller.setup(&listener));
  const auto &runtime = static_cast<const EspIdfRuntime &>(*controller.runtime_);
  static_cast<UDPListener &>(runtime.csi_traffic_service_.traffic_ingress_).socket_ = &socket;
  controller.loop();
  assert_calibration(controller.snapshot(), 1U, "boot", "running");
  TEST_ASSERT_TRUE(socket.opened);
}

void test_controller_rearm_during_detector_switch_cannot_calibrate_the_old_detector(void) {
  FakeUdpDatagramSocket socket;
  RearmOnCancellation listener, observer;
  RuntimeFrontendController controller;
  start_external_sensing(controller, socket, listener, observer);
  TEST_ASSERT_TRUE(controller.set_detection_algorithm(DetectionAlgorithm::HIGH_ACCURACY));
  TEST_ASSERT_NULL(listener.owner);
  TEST_ASSERT_TRUE(controller.services_armed());
  controller.loop();
  TEST_ASSERT_TRUE(socket.opened);
  auto &runtime = static_cast<EspIdfRuntime &>(*controller.runtime_);
  uint32_t packet_index = 0U;
  feed_quiet_calibration(runtime, packet_index);
  controller.loop();
  TEST_ASSERT_EQUAL_STRING("high_accuracy", controller.snapshot().detector_name);
  TEST_ASSERT_EQUAL_FLOAT(runtime_default_threshold(DetectionAlgorithm::HIGH_ACCURACY),
                          controller.snapshot().threshold);
  assert_calibration(controller.snapshot(), 1U, "boot", "cancelled");
  TEST_ASSERT_EQUAL_STRING("start1end1idle1", listener.events.c_str());
  TEST_ASSERT_EQUAL_STRING(listener.events.c_str(), observer.events.c_str());
  controller.shutdown();
}

void test_controller_rearm_from_cancellation_delivers_idle_before_the_next_start(void) {
  for (const bool channel_change : {false, true}) {
    FakeUdpDatagramSocket socket;
    RearmOnCancellation listener, observer;
    RuntimeFrontendController controller;
    start_external_sensing(controller, socket, listener, observer);
    if (channel_change) {
      static_cast<EspIdfRuntime &>(*controller.runtime_).on_csi_channel_changed_(6U, 11U);
    } else {
      controller.set_services_armed(false);
    }
    TEST_ASSERT_NULL(listener.owner);
    TEST_ASSERT_TRUE(controller.services_armed());
    controller.loop();
    assert_calibration(controller.snapshot(), 2U, "automatic", "running");
    TEST_ASSERT_TRUE(socket.opened);
    TEST_ASSERT_EQUAL(2U, socket.open_calls);
    TEST_ASSERT_EQUAL_STRING("start1end1idle1start2", listener.events.c_str());
    TEST_ASSERT_EQUAL_STRING(listener.events.c_str(), observer.events.c_str());
    controller.shutdown();
  }
}

void test_controller_restart_requested_during_a_threshold_write_needs_a_retry(void) {
  class RestartListener : public DetectorListener {
   public:
    RuntimeFrontendController *owner{nullptr};
    DetectorListener next;
    void on_threshold_changed(const RuntimeSnapshot &state) override {
      DetectorListener::on_threshold_changed(state);
      owner->shutdown();
      TEST_ASSERT_FALSE(owner->setup(&next));
    }
  } listener;
  RuntimeFrontendController controller;
  listener.owner = &controller;
  TEST_ASSERT_TRUE(controller.setup(&listener));
  TEST_ASSERT_TRUE(controller.set_threshold(0.77f));
  TEST_ASSERT_EQUAL(1, listener.threshold_changes);
  TEST_ASSERT_FALSE(controller.is_setup_complete());
  TEST_ASSERT_TRUE(controller.setup(&listener.next));
  TEST_ASSERT_TRUE(controller.set_threshold(0.65f));
  TEST_ASSERT_EQUAL(1, listener.next.threshold_changes);
  TEST_ASSERT_EQUAL_FLOAT(0.65f, listener.next.last_threshold);
  controller.shutdown();
}

void test_runtime_high_accuracy_reset_preserves_completion_across_a_detector_switch(void) {
  class SwitchOnThreshold : public DetectorListener {
   public:
    EspIdfRuntime *runtime{nullptr};
    void on_threshold_changed(const RuntimeSnapshot &snapshot) override {
      if (std::strcmp(snapshot.detector_name, "high_accuracy") == 0) {
        TEST_ASSERT_TRUE(runtime->set_detection_algorithm(DetectionAlgorithm::LIGHTWEIGHT));
      }
    }
  } listener;
  RuntimeConfig config;
  config.detection_algorithm = DetectionAlgorithm::HIGH_ACCURACY;
  config.runtime_detector_selection_enabled = true;
  FakeCsiTrafficGenerator generator;
  FakeCsiTrafficIngress ingress;
  EspIdfRuntime runtime(config, generator, ingress);
  TEST_ASSERT_TRUE(runtime.setup());
  esp_netif_ip_info_t ip{};
  ip.ip.addr = ip.gw.addr = 0x0101A8C0U;
  runtime.on_wifi_connected_(ip);
  listener.runtime = &runtime;
  runtime.set_listener(&listener);
  TEST_ASSERT_TRUE(runtime.trigger_recalibration());
  TEST_ASSERT_EQUAL(1, listener.calibration_finishes);
  TEST_ASSERT_TRUE(listener.last_calibration_success);
  TEST_ASSERT_EQUAL_STRING("high_accuracy", listener.last_finish.detector_name);
  assert_calibration(listener.last_finish, 0U, "none", "none");
  TEST_ASSERT_EQUAL(1, listener.calibration_starts);
  assert_calibration(runtime.get_snapshot(), 1U, "settings_change", "running");
  runtime.shutdown();
}

void test_controller_keeps_the_last_nested_edit_across_callbacks_and_restart(void) {
  enum class Command { RESET, THRESHOLD, SWITCH };
  class EditListener : public DetectorListener {
   public:
    RuntimeFrontendController *owner{nullptr};
    bool switch_back{false};
    void on_threshold_changed(const RuntimeSnapshot &) override {
      if (!owner) return;
      auto *controller = owner;
      owner = nullptr;
      if (switch_back) {
        TEST_ASSERT_TRUE(controller->set_detection_algorithm(DetectionAlgorithm::LIGHTWEIGHT));
      } else {
        TEST_ASSERT_TRUE(controller->set_threshold(0.73f));
      }
    }
  };
  // The outer command reaches High Accuracy before the callback. The
  // innermost successful command determines both live and restart state.
  for (const auto command : {Command::RESET, Command::THRESHOLD, Command::SWITCH}) {
    for (const bool switch_back : {false, true}) {
      EditListener listener;
      RuntimeFrontendController controller;
      auto &config = controller.config();
      config.runtime_detector_selection_enabled = true;
      config.detection_algorithm = command == Command::SWITCH ? DetectionAlgorithm::LIGHTWEIGHT
                                                              : DetectionAlgorithm::HIGH_ACCURACY;
      TEST_ASSERT_TRUE(controller.setup(&listener));
      listener.owner = &controller;
      listener.switch_back = switch_back;
      switch (command) {
        case Command::RESET: TEST_ASSERT_TRUE(controller.trigger_recalibration()); break;
        case Command::THRESHOLD: TEST_ASSERT_TRUE(controller.set_threshold(0.65f)); break;
        case Command::SWITCH: TEST_ASSERT_TRUE(controller.set_detection_algorithm(DetectionAlgorithm::HIGH_ACCURACY)); break;
      }
      TEST_ASSERT_NULL(listener.owner);
      if (command == Command::RESET) {
        TEST_ASSERT_EQUAL(1, listener.calibration_finishes);
        TEST_ASSERT_EQUAL_STRING("high_accuracy", listener.last_finish.detector_name);
        TEST_ASSERT_EQUAL_FLOAT(runtime_default_threshold(DetectionAlgorithm::HIGH_ACCURACY), listener.last_finish.threshold);
      }
      const auto detector = switch_back ? DetectionAlgorithm::LIGHTWEIGHT : DetectionAlgorithm::HIGH_ACCURACY;
      const float threshold = switch_back ? runtime_default_threshold(detector) : 0.73f;
      auto verify = [&]() {
        TEST_ASSERT_EQUAL(detector, controller.effective_config().detection_algorithm);
        TEST_ASSERT_EQUAL_STRING(detection_algorithm_name(detector), controller.snapshot().detector_name);
        TEST_ASSERT_EQUAL_FLOAT(threshold, controller.effective_config().threshold);
        TEST_ASSERT_EQUAL_FLOAT(threshold, controller.config().threshold);
        TEST_ASSERT_EQUAL_FLOAT(threshold, controller.snapshot().threshold);
      };
      verify();
      controller.shutdown();
      TEST_ASSERT_TRUE(controller.setup(&listener));
      verify();
      controller.shutdown();
    }
  }
}

void test_runtime_blocks_nested_raw_transitions_during_cancellation(void) {
  class ChangeOnCancel : public DetectorListener {
   public:
    EspIdfRuntime *runtime{nullptr};
    bool called{false};
    bool accepted{false};
    void on_calibration_finished(const RuntimeSnapshot &snapshot, bool) override {
      if (snapshot.calibration_result != CalibrationResult::CANCELLED) return;
      called = true;
      accepted = runtime->operation_state() == RuntimeOperationState::RAW_COLLECTION
                     ? runtime->stop_raw_collection(RawCsiStopReason::SHUTDOWN)
                     : runtime->start_raw_collection(accept_raw_packet, nullptr);
    }
  };
  for (const bool raw : {true, false}) {
    RuntimeConfig config;
    config.runtime_detector_selection_enabled = true;
    FakeCsiTrafficGenerator generator;
    FakeCsiTrafficIngress ingress;
    ChangeOnCancel listener;
    EspIdfRuntime runtime(config, generator, ingress);
    listener.runtime = &runtime;
    runtime.set_listener(&listener);
    TEST_ASSERT_TRUE(runtime.setup());
    esp_netif_ip_info_t ip{};
    ip.ip.addr = ip.gw.addr = 0x0101A8C0U;
    runtime.on_wifi_connected_(ip);
    if (raw) TEST_ASSERT_TRUE(runtime.start_raw_collection(accept_raw_packet, nullptr));
    else TEST_ASSERT_TRUE(runtime.set_detection_algorithm(DetectionAlgorithm::HIGH_ACCURACY));
    TEST_ASSERT_TRUE(listener.called);
    TEST_ASSERT_FALSE(listener.accepted);
    TEST_ASSERT_EQUAL(raw, runtime.operation_state() == RuntimeOperationState::RAW_COLLECTION);
    if (raw) TEST_ASSERT_TRUE(runtime.stop_raw_collection(RawCsiStopReason::SHUTDOWN));
    runtime.shutdown();
  }
}

void test_runtime_rearm_from_a_stop_notification_resumes_capture(void) {
  class RearmListener : public DetectorListener {
   public:
    EspIdfRuntime *runtime{nullptr};
    void on_motion_state_changed(const RuntimeSnapshot &) override {
      auto *pending = runtime;
      runtime = nullptr;
      if (pending) pending->set_services_armed(true);
    }
  } listener;
  FakeCsiTrafficGenerator generator;
  FakeCsiTrafficIngress ingress;
  EspIdfRuntime runtime(RuntimeConfig{}, generator, ingress);
  runtime.set_listener(&listener);
  TEST_ASSERT_TRUE(runtime.setup());
  esp_netif_ip_info_t ip{};
  ip.ip.addr = ip.gw.addr = 0x0101A8C0U;
  runtime.on_wifi_connected_(ip);
  listener.runtime = &runtime;
  runtime.set_services_armed(false);
  TEST_ASSERT_NULL(listener.runtime);
  runtime.loop();
  assert_calibration(runtime.get_snapshot(), 2U, "automatic", "running");
  TEST_ASSERT_TRUE(runtime.csi_pipeline_.is_enabled());
  TEST_ASSERT_TRUE(runtime.start_raw_collection(accept_raw_packet, nullptr));
  TEST_ASSERT_TRUE(runtime.stop_raw_collection(RawCsiStopReason::SHUTDOWN));
  runtime.shutdown();
}

void test_runtime_profile_change_keeps_traffic_stopped_if_cancellation_disarms_sensing(void) {
  if (!kSupportsWifiRaw) TEST_IGNORE_MESSAGE("wifi_raw is not supported on this target");
  class DisarmListener : public DetectorListener {
   public:
    EspIdfRuntime *runtime{nullptr};
    void on_calibration_finished(const RuntimeSnapshot &snapshot, bool) override {
      if (snapshot.calibration_result == CalibrationResult::CANCELLED) runtime->set_services_armed(false);
    }
  } listener;
  RuntimeConfig config;
  config.traffic_generator_mode = TrafficGeneratorMode::WIFI_RAW;
  FakeCsiTrafficGenerator generator;
  FakeCsiTrafficIngress ingress;
  EspIdfRuntime runtime(config, generator, ingress);
  listener.runtime = &runtime;
  runtime.set_listener(&listener);
  TEST_ASSERT_TRUE(runtime.setup());
  esp_netif_ip_info_t ip{};
  ip.ip.addr = ip.gw.addr = 0x0101A8C0U;
  runtime.on_wifi_connected_(ip);
  TEST_ASSERT_TRUE(runtime.set_traffic_generator_mode(TrafficGeneratorMode::PING));
  assert_calibration(runtime.get_snapshot(), 1U, "boot", "cancelled");
  TEST_ASSERT_FALSE(generator.running);
  TEST_ASSERT_FALSE(runtime.csi_pipeline_.is_enabled());
  runtime.set_services_armed(true);
  TEST_ASSERT_TRUE(generator.running);
  TEST_ASSERT_EQUAL(CsiCaptureProfile::HT20, runtime.get_snapshot().csi_capture_profile);
  runtime.shutdown();
}

void test_runtime_profile_change_rearms_once_after_cancellation(void) {
  if (!kSupportsWifiRaw) TEST_IGNORE_MESSAGE("wifi_raw is not supported on this target");
  class RearmListener : public DetectorListener {
   public:
    EspIdfRuntime *runtime{nullptr};
    void on_calibration_finished(const RuntimeSnapshot &state, bool success) override {
      DetectorListener::on_calibration_finished(state, success);
      if (state.calibration_result != CalibrationResult::CANCELLED) return;
      runtime->set_services_armed(false);
      runtime->set_services_armed(true);
    }
  } listener;
  RuntimeConfig config;
  config.traffic_generator_mode = TrafficGeneratorMode::WIFI_RAW;
  FakeCsiTrafficGenerator generator;
  FakeCsiTrafficIngress ingress;
  EspIdfRuntime runtime(config, generator, ingress);
  listener.runtime = &runtime;
  runtime.set_listener(&listener);
  TEST_ASSERT_TRUE(runtime.setup());
  esp_netif_ip_info_t ip{};
  ip.ip.addr = ip.gw.addr = 0x0101A8C0U;
  runtime.on_wifi_connected_(ip);
  TEST_ASSERT_TRUE(runtime.set_traffic_generator_mode(TrafficGeneratorMode::PING));
  runtime.loop();
  assert_calibration(runtime.get_snapshot(), 2U, "automatic", "running");
  TEST_ASSERT_EQUAL(1, listener.calibration_finishes);
  TEST_ASSERT_EQUAL(2, listener.calibration_starts);
  TEST_ASSERT_TRUE(generator.running);
  TEST_ASSERT_EQUAL(TrafficGeneratorMode::PING, generator.mode);
  TEST_ASSERT_EQUAL(CsiCaptureProfile::HT20, runtime.get_snapshot().csi_capture_profile);
  runtime.shutdown();
}

class DeferredTrafficGenerator : public FakeCsiTrafficGenerator {
 public:
  bool stopping{false};
  bool ready{true};
  bool is_quiescent() const override { return !stopping && !running; }
  bool has_live_worker() const override { return running && ready; }
  bool consume_start_failure() override {
    if (ready || !running || start_result) return false;
    running = false;
    return true;
  }
};

void test_runtime_discards_previous_source_evidence_during_deferred_traffic_changes(void) {
  for (const bool change_target : {false, true}) {
    if (change_target && !kSupportsWifiRaw) continue;
    for (const bool completed_before_change : {true, false}) {
      RuntimeConfig config;
      if (change_target) config.traffic_generator_mode = TrafficGeneratorMode::WIFI_RAW;
      DeferredTrafficGenerator generator;
      FakeCsiTrafficIngress ingress;
      DetectorListener listener;
      EspIdfRuntime runtime(config, generator, ingress);
      runtime.set_listener(&listener);
      TEST_ASSERT_TRUE(runtime.setup());
      esp_netif_ip_info_t ip{};
      ip.ip.addr = ip.gw.addr = 0x0101A8C0U;
      runtime.on_wifi_connected_(ip);
      const float threshold = runtime.get_snapshot().threshold;
      uint32_t packet_index = 0U;
      if (completed_before_change) {
        // The last packet posted the result. loop() has not consumed it yet.
        feed_quiet_calibration(runtime, packet_index);
        TEST_ASSERT_FALSE(runtime.threshold_calibration_active_.load());
      }
      generator.stopping = true;
      if (change_target) {
        TEST_ASSERT_TRUE(runtime.set_traffic_generator_target_mac("10:b4:1d:e8:ec:00"));
      } else {
        TEST_ASSERT_TRUE(runtime.set_traffic_generator_mode(TrafficGeneratorMode::DNS));
      }
      TEST_ASSERT_FALSE(generator.is_quiescent());
      if (!completed_before_change) {
        feed_quiet_calibration(runtime, packet_index);
        TEST_ASSERT_EQUAL(0U, runtime.get_snapshot().calibration_packets);
      }
      runtime.loop();
      TEST_ASSERT_EQUAL(0, listener.calibration_finishes);
      TEST_ASSERT_EQUAL_FLOAT(threshold, runtime.get_snapshot().threshold);
      TEST_ASSERT_FALSE(runtime.calibrated_setup_.valid);
      generator.stopping = false;
      TEST_ASSERT_TRUE(generator.is_quiescent());
      runtime.loop();
      assert_calibration(runtime.get_snapshot(), 2U, "settings_change", "running");
      TEST_ASSERT_EQUAL(0U, runtime.get_snapshot().calibration_packets);
      run_quiet_startup_calibration(runtime, packet_index);
      assert_calibration(listener.last_finish, 2U, "settings_change", "success");
      TEST_ASSERT_EQUAL(1, listener.calibration_finishes);
      runtime.shutdown();
    }
  }
}

void test_runtime_cancels_the_previous_calibration_when_a_traffic_change_fails(void) {
  enum class Failure { START, WORKER, ALLOCATION };
  for (const auto failure : {Failure::START, Failure::WORKER, Failure::ALLOCATION}) {
    DeferredTrafficGenerator generator;
    FakeCsiTrafficIngress ingress;
    DetectorListener listener;
    EspIdfRuntime runtime(RuntimeConfig{}, generator, ingress);
    runtime.set_listener(&listener);
    TEST_ASSERT_TRUE(runtime.setup());
    esp_netif_ip_info_t ip{};
    ip.ip.addr = ip.gw.addr = 0x0101A8C0U;
    runtime.on_wifi_connected_(ip);
    uint32_t packet_index = 0U;
    feed_quiet_calibration(runtime, packet_index);
    generator.stopping = failure != Failure::WORKER;
    generator.ready = failure != Failure::WORKER;
    TEST_ASSERT_TRUE(runtime.set_traffic_generator_mode(TrafficGeneratorMode::DNS));
    TEST_ASSERT_FALSE(generator.is_quiescent());
    TEST_ASSERT_FALSE(generator.has_live_worker());
    generator.stopping = false;
    generator.start_result = failure == Failure::ALLOCATION;
    reject_calibrator_allocation = failure == Failure::ALLOCATION;
    runtime.loop();
    reject_calibrator_allocation = false;
    TEST_ASSERT_EQUAL(1, listener.faults);
    TEST_ASSERT_EQUAL(1, listener.calibration_finishes);
    assert_calibration(listener.last_finish, 1U, "boot", "cancelled");
    TEST_ASSERT_FALSE(runtime.calibrated_setup_.valid);
    TEST_ASSERT_EQUAL(failure == Failure::ALLOCATION, runtime.trigger_recalibration());
    runtime.shutdown();
  }
}

void test_runtime_rejects_recalibration_with_stopped_capture(void) {
  for (const bool disarm : {false, true}) {
    FakeCsiTrafficGenerator generator;
    FakeCsiTrafficIngress ingress;
    EspIdfRuntime runtime(RuntimeConfig{}, generator, ingress);
    TEST_ASSERT_TRUE(runtime.setup());
    esp_netif_ip_info_t ip{};
    ip.ip.addr = ip.gw.addr = 0x0101A8C0U;
    runtime.on_wifi_connected_(ip);
    if (disarm) runtime.set_services_armed(false);
    else runtime.on_wifi_disconnected_();
    TEST_ASSERT_FALSE(runtime.trigger_recalibration());
    assert_calibration(runtime.get_snapshot(), 1U, "boot", "cancelled");
    if (disarm) runtime.set_services_armed(true);
    else runtime.on_wifi_connected_(ip);
    assert_calibration(runtime.get_snapshot(), 2U, "automatic", "running");
    runtime.shutdown();
  }
}

void test_runtime_applies_only_the_latest_source_when_traffic_changes_overlap(void) {
  DeferredTrafficGenerator generator;
  FakeCsiTrafficIngress ingress;
  EspIdfRuntime runtime(RuntimeConfig{}, generator, ingress);
  TEST_ASSERT_TRUE(runtime.setup());
  esp_netif_ip_info_t ip{};
  ip.ip.addr = ip.gw.addr = 0x0101A8C0U;
  runtime.on_wifi_connected_(ip);
  generator.stopping = true;
  TEST_ASSERT_TRUE(runtime.set_traffic_generator_mode(TrafficGeneratorMode::DNS));
  TEST_ASSERT_FALSE(generator.is_quiescent());
  // The old worker stops before loop() can run the first pending change.
  generator.stopping = false;
  TEST_ASSERT_TRUE(generator.is_quiescent());
  TEST_ASSERT_TRUE(runtime.set_traffic_generator_mode(TrafficGeneratorMode::DNS_TCP));
  runtime.loop();
  TEST_ASSERT_TRUE(generator.has_live_worker());
  TEST_ASSERT_EQUAL(TrafficGeneratorMode::DNS_TCP, generator.mode);
  TEST_ASSERT_EQUAL(2U, generator.start_calls);
  assert_calibration(runtime.get_snapshot(), 2U, "settings_change", "running");
  uint32_t packet_index = 0U;
  run_quiet_startup_calibration(runtime, packet_index);
  assert_calibration(runtime.get_snapshot(), 2U, "settings_change", "success");
  runtime.shutdown();
}

void test_runtime_defers_new_calibration_id_until_the_new_source_is_live(void) {
  DeferredTrafficGenerator generator;
  FakeCsiTrafficIngress ingress;
  RuntimeConfig config;
  config.runtime_detector_selection_enabled = true;
  EspIdfRuntime runtime(config, generator, ingress);
  TEST_ASSERT_TRUE(runtime.setup());
  esp_netif_ip_info_t ip{};
  ip.ip.addr = ip.gw.addr = 0x0101A8C0U;
  runtime.on_wifi_connected_(ip);
  assert_calibration(runtime.get_snapshot(), 1U, "boot", "running");
  generator.ready = false;
  TEST_ASSERT_TRUE(runtime.set_traffic_generator_mode(TrafficGeneratorMode::DNS));
  TEST_ASSERT_FALSE(generator.has_live_worker());
  runtime.loop();
  assert_calibration(runtime.get_snapshot(), 1U, "boot", "running");
  generator.ready = true;
  TEST_ASSERT_TRUE(generator.has_live_worker());
  runtime.loop();
  assert_calibration(runtime.get_snapshot(), 2U, "settings_change", "running");
  runtime.loop();
  assert_calibration(runtime.get_snapshot(), 2U, "settings_change", "running");

  // Changing the detector while a second source waits must not start a
  // calibration on the previous source, then replace it on the next loop.
  generator.ready = false;
  TEST_ASSERT_TRUE(runtime.set_traffic_generator_mode(TrafficGeneratorMode::PING));
  TEST_ASSERT_FALSE(generator.has_live_worker());
  TEST_ASSERT_TRUE(runtime.set_detection_algorithm(DetectionAlgorithm::HIGH_ACCURACY));
  TEST_ASSERT_TRUE(runtime.set_detection_algorithm(DetectionAlgorithm::LIGHTWEIGHT));
  assert_calibration(runtime.get_snapshot(), 2U, "settings_change", "cancelled");
  TEST_ASSERT_FALSE(runtime.trigger_recalibration());
  generator.ready = true;
  TEST_ASSERT_TRUE(generator.has_live_worker());
  runtime.loop();
  assert_calibration(runtime.get_snapshot(), 3U, "settings_change", "running");
  runtime.shutdown();
}

void test_runtime_startup_calibration_during_motion_keeps_the_default(void) {
  RuntimeConfig config;
  config.detection_algorithm = DetectionAlgorithm::LIGHTWEIGHT;
  FakeCsiTrafficGenerator traffic_generator;
  FakeCsiTrafficIngress traffic_ingress;
  EspIdfRuntime runtime(config, traffic_generator, traffic_ingress);
  DetectorListener listener;
  runtime.set_listener(&listener);
  TEST_ASSERT_TRUE(runtime.setup());
  esp_netif_ip_info_t ip_info{};
  ip_info.ip.addr = 0x0101A8C0U;
  ip_info.gw.addr = 0x0101A8C0U;
  runtime.on_wifi_connected_(ip_info);
  const float default_threshold = runtime.detector_->get_threshold();
  const uint32_t target = runtime.get_snapshot().calibration_target_packets;

  // Someone keeps moving through boot: no window stays under the ceiling, so
  // the calibration fails instead of learning a threshold near 1.0.
  uint32_t packet_index = 0U;
  uint32_t evaluations = 0U;
  for (; evaluations < 1000U && runtime.threshold_calibration_active_.load(); ++evaluations) {
    feed_calibration_evaluation(runtime, true, packet_index);
  }
  runtime.loop();
  TEST_ASSERT_FALSE(runtime.is_calibrating());
  TEST_ASSERT_FALSE(listener.last_calibration_success);
  TEST_ASSERT_TRUE(evaluations * kCalibrationStep <=
                   CALIBRATION_MOTION_BUDGET_WINDOWS * target);
  TEST_ASSERT_EQUAL_FLOAT(default_threshold, runtime.detector_->get_threshold());
  TEST_ASSERT_EQUAL_FLOAT(default_threshold, runtime.get_snapshot().threshold);
  runtime.shutdown();
}

void test_runtime_rejects_invalid_detector_geometry_before_starting_services(void) {
  for (int field = 0; field < 3; ++field) {
    RuntimeConfig config;
    if (field == 0) config.csi_target_pps = RUNTIME_CSI_TARGET_PPS_MIN - 1U;
    if (field == 1) config.window_size_ms = RUNTIME_WINDOW_SIZE_MS_MAX + 1U;
    if (field == 2) config.threshold = -0.5f;
    FakeCsiTrafficGenerator generator;
    FakeCsiTrafficIngress ingress;
    EspIdfRuntime runtime(config, generator, ingress);
    DetectorListener listener;
    runtime.set_listener(&listener);
    TEST_ASSERT_FALSE(runtime.setup());
    TEST_ASSERT_EQUAL(1, listener.faults);
    TEST_ASSERT_EQUAL(0U, generator.start_calls);
    TEST_ASSERT_EQUAL(0U, ingress.start_calls);
    runtime.shutdown();
  }
}

void test_runtime_default_threshold_follows_the_configured_detector(void) {
  for (const auto algorithm : {DetectionAlgorithm::LIGHTWEIGHT, DetectionAlgorithm::HIGH_ACCURACY}) {
    RuntimeConfig config;
    config.detection_algorithm = algorithm;
    FakeCsiTrafficGenerator generator;
    FakeCsiTrafficIngress ingress;
    EspIdfRuntime runtime(config, generator, ingress);
    TEST_ASSERT_TRUE(runtime.setup());
    TEST_ASSERT_EQUAL_FLOAT(runtime_default_threshold(algorithm), runtime.get_snapshot().threshold);
    TEST_ASSERT_EQUAL_FLOAT(runtime_default_threshold(algorithm), runtime.effective_config().threshold);
    runtime.shutdown();
  }
}

void test_runtime_ignores_saved_controls_unless_persistence_is_enabled(void) {
  TEST_ASSERT_EQUAL(ESP_OK, save_runtime_motion_hits(7U, 5U));
  RuntimeConfig config;
  FakeCsiTrafficGenerator generator;
  FakeCsiTrafficIngress ingress;
  {
    EspIdfRuntime runtime(config, generator, ingress);
    TEST_ASSERT_TRUE(runtime.setup());
    TEST_ASSERT_EQUAL_UINT8(config.motion_on_hits, runtime.effective_config().motion_on_hits);
    TEST_ASSERT_TRUE(runtime.set_motion_hits(9U, 8U));
    runtime.shutdown();
  }
  uint8_t motion_on_hits = 0U;
  uint8_t motion_off_hits = 0U;
  bool has_saved_value = false;
  TEST_ASSERT_EQUAL(ESP_OK, load_runtime_motion_hits(&motion_on_hits, &motion_off_hits, &has_saved_value));
  TEST_ASSERT_TRUE(has_saved_value);
  TEST_ASSERT_EQUAL_UINT8(7U, motion_on_hits);
}

void test_runtime_rejects_invalid_or_unpersisted_controls_without_changing_config(void) {
  RuntimeConfig config;
  config.persist_runtime_overrides = true;
  config.runtime_detector_selection_enabled = true;
  FakeCsiTrafficGenerator generator;
  FakeCsiTrafficIngress ingress;
  EspIdfRuntime runtime(config, generator, ingress);
  TEST_ASSERT_TRUE(runtime.setup());
  TEST_ASSERT_FALSE(runtime.set_motion_hits(RUNTIME_MOTION_HITS_MIN - 1U, config.motion_off_hits));
  TEST_ASSERT_FALSE(runtime.set_motion_hits(config.motion_on_hits, 0U));
  TEST_ASSERT_FALSE(runtime.set_traffic_generator_mode(static_cast<TrafficGeneratorMode>(255)));
  TEST_ASSERT_FALSE(runtime.set_detection_algorithm(static_cast<DetectionAlgorithm>(255)));
  TEST_ASSERT_FALSE(runtime.set_threshold(-1.0f));
  nvs_mock_set_open_result(ESP_FAIL);
  TEST_ASSERT_FALSE(runtime.set_motion_hits(7U, 5U));
  TEST_ASSERT_FALSE(runtime.set_traffic_generator_mode(TrafficGeneratorMode::DNS));
  TEST_ASSERT_FALSE(runtime.set_detection_algorithm(DetectionAlgorithm::HIGH_ACCURACY));
  TEST_ASSERT_TRUE(runtime.effective_config().traffic_generator_mode == config.traffic_generator_mode);
  TEST_ASSERT_TRUE(runtime.effective_config().detection_algorithm == config.detection_algorithm);
  TEST_ASSERT_EQUAL(config.motion_on_hits, runtime.effective_config().motion_on_hits);
  TEST_ASSERT_EQUAL(config.motion_off_hits, runtime.effective_config().motion_off_hits);
  runtime.shutdown();
}

void test_runtime_external_traffic_recovers_motion_after_ping_start_fails(void) {
  for (auto algorithm : {DetectionAlgorithm::LIGHTWEIGHT, DetectionAlgorithm::HIGH_ACCURACY}) {
    esp_timer_mock::reset(10000000, 0);
    g_esp_wifi_mock.mac[0] = 0x02U;
    RuntimeConfig config;
    config.detection_algorithm = algorithm;
    config.traffic_generator_mode = TrafficGeneratorMode::PING;
    TrafficGeneratorService generator;
    FakeCsiTrafficIngress ingress;
    MotionListener listener;
    EspIdfRuntime runtime(config, generator, ingress);
    runtime.set_listener(&listener);
    TEST_ASSERT_TRUE(runtime.setup());
    esp_netif_ip_info_t ip{};
    ip.ip.addr = 0x3701A8C0U;  // No gateway or explicit ping target.
    runtime.on_wifi_connected_(ip);
    TEST_ASSERT_EQUAL(1, listener.faults);
    TEST_ASSERT_FALSE(runtime.get_snapshot().ready_to_publish);

    TEST_ASSERT_TRUE(runtime.set_traffic_generator_mode(TrafficGeneratorMode::EXTERNAL_HOST));
    runtime.set_services_armed(true);
    runtime.loop();
    TEST_ASSERT_TRUE(ingress.is_running());
    TEST_ASSERT_FALSE(runtime.get_snapshot().ready_to_publish);
    if (algorithm == DetectionAlgorithm::LIGHTWEIGHT) {
      assert_calibration(runtime.get_snapshot(), 1U, "settings_change", "running");
      uint32_t packet_index = 0U;
      run_quiet_startup_calibration(runtime, packet_index);
    }
    for (unsigned i = 0; i < 250U; ++i) feed_motion_frame(runtime, false, i);
    TEST_ASSERT_TRUE(runtime.get_snapshot().ready_to_publish);
    TEST_ASSERT_EQUAL(0U, listener.changes);
    for (unsigned i = 250U; i < 500U && listener.changes == 0U; ++i) feed_motion_frame(runtime, true, i);
    TEST_ASSERT_EQUAL(1U, listener.changes);
    TEST_ASSERT_EQUAL(MotionState::MOTION, listener.last.motion_state);
    TEST_ASSERT_EQUAL(1, listener.faults);
    runtime.shutdown();
  }
}

void test_runtime_restores_internal_traffic_when_external_source_cannot_start(void) {
  RuntimeConfig config;
  config.detection_algorithm = DetectionAlgorithm::HIGH_ACCURACY;
  FakeCsiTrafficGenerator generator;
  FakeCsiTrafficIngress ingress;
  EspIdfRuntime runtime(config, generator, ingress);
  DetectorListener listener;
  runtime.set_listener(&listener);
  TEST_ASSERT_TRUE(runtime.setup());
  esp_netif_ip_info_t ip_info{};
  ip_info.ip.addr = ip_info.gw.addr = 0x0101A8C0U;
  runtime.on_wifi_connected_(ip_info);
  ingress.start_result = false;
  TEST_ASSERT_FALSE(runtime.set_traffic_generator_mode(TrafficGeneratorMode::EXTERNAL_HOST));
  TEST_ASSERT_TRUE(runtime.effective_config().traffic_generator_mode == TrafficGeneratorMode::PING);
  TEST_ASSERT_TRUE(generator.is_running());
  TEST_ASSERT_FALSE(ingress.is_running());
  TEST_ASSERT_EQUAL(1, listener.faults);
  generator.start_result = false;
  TEST_ASSERT_FALSE(runtime.set_traffic_generator_mode(TrafficGeneratorMode::DNS));
  TEST_ASSERT_TRUE(runtime.effective_config().traffic_generator_mode == config.traffic_generator_mode);
  TEST_ASSERT_FALSE(generator.is_running());
  TEST_ASSERT_TRUE(listener.faults > 1);
  runtime.shutdown();
}

void test_runtime_traffic_updates_roll_back_when_persistence_fails(void) {
  RuntimeConfig config;
  config.persist_runtime_overrides = true;
  EspIdfRuntime runtime(config);
  nvs_mock_set_open_result(ESP_FAIL);

  TEST_ASSERT_FALSE(runtime.set_traffic_generator_mode(TrafficGeneratorMode::EXTERNAL_HOST));
  TEST_ASSERT_TRUE(runtime.config_.traffic_generator_mode == TrafficGeneratorMode::PING);
  TEST_ASSERT_FALSE(runtime.set_traffic_generator_mode(TrafficGeneratorMode::DNS_TCP));
  TEST_ASSERT_TRUE(runtime.config_.traffic_generator_mode == TrafficGeneratorMode::PING);
}

void test_runtime_detector_adaptation_emits_threshold_changed_without_live_telemetry(void) {
  RuntimeConfig config;
  config.threshold = 0.80f;
  EspIdfRuntime runtime(config);
  DetectorListener listener;
  runtime.set_listener(&listener);
  TEST_ASSERT_TRUE(runtime.configure_detector_());
  runtime.set_live_telemetry_enabled(false);

  TEST_ASSERT_TRUE(runtime.detector_->set_threshold(0.42f));
  runtime.loop();
  TEST_ASSERT_EQUAL(1, listener.threshold_changes);
  TEST_ASSERT_EQUAL_FLOAT(0.42f, listener.last_threshold);
  TEST_ASSERT_EQUAL_FLOAT(0.42f, runtime.get_snapshot().threshold);
  TEST_ASSERT_EQUAL_FLOAT(0.42f, runtime.config_.threshold);

  runtime.loop();
  TEST_ASSERT_EQUAL(1, listener.threshold_changes);
}

void test_runtime_motion_hits_runtime_updates_pipeline_and_persists(void) {
  RuntimeConfig config;
  config.persist_runtime_overrides = true;
  config.detection_algorithm = DetectionAlgorithm::LIGHTWEIGHT;
  EspIdfRuntime runtime(config);
  TEST_ASSERT_TRUE(runtime.configure_detector_());
  runtime.csi_pipeline_.init(runtime.detector_.get());

  TEST_ASSERT_TRUE(runtime.set_motion_hits(8U, 6U));
  TEST_ASSERT_EQUAL_UINT8(8U, runtime.csi_pipeline_.motion_on_hits_);
  TEST_ASSERT_EQUAL_UINT8(6U, runtime.csi_pipeline_.motion_off_hits_);

  uint8_t saved_motion_on_hits = 0U;
  uint8_t saved_motion_off_hits = 0U;
  bool has_saved_value = false;
  TEST_ASSERT_EQUAL(ESP_OK,
                    load_runtime_motion_hits(&saved_motion_on_hits, &saved_motion_off_hits, &has_saved_value));
  TEST_ASSERT_TRUE(has_saved_value);
  TEST_ASSERT_EQUAL_UINT8(8U, saved_motion_on_hits);
  TEST_ASSERT_EQUAL_UINT8(6U, saved_motion_off_hits);
}

void test_runtime_setup_loads_all_persisted_runtime_controls(void) {
  TEST_ASSERT_EQUAL(ESP_OK, save_runtime_detection_algorithm(DetectionAlgorithm::HIGH_ACCURACY));
  TEST_ASSERT_EQUAL(ESP_OK, save_runtime_motion_hits(8U, 6U));
  TEST_ASSERT_EQUAL(ESP_OK, save_runtime_traffic_generator_mode(TrafficGeneratorMode::EXTERNAL_HOST));

  RuntimeConfig config;

  config.persist_runtime_overrides = true;
  config.runtime_detector_selection_enabled = true;
  config.detection_algorithm = DetectionAlgorithm::LIGHTWEIGHT;
  config.motion_on_hits = 4U;
  config.motion_off_hits = 3U;
  config.traffic_generator_mode = TrafficGeneratorMode::PING;
  FakeCsiTrafficGenerator traffic_generator;
  FakeCsiTrafficIngress traffic_ingress;
  EspIdfRuntime runtime(config, traffic_generator, traffic_ingress);

  TEST_ASSERT_TRUE(runtime.setup());
  const RuntimeConfig &effective = runtime.effective_config();
  TEST_ASSERT_TRUE(effective.detection_algorithm == DetectionAlgorithm::HIGH_ACCURACY);
  TEST_ASSERT_EQUAL_FLOAT(HIGH_ACCURACY_DEFAULT_THRESHOLD, effective.threshold);
  TEST_ASSERT_EQUAL_UINT8(8U, effective.motion_on_hits);
  TEST_ASSERT_EQUAL_UINT8(6U, effective.motion_off_hits);
  TEST_ASSERT_TRUE(effective.traffic_generator_mode == TrafficGeneratorMode::EXTERNAL_HOST);
  TEST_ASSERT_TRUE(runtime.csi_traffic_service_.mode() == TrafficGeneratorMode::EXTERNAL_HOST);
  runtime.shutdown();

  // A persisted detector matching the configured one keeps the configured threshold.
  config.detection_algorithm = DetectionAlgorithm::HIGH_ACCURACY;
  config.threshold = 0.73f;
  EspIdfRuntime same_detector_runtime(config, traffic_generator, traffic_ingress);
  TEST_ASSERT_TRUE(same_detector_runtime.setup());
  TEST_ASSERT_EQUAL_FLOAT(0.73f, same_detector_runtime.effective_config().threshold);
  TEST_ASSERT_EQUAL_FLOAT(0.73f, same_detector_runtime.detector_->get_threshold());
  same_detector_runtime.shutdown();
}

void test_runtime_without_persistence_ignores_and_never_writes_saved_controls(void) {
  TEST_ASSERT_EQUAL(ESP_OK, save_runtime_detection_algorithm(DetectionAlgorithm::HIGH_ACCURACY));
  TEST_ASSERT_EQUAL(ESP_OK, save_runtime_motion_hits(8U, 6U));
  TEST_ASSERT_EQUAL(ESP_OK, save_runtime_traffic_generator_mode(TrafficGeneratorMode::EXTERNAL_HOST));

  RuntimeConfig config;
  config.persist_runtime_overrides = false;
  config.runtime_detector_selection_enabled = true;
  config.detection_algorithm = DetectionAlgorithm::LIGHTWEIGHT;
  config.motion_on_hits = 4U;
  config.motion_off_hits = 3U;
  config.traffic_generator_mode = TrafficGeneratorMode::PING;
  FakeCsiTrafficGenerator traffic_generator;
  FakeCsiTrafficIngress traffic_ingress;
  EspIdfRuntime runtime(config, traffic_generator, traffic_ingress);

  TEST_ASSERT_TRUE(runtime.setup());
  const RuntimeConfig &effective = runtime.effective_config();
  TEST_ASSERT_TRUE(effective.detection_algorithm == DetectionAlgorithm::LIGHTWEIGHT);
  TEST_ASSERT_EQUAL_UINT8(4U, effective.motion_on_hits);
  TEST_ASSERT_EQUAL_UINT8(3U, effective.motion_off_hits);
  TEST_ASSERT_TRUE(effective.traffic_generator_mode == TrafficGeneratorMode::PING);

  // Controls must not touch storage: they succeed even when NVS cannot open.
  nvs_mock_set_open_result(ESP_FAIL);
  TEST_ASSERT_TRUE(runtime.set_motion_hits(9U, 7U));
  TEST_ASSERT_TRUE(runtime.set_traffic_generator_mode(TrafficGeneratorMode::DNS));
  TEST_ASSERT_TRUE(runtime.set_detection_algorithm(DetectionAlgorithm::HIGH_ACCURACY));
  TEST_ASSERT_EQUAL_UINT8(9U, effective.motion_on_hits);
  TEST_ASSERT_TRUE(effective.traffic_generator_mode == TrafficGeneratorMode::DNS);
  TEST_ASSERT_TRUE(effective.detection_algorithm == DetectionAlgorithm::HIGH_ACCURACY);
  runtime.shutdown();

  nvs_mock_set_open_result(ESP_OK);
  uint8_t saved_on = 0U;
  uint8_t saved_off = 0U;
  bool has_saved = false;
  TEST_ASSERT_EQUAL(ESP_OK, load_runtime_motion_hits(&saved_on, &saved_off, &has_saved));
  TEST_ASSERT_EQUAL_UINT8(8U, saved_on);
  TEST_ASSERT_EQUAL_UINT8(6U, saved_off);
}

void test_runtime_diagnostics_cache_current_wifi_association(void) {
  esp_wifi_mock_reset();
  RuntimeConfig config;
  EspIdfRuntime runtime(config);
  runtime.services_armed_ = false;
  esp_netif_ip_info_t ip_info{};
  ip_info.ip.addr = 0x0101A8C0U;

  runtime.on_wifi_connected_(ip_info);

  RuntimeDiagnosticsSnapshot diagnostics = runtime.get_diagnostics();
  TEST_ASSERT_EQUAL_UINT8(6U, diagnostics.link.channel);
  TEST_ASSERT_EQUAL_INT8(-55, diagnostics.link.rssi_dbm);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.get_ap_info_call_count);

  runtime.csi_pipeline_.last_channel_ = 11U;
  runtime.csi_pipeline_.last_rssi_dbm_ = -42;
  runtime.refresh_wifi_association_from_csi_();
  runtime.csi_pipeline_.last_channel_ = 0U;
  runtime.csi_pipeline_.last_rssi_dbm_ = INT8_MIN;

  diagnostics = runtime.get_diagnostics();
  TEST_ASSERT_EQUAL_UINT8(11U, diagnostics.link.channel);
  TEST_ASSERT_EQUAL_INT8(-42, diagnostics.link.rssi_dbm);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.get_ap_info_call_count);

  runtime.on_wifi_disconnected_();
  diagnostics = runtime.get_diagnostics();
  TEST_ASSERT_EQUAL_UINT8(0U, diagnostics.link.channel);
  TEST_ASSERT_EQUAL_INT8(INT8_MIN, diagnostics.link.rssi_dbm);
}

void test_runtime_channel_change_rearms_csi_and_restarts_calibration(void) {
  RuntimeConfig config;
  config.detection_algorithm = DetectionAlgorithm::LIGHTWEIGHT;
  config.traffic_generator_mode = TrafficGeneratorMode::EXTERNAL_HOST;
  FakeCsiTrafficGenerator traffic_generator;
  FakeCsiTrafficIngress traffic_ingress;
  EspIdfRuntime runtime(config, traffic_generator, traffic_ingress);
  DetectorListener listener;
  runtime.set_listener(&listener);
  TEST_ASSERT_TRUE(runtime.configure_detector_());
  runtime.csi_pipeline_.init(runtime.detector_.get());
  runtime.csi_traffic_service_.init(to_csi_traffic_config(config));
  TEST_ASSERT_EQUAL(ESP_OK, runtime.csi_pipeline_.enable());

  runtime.wifi_ready_ = true;
  runtime.wifi_ip_info_.ip.addr = 0x0101A8C0U;
  runtime.wifi_ip_info_.gw.addr = 0x0101A8C0U;
  runtime.on_csi_channel_changed_(8U, 10U);

  TEST_ASSERT_TRUE(runtime.csi_pipeline_.is_enabled());
  TEST_ASSERT_TRUE(runtime.is_calibrating());
  TEST_ASSERT_FALSE(runtime.get_snapshot().ready_to_publish);
  TEST_ASSERT_EQUAL(MotionState::IDLE, runtime.get_snapshot().motion_state);
  TEST_ASSERT_EQUAL(1, listener.calibration_starts);
  runtime.csi_traffic_service_.stop();
}

void test_runtime_services_armed_preserves_wifi_ip_and_restarts_capture(void) {
  RuntimeConfig config;
  FakeCsiTrafficGenerator generator;
  FakeCsiTrafficIngress ingress;
  EspIdfRuntime runtime(config, generator, ingress);
  esp_netif_ip_info_t ip{};
  ip.ip.addr = ip.gw.addr = 0x0101A8C0U;
  for (unsigned cycle = 0; cycle < 2; ++cycle) {
    runtime.set_services_armed(false);
    TEST_ASSERT_TRUE(runtime.setup());
    runtime.on_wifi_connected_(ip);
    TEST_ASSERT_FALSE(g_esp_wifi_mock.csi_enabled);
    TEST_ASSERT_EQUAL(cycle, generator.start_calls);
    runtime.set_services_armed(true);
    TEST_ASSERT_TRUE(g_esp_wifi_mock.csi_enabled);
    TEST_ASSERT_TRUE(runtime.is_calibrating());
    TEST_ASSERT_EQUAL(cycle + 1U, generator.start_calls);
    const char *reason = cycle == 0U ? "boot" : "automatic";
    assert_calibration(runtime.get_snapshot(), cycle + 1U, reason, "running");
    TEST_ASSERT_TRUE(runtime.csi_receive_path_check_pending_);
    TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.scan_start_call_count);
    runtime.set_services_armed(false);
    assert_calibration(runtime.get_snapshot(), cycle + 1U, reason, "cancelled");
    TEST_ASSERT_FALSE(runtime.csi_receive_path_check_pending_);
    TEST_ASSERT_FALSE(g_esp_wifi_mock.csi_enabled);
    TEST_ASSERT_TRUE(runtime.wifi_ready_);
    TEST_ASSERT_EQUAL(ip.ip.addr, runtime.wifi_ip_info_.ip.addr);
    runtime.shutdown();
  }
}

void test_runtime_sensing_reasserts_promiscuous_disabled_before_capture(void) {
  esp_wifi_mock_reset();
  g_esp_wifi_mock.promiscuous = true;

  RuntimeConfig config;
  config.detection_algorithm = DetectionAlgorithm::LIGHTWEIGHT;
  config.traffic_generator_mode = TrafficGeneratorMode::EXTERNAL_HOST;
  FakeCsiTrafficGenerator traffic_generator;
  FakeCsiTrafficIngress traffic_ingress;
  EspIdfRuntime runtime(config, traffic_generator, traffic_ingress);
  TEST_ASSERT_TRUE(runtime.configure_detector_());
  runtime.csi_pipeline_.init(runtime.detector_.get());
  runtime.csi_traffic_service_.init(to_csi_traffic_config(config));

  esp_netif_ip_info_t ip_info{};
  ip_info.ip.addr = 0x0101A8C0U;
  ip_info.gw.addr = 0x0101A8C0U;
  runtime.start_sensing_services_(ip_info);

  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_promiscuous_call_count);
  TEST_ASSERT_FALSE(g_esp_wifi_mock.last_promiscuous);
  TEST_ASSERT_FALSE(g_esp_wifi_mock.promiscuous);
  TEST_ASSERT_TRUE(runtime.csi_pipeline_.is_enabled());
  runtime.csi_traffic_service_.stop();
  TEST_ASSERT_EQUAL(ESP_OK, runtime.csi_pipeline_.disable());
}

void test_runtime_disconnect_or_disarm_cancels_refresh_and_discards_queued_completion(void) {
  for (const bool disconnect : {false, true}) {
    esp_timer_mock::reset(0, 0);
    esp_event_mock_reset();
    esp_wifi_mock_reset();
    RuntimeConfig config;
    FakeCsiTrafficGenerator generator;
    FakeCsiTrafficIngress ingress;
    EspIdfRuntime runtime(config, generator, ingress);
    TEST_ASSERT_TRUE(runtime.setup());
    esp_netif_ip_info_t ip{};
    ip.ip.addr = ip.gw.addr = 0x0101A8C0U;
    runtime.on_wifi_connected_(ip);
    generator.send_successes = 1U;
    runtime.check_csi_receive_path_();
    generator.send_successes++;
    esp_timer_mock::advance(5000000);
    runtime.check_csi_receive_path_();
    TEST_ASSERT_TRUE(runtime.csi_receive_path_refresh_in_progress_);
    TEST_ASSERT_FALSE(runtime.start_raw_collection(&accept_raw_packet, nullptr));
    wifi_event_sta_scan_done_t stale{};
    esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_SCAN_DONE, &stale);
    if (disconnect) runtime.on_wifi_disconnected_();
    else runtime.set_services_armed(false);
    runtime.loop();
    TEST_ASSERT_FALSE(runtime.csi_receive_path_refresh_in_progress_);
    TEST_ASSERT_FALSE(generator.is_running());
    TEST_ASSERT_FALSE(g_esp_wifi_mock.csi_enabled);
    if (disconnect) runtime.on_wifi_connected_(ip);
    else runtime.set_services_armed(true);
    TEST_ASSERT_TRUE(generator.is_running());
    TEST_ASSERT_TRUE(g_esp_wifi_mock.csi_enabled);
    TEST_ASSERT_TRUE(runtime.csi_receive_path_check_pending_);
    TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.scan_start_call_count);
    runtime.shutdown();
  }
}

void test_runtime_raw_collection_restores_armed_and_disarmed_sensing(void) {
  RuntimeConfig config;
  config.detection_algorithm = DetectionAlgorithm::LIGHTWEIGHT;
  config.traffic_generator_mode = TrafficGeneratorMode::EXTERNAL_HOST;
  FakeCsiTrafficGenerator traffic_generator;
  FakeCsiTrafficIngress traffic_ingress;
  EspIdfRuntime runtime(config, traffic_generator, traffic_ingress);
  DetectorListener listener;
  runtime.set_listener(&listener);
  TEST_ASSERT_TRUE(runtime.configure_detector_());
  runtime.csi_pipeline_.init(runtime.detector_.get());
  runtime.csi_traffic_service_.init(to_csi_traffic_config(config));
  runtime.capabilities_.supports_raw_csi = true;
  runtime.setup_complete_ = true;
  runtime.wifi_ready_ = true;
  runtime.wifi_ip_info_.ip.addr = 0x0101A8C0U;
  runtime.wifi_ip_info_.gw.addr = 0x0101A8C0U;
  TEST_ASSERT_EQUAL(ESP_OK, runtime.csi_pipeline_.enable());
  runtime.snapshot_.calibrating = true;
  runtime.snapshot_.ready_to_publish = true;

  TEST_ASSERT_TRUE(runtime.start_raw_collection(&accept_raw_packet, nullptr));
  TEST_ASSERT_EQUAL(RuntimeOperationState::RAW_COLLECTION, runtime.operation_state());
  TEST_ASSERT_EQUAL(TrafficGeneratorMode::EXTERNAL_HOST, runtime.csi_traffic_service_.mode());
  TEST_ASSERT_TRUE(runtime.csi_pipeline_.is_enabled());
  TEST_ASSERT_FALSE(runtime.snapshot_.calibrating);
  TEST_ASSERT_FALSE(runtime.snapshot_.ready_to_publish);
  TEST_ASSERT_FALSE(runtime.set_threshold(0.5f));

  runtime.set_services_armed(false);
  TEST_ASSERT_EQUAL(RuntimeOperationState::RAW_COLLECTION, runtime.operation_state());
  TEST_ASSERT_TRUE(runtime.csi_pipeline_.is_enabled());
  TEST_ASSERT_TRUE(runtime.stop_raw_collection(RawCsiStopReason::REQUESTED));
  TEST_ASSERT_EQUAL(RuntimeOperationState::SENSING, runtime.operation_state());
  TEST_ASSERT_EQUAL(TrafficGeneratorMode::EXTERNAL_HOST, runtime.csi_traffic_service_.mode());
  TEST_ASSERT_FALSE(runtime.csi_pipeline_.is_enabled());
  TEST_ASSERT_FALSE(runtime.snapshot_.ready_to_publish);

  const int calibration_starts = listener.calibration_starts;
  const int calibration_finishes = listener.calibration_finishes;
  TEST_ASSERT_FALSE(runtime.start_raw_collection(&accept_raw_packet, nullptr));
  TEST_ASSERT_EQUAL(RuntimeOperationState::SENSING, runtime.operation_state());
  TEST_ASSERT_FALSE(runtime.csi_pipeline_.is_enabled());
  TEST_ASSERT_FALSE(runtime.csi_pipeline_.raw_capture_active());
  TEST_ASSERT_FALSE(runtime.csi_traffic_service_.is_running());
  TEST_ASSERT_EQUAL(0U, traffic_generator.start_calls);
  TEST_ASSERT_EQUAL(0U, traffic_ingress.start_calls);
  TEST_ASSERT_FALSE(runtime.snapshot_.calibrating);
  TEST_ASSERT_FALSE(runtime.snapshot_.ready_to_publish);
  TEST_ASSERT_EQUAL(calibration_starts, listener.calibration_starts);
  TEST_ASSERT_EQUAL(calibration_finishes, listener.calibration_finishes);

  runtime.set_services_armed(true);
  TEST_ASSERT_TRUE(runtime.start_raw_collection(&accept_raw_packet, nullptr));
  TEST_ASSERT_TRUE(runtime.csi_pipeline_.is_enabled());
  runtime.set_services_armed(false);
  runtime.set_services_armed(true);
  TEST_ASSERT_EQUAL(RuntimeOperationState::RAW_COLLECTION, runtime.operation_state());
  TEST_ASSERT_TRUE(runtime.stop_raw_collection(RawCsiStopReason::REQUESTED));
  TEST_ASSERT_TRUE(runtime.csi_pipeline_.is_enabled());
  TEST_ASSERT_TRUE(runtime.snapshot_.calibrating);
  TEST_ASSERT_TRUE(runtime.snapshot_.ready_to_publish);
  runtime.csi_traffic_service_.stop();
}

void test_raw_restart_waits_for_the_previous_capture_to_finish(void) {
  prepare_deferred_traffic_task();
  RuntimeConfig config;
  TrafficGeneratorService generator;
  FakeCsiTrafficIngress ingress;
  EspIdfRuntime runtime(config, generator, ingress);
  DeferredTrafficTaskScope scope(runtime, generator);
  TEST_ASSERT_TRUE(runtime.setup());
  esp_netif_ip_info_t ip{};
  ip.ip.addr = ip.gw.addr = 0x0101A8C0U;
  runtime.on_wifi_connected_(ip);
  TEST_ASSERT_TRUE(runtime.start_raw_collection(&accept_raw_packet, nullptr));
  TEST_ASSERT_TRUE(runtime.stop_raw_collection(RawCsiStopReason::REQUESTED));
  TEST_ASSERT_FALSE(runtime.start_raw_collection(&accept_raw_packet, nullptr));
  TEST_ASSERT_EQUAL(RuntimeOperationState::SENSING, runtime.operation_state());

  runtime.hold_pending_traffic_restart(true);
  run_pending_traffic_task();
  runtime.loop();
  TEST_ASSERT_FALSE(g_esp_wifi_mock.csi_enabled);
  TEST_ASSERT_FALSE(runtime.start_raw_collection(&accept_raw_packet, nullptr));
  runtime.hold_pending_traffic_restart(false);
  runtime.loop();
  TEST_ASSERT_TRUE(runtime.start_raw_collection(&accept_raw_packet, nullptr));
  runtime.loop();
  TEST_ASSERT_TRUE(runtime.csi_pipeline_.raw_capture_active());
  TEST_ASSERT_TRUE(g_esp_wifi_mock.csi_callback != nullptr);
}

void test_raw_stop_requires_a_clean_disable_before_resuming_sensing(void) {
  for (const bool persistent : {false, true}) {
    RuntimeConfig config;
    config.traffic_generator_mode = TrafficGeneratorMode::EXTERNAL_HOST;
    FakeCsiTrafficGenerator generator;
    FakeCsiTrafficIngress ingress;
    DetectorListener listener;
    FailingCaptureStop wifi;
    EspIdfRuntime runtime(config, generator, ingress);
    runtime.set_listener(&listener);
    TEST_ASSERT_TRUE(runtime.setup());
    runtime.csi_pipeline_.init(runtime.detector_.get(), &wifi);
    esp_netif_ip_info_t ip{};
    ip.ip.addr = ip.gw.addr = 0x0101A8C0U;
    runtime.on_wifi_connected_(ip);
    TEST_ASSERT_TRUE(runtime.start_raw_collection(&accept_raw_packet, nullptr));
    wifi.stop_failures_remaining = persistent ? 2 : 1;
    TEST_ASSERT_TRUE(runtime.stop_raw_collection(RawCsiStopReason::REQUESTED));
    TEST_ASSERT_EQUAL(persistent ? 1 : 0, wifi.stop_failures_remaining);
    TEST_ASSERT_TRUE(g_esp_wifi_mock.csi_callback == nullptr);
    TEST_ASSERT_FALSE(runtime.is_calibrating());
    TEST_ASSERT_FALSE(ingress.is_running());
    TEST_ASSERT_FALSE(runtime.start_raw_collection(&accept_raw_packet, nullptr));

    runtime.loop();
    TEST_ASSERT_EQUAL(0, wifi.stop_failures_remaining);
    if (persistent) {
      TEST_ASSERT_EQUAL(1, listener.faults);
      TEST_ASSERT_FALSE(runtime.is_calibrating());
      TEST_ASSERT_FALSE(ingress.is_running());
      TEST_ASSERT_FALSE(runtime.start_raw_collection(&accept_raw_packet, nullptr));
      runtime.set_services_armed(false);
      runtime.set_services_armed(true);
    }
    TEST_ASSERT_TRUE(ingress.is_running());
    TEST_ASSERT_TRUE(runtime.is_calibrating());
    TEST_ASSERT_TRUE(g_esp_wifi_mock.csi_callback != nullptr);
    TEST_ASSERT_TRUE(runtime.csi_receive_path_check_pending_);
    runtime.shutdown();
  }
}

void test_runtime_disables_capture_only_after_the_traffic_task_exits(void) {
  prepare_deferred_traffic_task();
  RuntimeConfig config;
  TrafficGeneratorService generator;
  FakeCsiTrafficIngress ingress;
  EspIdfRuntime runtime(config, generator, ingress);
  DeferredTrafficTaskScope scope(runtime, generator);
  TEST_ASSERT_TRUE(runtime.setup());
  esp_netif_ip_info_t ip{};
  ip.ip.addr = ip.gw.addr = 0x0101A8C0U;
  runtime.on_wifi_connected_(ip);
  TEST_ASSERT_TRUE(g_esp_wifi_mock.csi_enabled);
  TEST_ASSERT_TRUE(generator.has_live_worker());

  // Raw collection keeps traffic running through a disarm. Running traffic
  // must not park station radio work, or a reconfigure would never start.
  runtime.capabilities_.supports_raw_csi = true;
  TEST_ASSERT_TRUE(runtime.start_raw_collection(&accept_raw_packet, nullptr));
  runtime.set_services_armed(false);
  TEST_ASSERT_TRUE(generator.has_live_worker());
  TEST_ASSERT_TRUE(runtime.traffic_allows_radio_work());

  TEST_ASSERT_TRUE(runtime.stop_raw_collection(RawCsiStopReason::REQUESTED));
  TEST_ASSERT_FALSE(generator.has_live_worker());
  TEST_ASSERT_TRUE(g_esp_wifi_mock.csi_enabled);
  TEST_ASSERT_FALSE(runtime.traffic_allows_radio_work());
  runtime.hold_pending_traffic_restart(true);
  runtime.loop();
  TEST_ASSERT_TRUE(g_esp_wifi_mock.csi_enabled);
  TEST_ASSERT_FALSE(runtime.traffic_allows_radio_work());

  // A held restart does not hold the disable that the radio work waits for.
  run_pending_traffic_task();
  runtime.loop();
  TEST_ASSERT_FALSE(g_esp_wifi_mock.csi_enabled);
  TEST_ASSERT_TRUE(runtime.traffic_allows_radio_work());
  runtime.hold_pending_traffic_restart(false);
  runtime.loop();
  TEST_ASSERT_FALSE(g_esp_wifi_mock.csi_enabled);
  TEST_ASSERT_EQUAL(1U, g_freertos_task_mock.create_calls);
}

void test_runtime_channel_change_rearms_after_the_traffic_task_and_held_radio_work(void) {
  prepare_deferred_traffic_task();
  RuntimeConfig config;
  TrafficGeneratorService generator;
  FakeCsiTrafficIngress ingress;
  EspIdfRuntime runtime(config, generator, ingress);
  DeferredTrafficTaskScope scope(runtime, generator);
  TEST_ASSERT_TRUE(runtime.setup());
  esp_netif_ip_info_t ip{};
  ip.ip.addr = ip.gw.addr = 0x0101A8C0U;
  runtime.on_wifi_connected_(ip);
  TEST_ASSERT_TRUE(generator.has_live_worker());

  runtime.on_csi_channel_changed_(6U, 11U);
  TEST_ASSERT_TRUE(g_esp_wifi_mock.csi_enabled);
  TEST_ASSERT_FALSE(runtime.traffic_allows_radio_work());

  runtime.hold_pending_traffic_restart(true);
  run_pending_traffic_task();
  runtime.loop();
  TEST_ASSERT_FALSE(g_esp_wifi_mock.csi_enabled);
  TEST_ASSERT_TRUE(runtime.traffic_allows_radio_work());
  runtime.loop();
  TEST_ASSERT_FALSE(g_esp_wifi_mock.csi_enabled);
  TEST_ASSERT_EQUAL(1U, g_freertos_task_mock.create_calls);

  runtime.hold_pending_traffic_restart(false);
  runtime.loop();
  TEST_ASSERT_TRUE(g_esp_wifi_mock.csi_enabled);
  TEST_ASSERT_EQUAL(2U, g_freertos_task_mock.create_calls);
  TEST_ASSERT_TRUE(generator.has_live_worker());
  TEST_ASSERT_TRUE(runtime.is_calibrating());
}

void test_runtime_reconnect_while_traffic_stops_rearms_capture_after_its_disable(void) {
  prepare_deferred_traffic_task();
  RuntimeConfig config;
  TrafficGeneratorService generator;
  FakeCsiTrafficIngress ingress;
  EspIdfRuntime runtime(config, generator, ingress);
  DeferredTrafficTaskScope scope(runtime, generator);
  TEST_ASSERT_TRUE(runtime.setup());
  esp_netif_ip_info_t ip{};
  ip.ip.addr = ip.gw.addr = 0x0101A8C0U;
  runtime.on_wifi_connected_(ip);
  const int csi_calls = g_esp_wifi_mock.set_csi_call_count;

  // The reconnect arrives before the old sender exits. Capture must not stay
  // armed across the disconnect; it waits for its disable instead.
  runtime.on_wifi_disconnected_();
  runtime.on_wifi_connected_(ip);
  runtime.loop();
  TEST_ASSERT_EQUAL(csi_calls, g_esp_wifi_mock.set_csi_call_count);
  TEST_ASSERT_EQUAL(1U, g_freertos_task_mock.create_calls);
  TEST_ASSERT_FALSE(runtime.snapshot_.ready_to_publish);

  run_pending_traffic_task();
  runtime.loop();
  TEST_ASSERT_TRUE(g_esp_wifi_mock.set_csi_call_count >= csi_calls + 2);
  TEST_ASSERT_TRUE(g_esp_wifi_mock.csi_enabled);
  TEST_ASSERT_EQUAL(2U, g_freertos_task_mock.create_calls);
  TEST_ASSERT_TRUE(generator.has_live_worker());
  TEST_ASSERT_TRUE(runtime.is_calibrating());
  TEST_ASSERT_TRUE(runtime.snapshot_.ready_to_publish);
}

void test_runtime_reports_a_traffic_task_that_does_not_stop_and_keeps_waiting(void) {
  prepare_deferred_traffic_task();
  RuntimeConfig config;
  DetectorListener listener;
  TrafficGeneratorService generator;
  FakeCsiTrafficIngress ingress;
  EspIdfRuntime runtime(config, generator, ingress);
  DeferredTrafficTaskScope scope(runtime, generator);
  runtime.set_listener(&listener);
  TEST_ASSERT_TRUE(runtime.setup());
  esp_netif_ip_info_t ip{};
  ip.ip.addr = ip.gw.addr = 0x0101A8C0U;
  runtime.on_wifi_connected_(ip);

  runtime.on_wifi_disconnected_();
  const int faults = listener.faults;
  // A sender held for seconds by a Wi-Fi TX stall is not a fault.
  esp_timer_mock::advance(2000000);
  runtime.loop();
  TEST_ASSERT_EQUAL(faults, listener.faults);
  esp_timer_mock::advance(28000000);
  runtime.loop();
  TEST_ASSERT_EQUAL(faults + 1, listener.faults);
  runtime.loop();
  TEST_ASSERT_EQUAL(faults + 1, listener.faults);
  TEST_ASSERT_TRUE(g_esp_wifi_mock.csi_enabled);
  TEST_ASSERT_FALSE(runtime.traffic_allows_radio_work());
  TEST_ASSERT_EQUAL(0U, g_freertos_task_mock.delete_calls);

  run_pending_traffic_task();
  runtime.loop();
  TEST_ASSERT_FALSE(g_esp_wifi_mock.csi_enabled);
  TEST_ASSERT_TRUE(runtime.traffic_allows_radio_work());
  TEST_ASSERT_EQUAL(1U, g_freertos_task_mock.delete_calls);
}

void test_controller_setup_after_shutdown_waits_for_the_previous_traffic_task(void) {
  prepare_deferred_traffic_task();
  g_esp_netif_mock.ip_addr = 0x3701A8C0U;
  g_esp_netif_mock.gw_addr = 0x0101A8C0U;
  use_sensing_protocols();
  DetectorListener listener;
  RuntimeFrontendController controller;
  ControllerTrafficTaskScope scope(controller);
  TEST_ASSERT_TRUE(controller.traffic_allows_radio_work());
  TEST_ASSERT_TRUE(controller.setup(&listener));
  controller.loop();
  assert_calibration(controller.snapshot(), 1U, "boot", "running");
  TEST_ASSERT_EQUAL(1, listener.calibration_starts);
  TEST_ASSERT_EQUAL(1U, g_freertos_task_mock.create_calls);
  const int first_sock = last_traffic_socket;
  TEST_ASSERT_TRUE(socket_is_open(first_sock));

  // Shutting down from the loop must not wait for a sender held in a socket
  // call. The backend goes away; the sender keeps its owner and its socket.
  g_freertos_delay_hook = count_traffic_delay;
  controller.shutdown();
  assert_calibration(controller.snapshot(), 1U, "boot", "cancelled");
  TEST_ASSERT_EQUAL(1, listener.calibration_finishes);
  assert_calibration(listener.last_finish, 1U, "boot", "cancelled");
  TEST_ASSERT_EQUAL(0U, traffic_delay_calls);
  g_freertos_delay_hook = nullptr;
  TEST_ASSERT_TRUE(socket_is_open(first_sock));
  // The backend is gone, but the sender is still inside its socket call.
  TEST_ASSERT_FALSE(controller.traffic_allows_radio_work());

  // A new backend waits for that sender: no second task and no second socket.
  TEST_ASSERT_TRUE(controller.setup(&listener));
  controller.loop();
  controller.loop();
  assert_calibration(controller.snapshot(), 1U, "boot", "cancelled");
  TEST_ASSERT_EQUAL(1, listener.calibration_finishes);
  TEST_ASSERT_EQUAL(1U, g_freertos_task_mock.create_calls);
  TEST_ASSERT_EQUAL(1U, traffic_sockets_opened);
  TEST_ASSERT_FALSE(controller.traffic_allows_radio_work());

  run_pending_traffic_task();
  TEST_ASSERT_FALSE(socket_is_open(first_sock));
  controller.loop();
  assert_calibration(controller.snapshot(), 2U, "automatic", "running");
  TEST_ASSERT_EQUAL(2, listener.calibration_starts);
  TEST_ASSERT_EQUAL(1U, g_freertos_task_mock.delete_calls);
  TEST_ASSERT_EQUAL(2U, g_freertos_task_mock.create_calls);
  TEST_ASSERT_EQUAL(2U, traffic_sockets_opened);
  TEST_ASSERT_TRUE(socket_is_open(last_traffic_socket));

  // Without a backend, the controller loop still reaps the last sender.
  controller.set_services_armed(false);
  TEST_ASSERT_EQUAL(2, listener.calibration_finishes);
  assert_calibration(listener.last_finish, 2U, "automatic", "cancelled");
  controller.shutdown();
  TEST_ASSERT_EQUAL(2, listener.calibration_finishes);
  TEST_ASSERT_FALSE(controller.traffic_allows_radio_work());
  run_pending_traffic_task();
  // The worker has left its send. The radio may move before loop() deletes it.
  TEST_ASSERT_TRUE(controller.traffic_allows_radio_work());
  controller.loop();
  TEST_ASSERT_EQUAL(2U, g_freertos_task_mock.delete_calls);
  TEST_ASSERT_TRUE(controller.traffic_allows_radio_work());
}

void test_recovered_traffic_stop_does_not_fault_the_next_runtime(void) {
  prepare_deferred_traffic_task();
  g_esp_netif_mock.ip_addr = 0x3701A8C0U;
  g_esp_netif_mock.gw_addr = 0x0101A8C0U;
  use_sensing_protocols();
  RuntimeFrontendController controller;
  ControllerTrafficTaskScope scope(controller);
  DetectorListener listener;
  TEST_ASSERT_TRUE(controller.setup(&listener));
  controller.loop();
  TEST_ASSERT_EQUAL(1U, g_freertos_task_mock.create_calls);

  // The stop times out with no backend to read it, then the worker exits.
  controller.shutdown();
  esp_timer_mock::advance(30000000);
  controller.loop();
  run_pending_traffic_task();
  controller.loop();

  TEST_ASSERT_TRUE(controller.setup(&listener));
  controller.loop();
  controller.loop();
  TEST_ASSERT_EQUAL(0, listener.faults);
}

void test_runtime_raw_collection_terminates_on_wifi_loss_and_channel_change(void) {
  RuntimeConfig config;
  config.traffic_generator_mode = TrafficGeneratorMode::EXTERNAL_HOST;
  FakeCsiTrafficGenerator traffic_generator;
  FakeCsiTrafficIngress traffic_ingress;
  EspIdfRuntime runtime(config, traffic_generator, traffic_ingress);
  TEST_ASSERT_TRUE(runtime.configure_detector_());
  runtime.csi_pipeline_.init(runtime.detector_.get());
  runtime.csi_traffic_service_.init(to_csi_traffic_config(config));
  runtime.capabilities_.supports_raw_csi = true;
  runtime.setup_complete_ = true;
  runtime.wifi_ready_ = true;
  runtime.wifi_ip_info_.ip.addr = 0x0101A8C0U;
  runtime.wifi_ip_info_.gw.addr = 0x0101A8C0U;

  TEST_ASSERT_TRUE(runtime.start_raw_collection(&accept_raw_packet, nullptr));
  runtime.on_csi_channel_changed_(6U, 11U);
  TEST_ASSERT_EQUAL(RuntimeOperationState::SENSING, runtime.operation_state());
  TEST_ASSERT_TRUE(runtime.csi_pipeline_.is_enabled());

  TEST_ASSERT_TRUE(runtime.start_raw_collection(&accept_raw_packet, nullptr));
  runtime.on_wifi_disconnected_();
  TEST_ASSERT_EQUAL(RuntimeOperationState::SENSING, runtime.operation_state());
  TEST_ASSERT_FALSE(runtime.wifi_ready_);
  TEST_ASSERT_FALSE(runtime.csi_pipeline_.is_enabled());
  runtime.csi_traffic_service_.stop();
}

void test_runtime_channel_change_cold_resets_ml_without_calibration(void) {
  RuntimeConfig config;
  config.detection_algorithm = DetectionAlgorithm::HIGH_ACCURACY;
  config.traffic_generator_mode = TrafficGeneratorMode::EXTERNAL_HOST;
  FakeCsiTrafficGenerator traffic_generator;
  FakeCsiTrafficIngress traffic_ingress;
  EspIdfRuntime runtime(config, traffic_generator, traffic_ingress);
  TEST_ASSERT_TRUE(runtime.configure_detector_());
  runtime.csi_pipeline_.init(runtime.detector_.get());
  runtime.csi_traffic_service_.init(to_csi_traffic_config(config));
  TEST_ASSERT_EQUAL(ESP_OK, runtime.csi_pipeline_.enable());

  int8_t csi_data[HT20_CSI_LEN] = {};
  runtime.detector_->process_packet(csi_data, sizeof(csi_data), DEFAULT_SUBCARRIERS,
                                    HT20_SELECTED_BAND_SIZE, -50);
  TEST_ASSERT_TRUE(runtime.detector_->get_buffer_count() > 0U);

  runtime.wifi_ready_ = true;
  runtime.wifi_ip_info_.ip.addr = 0x0101A8C0U;
  runtime.wifi_ip_info_.gw.addr = 0x0101A8C0U;
  runtime.on_csi_channel_changed_(8U, 10U);

  TEST_ASSERT_TRUE(runtime.csi_pipeline_.is_enabled());
  TEST_ASSERT_FALSE(runtime.is_calibrating());
  TEST_ASSERT_FALSE(runtime.get_snapshot().ready_to_publish);
  TEST_ASSERT_EQUAL(0U, runtime.detector_->get_buffer_count());
  runtime.csi_traffic_service_.stop();
}

namespace {
ip_event_got_ip_t emit_station_ip() {
  ip_event_got_ip_t ip{};
  ip.ip_info.ip.addr = g_esp_netif_mock.ip_addr = 0x3701A8C0U;
  ip.ip_info.gw.addr = g_esp_netif_mock.gw_addr = 0x0101A8C0U;
  ip.ip_info.netmask.addr = g_esp_netif_mock.netmask_addr;
  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &ip);
  return ip;
}

void emit_station_disconnect() { esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, nullptr); }

// Leave the station event queued for two worker iterations. Even a worker
// that missed the event must exit so the synchronous task mock cannot hang.
void run_raw_worker_until_wifi_loop(DeferredTrafficTaskScope &scope) {
  static DeferredTrafficTaskScope *owner;
  static unsigned waits;
  owner = &scope;
  waits = 0U;
  g_freertos_notify_hook = [] {
    if (++waits == 2U) owner->runtime.loop();
    if (waits > 2U) owner->generator.stop();
  };
  run_pending_traffic_task();
  g_freertos_notify_hook = nullptr;
  owner = nullptr;
  TEST_ASSERT_TRUE_MESSAGE(waits <= 2U, "The test had to stop the worker after the owner loop");
}

enum class RawInterruption { BeforeWorker, BeforeDriver, DuringSend, QueueOverflow, LateOverflowCount };

void check_raw_station_transition(wifi_event_t event, RawInterruption when = RawInterruption::BeforeWorker) {
  prepare_deferred_traffic_task();
  esp_timer_mock::reset(0, 0);
  RuntimeConfig config;
  config.traffic_generator_mode = TrafficGeneratorMode::WIFI_RAW;
  config.traffic_generator_target_mac = "10:b4:1d:e8:ec:00";
  TrafficGeneratorService generator;
  FakeCsiTrafficIngress ingress;
  EspIdfRuntime runtime(config, generator, ingress);
  DeferredTrafficTaskScope scope(runtime, generator);
  TEST_ASSERT_TRUE(runtime.setup());
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);
  auto ip = emit_station_ip();
  runtime.loop();
  TEST_ASSERT_TRUE(generator.has_live_worker());

  const bool during_send = when == RawInterruption::DuringSend;
  const bool overflow = when == RawInterruption::QueueOverflow || when == RawInterruption::LateOverflowCount;
  if (during_send) {
    // The driver already owns this call. Its failure must still be counted.
    g_esp_wifi_mock.raw_tx_result = ESP_FAIL;
    g_esp_wifi_mock.raw_tx_hook = emit_station_disconnect;
  } else if (when == RawInterruption::BeforeDriver) {
    // Interrupt the worker as it timestamps the send path. It must still
    // check the link before handing the frame to the driver.
    esp_timer_mock::clock_us = []() -> int64_t {
      esp_timer_mock::clock_us = nullptr;
      emit_station_disconnect();
      return esp_timer_mock::time_us;
    };
  } else {
    esp_event_mock_emit(WIFI_EVENT, event, nullptr);
    if (overflow) {
      const int count = when == RawInterruption::LateOverflowCount ? 8 : 10;
      for (int i = 0; i < count; ++i) esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &ip);
      // Another core can drain the queue before the producer publishes its
      // diagnostic counter. The IP event itself must carry the transition.
      if (when == RawInterruption::LateOverflowCount) {
        TEST_ASSERT_EQUAL(1U, runtime.wifi_lifecycle_.dropped_events_.exchange(0U));
      }
    }
  }
  run_raw_worker_until_wifi_loop(scope);
  if (when == RawInterruption::LateOverflowCount) runtime.wifi_lifecycle_.dropped_events_.fetch_add(1U);
  TEST_ASSERT_EQUAL(during_send ? 1 : 0, g_esp_wifi_mock.raw_tx_call_count);
  TEST_ASSERT_EQUAL(during_send ? 1U : 0U, generator.send_error_count());
  TEST_ASSERT_EQUAL(0U, generator.send_success_count());

  // Reassociation can retain the same IP without another GOT_IP.
  if (event != WIFI_EVENT_STA_CONNECTED && !overflow) {
    esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_CONNECTED, nullptr);
    esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &ip);
  }
  runtime.loop();
  TEST_ASSERT_EQUAL(1U, g_freertos_task_mock.delete_calls);
  TEST_ASSERT_EQUAL(2U, g_freertos_task_mock.create_calls);
  g_esp_wifi_mock.raw_tx_result = ESP_OK;
  g_esp_wifi_mock.raw_tx_hook = emit_station_disconnect;
  run_raw_worker_until_wifi_loop(scope);
  TEST_ASSERT_EQUAL(1U, generator.send_success_count());
  TEST_ASSERT_EQUAL(0U, generator.send_error_count());
  runtime.loop();
  TEST_ASSERT_TRUE(generator.is_quiescent());
  TEST_ASSERT_EQUAL(2U, g_freertos_task_mock.delete_calls);
}

void check_raw_disconnect_during_csi_settle(esp_err_t ap_result) {
  prepare_deferred_traffic_task();
  esp_timer_mock::reset(0, 0);
  RuntimeConfig config;
  config.traffic_generator_mode = TrafficGeneratorMode::WIFI_RAW;
  config.traffic_generator_target_mac = "10:b4:1d:e8:ec:00";
  TrafficGeneratorService generator;
  FakeCsiTrafficIngress ingress;
  DetectorListener listener;
  EspIdfRuntime runtime(config, generator, ingress);
  DeferredTrafficTaskScope scope(runtime, generator);
  runtime.set_listener(&listener);
  TEST_ASSERT_TRUE(runtime.setup());
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);
  emit_station_ip();
  // The driver can still return the old AP while the station is going down.
  static esp_err_t after_disconnect;
  after_disconnect = ap_result;
  g_freertos_delay_hook = [] {
    if (!g_esp_wifi_mock.csi_enabled) return;
    g_freertos_delay_hook = nullptr;
    g_esp_wifi_mock.get_ap_info_result = after_disconnect;
    emit_station_disconnect();
  };
  runtime.loop();
  const bool interrupted = g_freertos_delay_hook == nullptr;
  g_freertos_delay_hook = nullptr;
  TEST_ASSERT_TRUE(interrupted);
  TEST_ASSERT_EQUAL(0U, g_freertos_task_mock.create_calls);
  TEST_ASSERT_EQUAL(0, listener.faults);
  TEST_ASSERT_FALSE(g_esp_wifi_mock.csi_enabled);

  g_esp_wifi_mock.get_ap_info_result = ESP_OK;
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_CONNECTED, nullptr);
  emit_station_ip();
  runtime.loop();
  TEST_ASSERT_EQUAL(1U, g_freertos_task_mock.create_calls);
  g_esp_wifi_mock.raw_tx_hook = emit_station_disconnect;
  run_raw_worker_until_wifi_loop(scope);
  TEST_ASSERT_EQUAL(1U, generator.send_success_count());
  TEST_ASSERT_EQUAL(0, listener.faults);
}
}  // namespace

void test_duplicate_ip_overflow_preserves_external_raw_collection(void) {
  RuntimeConfig config;
  config.traffic_generator_mode = TrafficGeneratorMode::EXTERNAL_HOST;
  FakeCsiTrafficGenerator generator;
  FakeCsiTrafficIngress ingress;
  EspIdfRuntime runtime(config, generator, ingress);
  TEST_ASSERT_TRUE(runtime.setup());
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);
  auto ip = emit_station_ip();
  runtime.loop();
  runtime.capabilities_.supports_raw_csi = true;
  TEST_ASSERT_TRUE(runtime.start_raw_collection(&accept_raw_packet, nullptr));
  const auto stops = ingress.stop_calls;
  for (int i = 0; i < 9; ++i) esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &ip);
  runtime.loop();
  TEST_ASSERT_EQUAL(RuntimeOperationState::RAW_COLLECTION, runtime.operation_state());
  TEST_ASSERT_TRUE(runtime.csi_pipeline_.raw_capture_active());
  TEST_ASSERT_EQUAL(stops, ingress.stop_calls);
  runtime.shutdown();
}

void test_raw_disconnect_during_csi_settle_with_cached_ap_cancels_launch(void) {
  check_raw_disconnect_during_csi_settle(ESP_OK);
}

void test_raw_disconnect_during_csi_settle_with_unavailable_ap_avoids_fault(void) {
  check_raw_disconnect_during_csi_settle(ESP_ERR_WIFI_NOT_CONNECT);
}

void test_raw_disconnect_prevents_sends_before_the_runtime_loop(void) {
  check_raw_station_transition(WIFI_EVENT_STA_DISCONNECTED);
}

void test_raw_disconnect_before_driver_entry_cancels_send_without_error(void) {
  check_raw_station_transition(WIFI_EVENT_STA_DISCONNECTED, RawInterruption::BeforeDriver);
}

void test_raw_station_stop_without_disconnect_prevents_sends_and_allows_restart(void) {
  check_raw_station_transition(WIFI_EVENT_STA_STOP);
}

void test_raw_sender_recovers_when_duplicate_ip_events_overwrite_disconnect(void) {
  check_raw_station_transition(WIFI_EVENT_STA_DISCONNECTED, RawInterruption::QueueOverflow);
}

void test_raw_sender_recovers_before_overflow_counter_is_published(void) {
  check_raw_station_transition(WIFI_EVENT_STA_DISCONNECTED, RawInterruption::LateOverflowCount);
}

void test_raw_disconnect_preserves_an_in_flight_error_and_blocks_retries(void) {
  check_raw_station_transition(WIFI_EVENT_STA_DISCONNECTED, RawInterruption::DuringSend);
}

void test_raw_reassociation_without_disconnect_blocks_the_old_worker(void) {
  check_raw_station_transition(WIFI_EVENT_STA_CONNECTED);
}

void test_runtime_stop_retires_diagnostics_before_notifying(void) {
  enum class Stop { DISARM, DISCONNECT, RAW };
  for (const Stop stop : {Stop::DISARM, Stop::DISCONNECT, Stop::RAW}) {
    const bool disconnect = stop == Stop::DISCONNECT;
    esp_timer_mock::reset(10000000, 0);
    esp_event_mock_reset();
    esp_netif_mock_reset();
    esp_wifi_mock_reset();
    RuntimeConfig config;
    config.detection_algorithm = DetectionAlgorithm::HIGH_ACCURACY;
    config.traffic_generator_mode = kSupportsWifiRaw ? TrafficGeneratorMode::WIFI_RAW : TrafficGeneratorMode::DNS;
    DeferredTrafficGenerator generator;
    FakeCsiTrafficIngress ingress;
    EspIdfRuntime runtime(config, generator, ingress);
    struct StopListener : DetectorListener {
      explicit StopListener(EspIdfRuntime &owner) : runtime(owner) {}
      void on_motion_state_changed(const RuntimeSnapshot &snapshot) override {
        if (snapshot.ready_to_publish) {
          return;
        }
        notified = true;
        sample = *runtime.get_diagnostics_sample();
        occupied = runtime.get_diagnostics().csi.occupancy_slots;
      }
      EspIdfRuntime &runtime;
      RuntimeDiagnosticsSample sample{};
      uint32_t occupied{0U};
      bool notified{false};
    } listener(runtime);
    runtime.set_listener(&listener);
    TEST_ASSERT_TRUE(runtime.setup());
    esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);
    emit_station_ip();
    runtime.loop();

    // Supply a full detector window and a heartbeat without synthesizing network headers.
    runtime.csi_pipeline_.traffic_filter_configured_ = false;
    int8_t payload[HT20_CSI_LEN];
    std::fill_n(payload, sizeof(payload), int8_t{20});
    for (uint8_t bin : HT20_CENTERED_ONLY_NULL_BINS) {
      payload[bin * 2] = payload[bin * 2 + 1] = 0;
    }
    wifi_csi_info_t info{};
    info.buf = payload;
    info.len = sizeof(payload);
    if (!kSupportsWifiRaw) {
      set_ht20_metadata(info);
    }
#if CONFIG_SOC_WIFI_HE_SUPPORT
    info.rx_ctrl.rx_channel_estimate_info_vld = 1;
#endif
    info.rx_ctrl.channel = 1;
    info.rx_ctrl.rssi = -40;
    for (unsigned i = 0; i < 125U; ++i) {
      esp_timer_mock::advance(10000);
      ++generator.send_successes;
      info.rx_ctrl.timestamp = static_cast<uint32_t>(esp_timer_mock::time_us);
      g_esp_wifi_mock.csi_callback(g_esp_wifi_mock.csi_callback_context, &info);
      runtime.loop();
    }
    TEST_ASSERT_TRUE(runtime.get_snapshot().ready_to_publish);
    const auto accepted = runtime.get_diagnostics().csi.accepted_total;
    const auto *sample = runtime.get_diagnostics_sample();
    TEST_ASSERT_TRUE(sample->csi_occupancy_ratio > 0.9f);
    TEST_ASSERT_TRUE(sample->csi_admitted_pps > 90.0f);
    TEST_ASSERT_TRUE(sample->generator_pps > 90.0f);
    TEST_ASSERT_EQUAL_INT8(-40, sample->wifi_rssi_dbm);
    TEST_ASSERT_EQUAL_UINT8(1U, sample->wifi_channel);

    if (stop == Stop::RAW) {
      TEST_ASSERT_TRUE(runtime.start_raw_collection(accept_raw_packet, nullptr));
      const auto at_start = *runtime.get_diagnostics_sample();
      esp_timer_mock::advance(5000000);
      runtime.loop();
      TEST_ASSERT_EQUAL(RuntimeOperationState::RAW_COLLECTION, runtime.operation_state());
      TEST_ASSERT_EQUAL(0U, runtime.get_diagnostics().csi.occupancy_slots);
      for (const auto &raw : {at_start, *runtime.get_diagnostics_sample()}) {
        TEST_ASSERT_EQUAL_FLOAT(0.0f, raw.generator_pps);
        TEST_ASSERT_EQUAL_FLOAT(0.0f, raw.csi_accepted_pps);
        TEST_ASSERT_EQUAL_FLOAT(0.0f, raw.csi_admitted_pps);
        TEST_ASSERT_EQUAL_FLOAT(0.0f, raw.csi_occupancy_ratio);
        TEST_ASSERT_EQUAL_INT8(-40, raw.wifi_rssi_dbm);
        TEST_ASSERT_EQUAL_UINT8(1U, raw.wifi_channel);
      }
      runtime.shutdown();
      continue;
    }

    // On disconnect, the sender can keep physical capture alive past the stop notification.
    generator.stopping = disconnect;
    if (disconnect) {
      emit_station_disconnect();
    } else {
      runtime.set_services_armed(false);
    }
    runtime.loop();
    TEST_ASSERT_EQUAL(!disconnect, generator.is_quiescent());
    TEST_ASSERT_TRUE(listener.notified);
    TEST_ASSERT_EQUAL(0U, listener.occupied);
    TEST_ASSERT_FALSE(runtime.get_snapshot().ready_to_publish);
    generator.stopping = false;
    esp_timer_mock::advance(5000000);
    runtime.loop();
    for (const auto &stopped : {listener.sample, *runtime.get_diagnostics_sample()}) {
      TEST_ASSERT_EQUAL_FLOAT(0.0f, stopped.generator_pps);
      TEST_ASSERT_EQUAL_FLOAT(0.0f, stopped.csi_accepted_pps);
      TEST_ASSERT_EQUAL_FLOAT(0.0f, stopped.csi_admitted_pps);
      TEST_ASSERT_EQUAL_FLOAT(0.0f, stopped.csi_occupancy_ratio);
      TEST_ASSERT_EQUAL_INT8(disconnect ? INT8_MIN : -40, stopped.wifi_rssi_dbm);
      TEST_ASSERT_EQUAL_UINT8(disconnect ? 0U : 1U, stopped.wifi_channel);
    }
    TEST_ASSERT_EQUAL(accepted, runtime.get_diagnostics().csi.accepted_total);
    if (disconnect) {
      runtime.set_services_armed(false);
      emit_station_ip();
      runtime.loop();
      TEST_ASSERT_EQUAL_INT8(g_esp_wifi_mock.current_ap_info.rssi, sample->wifi_rssi_dbm);
      TEST_ASSERT_EQUAL_UINT8(g_esp_wifi_mock.current_ap_info.primary, sample->wifi_channel);
    }
    runtime.set_services_armed(true);
    runtime.loop();
    TEST_ASSERT_EQUAL_FLOAT(0.0f, runtime.get_diagnostics_sample()->csi_admitted_pps);
    TEST_ASSERT_TRUE(generator.is_running());
    runtime.shutdown();
  }
}

void test_runtime_reassociation_restarts_traffic_without_ip_or_channel_change(void) {
  for (const bool reports_disconnect : {false, true}) {
    esp_event_mock_reset();
    esp_netif_mock_reset();
    esp_wifi_mock_reset();
    g_esp_netif_mock.ip_addr = 0U;
    RuntimeConfig config;
    config.detection_algorithm = DetectionAlgorithm::HIGH_ACCURACY;
    config.threshold = 0.73f;
    config.traffic_generator_mode = kSupportsWifiRaw ? TrafficGeneratorMode::WIFI_RAW : TrafficGeneratorMode::PING;
    FakeCsiTrafficGenerator traffic_generator;
    FakeCsiTrafficIngress traffic_ingress;
    EspIdfRuntime runtime(config, traffic_generator, traffic_ingress);
    TEST_ASSERT_TRUE(runtime.setup());
    esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);
    ip_event_got_ip_t ip{};
    ip.ip_info.ip.addr = 0x3701A8C0U;
    ip.ip_info.gw.addr = 0x0101A8C0U;
    ip.ip_info.netmask.addr = g_esp_netif_mock.netmask_addr;
    g_esp_netif_mock.ip_addr = ip.ip_info.ip.addr;
    g_esp_netif_mock.gw_addr = ip.ip_info.gw.addr;
    esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &ip);
    TEST_ASSERT_EQUAL(ESP_OK, runtime.wifi_lifecycle_.process_pending_events());
    TEST_ASSERT_TRUE(traffic_generator.is_running());
    const uint32_t starts = traffic_generator.start_calls;
    const uint32_t stops = traffic_generator.stop_calls;
    if (reports_disconnect) {
      wifi_event_sta_disconnected_t disconnect{};
      disconnect.reason = WIFI_REASON_ROAMING;
      esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, &disconnect);
    }
    ++g_esp_wifi_mock.current_ap_info.bssid[5];
    esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_CONNECTED, nullptr);
    TEST_ASSERT_EQUAL(ESP_OK, runtime.wifi_lifecycle_.process_pending_events());
    TEST_ASSERT_TRUE(traffic_generator.is_running());
    TEST_ASSERT_TRUE(traffic_generator.stop_calls > stops);
    TEST_ASSERT_TRUE(runtime.csi_receive_path_check_pending_);
    TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.scan_start_call_count);
    TEST_ASSERT_EQUAL(starts + 1U, traffic_generator.start_calls);
    TEST_ASSERT_EQUAL(config.traffic_generator_mode, traffic_generator.mode);
    TEST_ASSERT_EQUAL(ip.ip_info.gw.addr, traffic_generator.gateway_addr);
    TEST_ASSERT_EQUAL_FLOAT(0.73f, runtime.get_snapshot().threshold);
    TEST_ASSERT_FALSE(runtime.is_calibrating());
    esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &ip);
    TEST_ASSERT_EQUAL(ESP_OK, runtime.wifi_lifecycle_.process_pending_events());
    TEST_ASSERT_EQUAL(starts + 1U, traffic_generator.start_calls);
    runtime.shutdown();
  }
}

void test_wifi_raw_switch_preserves_ml_threshold_and_recalibrates_lightweight_only(void) {
  for (const auto algorithm : {DetectionAlgorithm::HIGH_ACCURACY, DetectionAlgorithm::LIGHTWEIGHT}) {
    nvs_mock_reset();
    RuntimeConfig config;
    config.persist_runtime_overrides = true;
    config.detection_algorithm = algorithm;
    config.threshold = 0.73f;
    FakeCsiTrafficGenerator generator;
    FakeCsiTrafficIngress ingress;
    EspIdfRuntime runtime(config, generator, ingress);
    DetectorListener listener;
    runtime.set_listener(&listener);
    TEST_ASSERT_TRUE(runtime.setup());
    esp_netif_ip_info_t ip_info{};
    ip_info.ip.addr = 0x1101A8C0U;
    ip_info.gw.addr = 0x0101A8C0U;
    runtime.on_wifi_connected_(ip_info);
    runtime.cancel_calibration_(false);
    const int calibration_starts = listener.calibration_starts;
    const int calibration_finishes = listener.calibration_finishes;
    const uint32_t configure_calls = runtime.csi_pipeline_.capture_service_.enable_attempts();
    TEST_ASSERT_EQUAL(CsiCaptureProfile::HT20, runtime.get_snapshot().csi_capture_profile);
    TEST_ASSERT_EQUAL(kSupportsWifiRaw, runtime.set_traffic_generator_mode(TrafficGeneratorMode::WIFI_RAW));
    if (!kSupportsWifiRaw) {
      TEST_ASSERT_EQUAL(TrafficGeneratorMode::PING, generator.mode);
      TEST_ASSERT_EQUAL(configure_calls, runtime.csi_pipeline_.capture_service_.enable_attempts());
      TEST_ASSERT_EQUAL(calibration_starts, listener.calibration_starts);
      TEST_ASSERT_EQUAL(calibration_finishes, listener.calibration_finishes);
      TrafficGeneratorMode saved{};
      bool has_saved = false;
      TEST_ASSERT_EQUAL(ESP_OK, load_runtime_traffic_generator_mode(&saved, &has_saved));
      TEST_ASSERT_FALSE(has_saved);
      runtime.shutdown();
      continue;
    }
    TEST_ASSERT_EQUAL(TrafficGeneratorMode::WIFI_RAW, generator.mode);
    TEST_ASSERT_EQUAL(CsiCaptureProfile::LLTF20, runtime.get_snapshot().csi_capture_profile);
    // AUTO starts on HT20; wifi_raw switches to LLTF20 and rearms CSI.
    TEST_ASSERT_EQUAL(configure_calls + 1U, runtime.csi_pipeline_.capture_service_.enable_attempts());
    TEST_ASSERT_EQUAL(algorithm == DetectionAlgorithm::LIGHTWEIGHT, runtime.is_calibrating());
    TEST_ASSERT_EQUAL(calibration_starts + (algorithm == DetectionAlgorithm::LIGHTWEIGHT ? 1 : 0),
                      listener.calibration_starts);
    TEST_ASSERT_EQUAL(calibration_finishes, listener.calibration_finishes);
    TEST_ASSERT_EQUAL_FLOAT(0.73f, runtime.get_snapshot().threshold);
    TrafficGeneratorMode saved{};
    bool has_saved = false;
    TEST_ASSERT_EQUAL(ESP_OK, load_runtime_traffic_generator_mode(&saved, &has_saved));
    TEST_ASSERT_TRUE(has_saved);
    TEST_ASSERT_EQUAL(TrafficGeneratorMode::WIFI_RAW, saved);
    TEST_ASSERT_TRUE(runtime.set_traffic_generator_mode(TrafficGeneratorMode::EXTERNAL_HOST));
    TEST_ASSERT_TRUE(runtime.set_traffic_generator_mode(TrafficGeneratorMode::PING));
    TEST_ASSERT_EQUAL(CsiCaptureProfile::HT20, runtime.get_snapshot().csi_capture_profile);
    runtime.shutdown();
  }
}

void test_runtime_gateway_renewal_retargets_the_sender_after_a_held_stop(void) {
  for (const auto mode : {TrafficGeneratorMode::PING, TrafficGeneratorMode::DNS, TrafficGeneratorMode::DNS_TCP}) {
    g_esp_netif_mock.ip_addr = 0U;
    prepare_deferred_traffic_task();
    RuntimeConfig config;
    config.traffic_generator_mode = mode;
    TrafficGeneratorService generator;
    FakeCsiTrafficIngress ingress;
    EspIdfRuntime runtime(config, generator, ingress);
    DeferredTrafficTaskScope scope(runtime, generator);
    TEST_ASSERT_TRUE(runtime.setup());
    esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);
    auto ip = emit_station_ip();
    runtime.loop();
    TEST_ASSERT_TRUE(generator.has_live_worker());
    TEST_ASSERT_EQUAL(ip.ip_info.gw.addr, generator.target_addr_);
    const auto calibration = runtime.get_snapshot().calibration_id;

    runtime.hold_pending_traffic_restart(true);
    ip.ip_info.gw.addr = g_esp_netif_mock.gw_addr = 0x0201A8C0U;
    esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &ip);
    runtime.loop();
    TEST_ASSERT_FALSE(generator.has_live_worker());
    TEST_ASSERT_FALSE(runtime.traffic_allows_radio_work());
    run_pending_traffic_task();
    runtime.loop();
    TEST_ASSERT_TRUE(runtime.traffic_allows_radio_work());
    // A newer lease can arrive after the old sender exits but before the hold clears.
    ip.ip_info.gw.addr = g_esp_netif_mock.gw_addr = 0x0301A8C0U;
    esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &ip);
    runtime.loop();
    if (mode == TrafficGeneratorMode::DNS_TCP) {
      TEST_ASSERT_TRUE(runtime.set_traffic_generator_mode(TrafficGeneratorMode::PING));
    }
    TEST_ASSERT_FALSE(generator.has_live_worker());
    TEST_ASSERT_EQUAL(calibration, runtime.get_snapshot().calibration_id);
    runtime.hold_pending_traffic_restart(false);
    runtime.loop();
    TEST_ASSERT_TRUE(generator.has_live_worker());
    TEST_ASSERT_EQUAL(2U, g_freertos_task_mock.create_calls);
    TEST_ASSERT_EQUAL(ip.ip_info.gw.addr, generator.target_addr_);
    TEST_ASSERT_EQUAL(ip.ip_info.gw.addr, runtime.csi_pipeline_.traffic_filter_.internal_target_ip_addr);
    TEST_ASSERT_EQUAL(calibration + 1U, runtime.get_snapshot().calibration_id);
    TEST_ASSERT_TRUE(runtime.is_calibrating());
    TEST_ASSERT_TRUE(runtime.csi_receive_path_check_pending_);
  }
}

void test_runtime_gateway_renewal_preserves_raw_collection_and_independent_sources(void) {
  for (const auto mode : {TrafficGeneratorMode::PING, TrafficGeneratorMode::EXTERNAL_HOST,
                          TrafficGeneratorMode::WIFI_RAW}) {
    if (!runtime_traffic_generator_mode_supported(mode)) continue;
    g_esp_netif_mock.ip_addr = 0U;
    RuntimeConfig config;
    config.traffic_generator_mode = mode;
    FakeCsiTrafficGenerator generator;
    FakeCsiTrafficIngress ingress;
    EspIdfRuntime runtime(config, generator, ingress);
    TEST_ASSERT_TRUE(runtime.setup());
    esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);
    auto ip = emit_station_ip();
    runtime.loop();
    runtime.capabilities_.supports_raw_csi = true;
    TEST_ASSERT_TRUE(runtime.start_raw_collection(&accept_raw_packet, nullptr));
    const auto stops = generator.stop_calls;
    const auto ingress_stops = ingress.stop_calls;
    runtime.hold_pending_traffic_restart(true);
    ip.ip_info.gw.addr = g_esp_netif_mock.gw_addr = 0x0201A8C0U;
    esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &ip);
    runtime.loop();
    TEST_ASSERT_EQUAL(mode != TrafficGeneratorMode::PING, runtime.csi_traffic_service_.source_is_active());
    ip.ip_info.gw.addr = g_esp_netif_mock.gw_addr = 0x0301A8C0U;
    esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &ip);
    runtime.hold_pending_traffic_restart(false);
    runtime.loop();
    TEST_ASSERT_TRUE(runtime.csi_pipeline_.raw_capture_active());
    TEST_ASSERT_FALSE(runtime.is_calibrating());
    TEST_ASSERT_TRUE(runtime.csi_traffic_service_.source_is_active());
    TEST_ASSERT_EQUAL(ingress_stops, ingress.stop_calls);
    TEST_ASSERT_EQUAL(stops + (mode == TrafficGeneratorMode::PING ? 1U : 0U), generator.stop_calls);
    if (mode == TrafficGeneratorMode::PING) TEST_ASSERT_EQUAL(ip.ip_info.gw.addr, generator.gateway_addr);
    runtime.shutdown();
  }
}

void test_runtime_traffic_destination_tracks_config_across_restarts_and_gateway_changes(void) {
  for (const char *target : {"", "192.168.1.53"}) {
    nvs_mock_reset();
    RuntimeConfig config;
    config.detection_algorithm = DetectionAlgorithm::HIGH_ACCURACY;
    config.traffic_generator_target_ip = target;
    FakeCsiTrafficGenerator generator;
    FakeCsiTrafficIngress ingress;
    EspIdfRuntime runtime(config, generator, ingress);
    TEST_ASSERT_TRUE(runtime.setup());
    esp_netif_ip_info_t ip_info{};
    ip_info.ip.addr = 0x1101A8C0U;
    ip_info.gw.addr = 0x0101A8C0U;
    for (const auto mode : {TrafficGeneratorMode::PING, TrafficGeneratorMode::DNS, TrafficGeneratorMode::DNS_TCP}) {
      runtime.stop_sensing_services_();
      ip_info.gw.addr += 0x01000000U;
      runtime.on_wifi_connected_(ip_info);
      TEST_ASSERT_TRUE(runtime.set_traffic_generator_mode(mode));
      const uint32_t expected = target[0] == '\0' ? ip_info.gw.addr : 0x3501A8C0U;
      TEST_ASSERT_TRUE(generator.is_running());
      TEST_ASSERT_EQUAL(expected, generator.gateway_addr);
      TEST_ASSERT_EQUAL(expected, runtime.csi_pipeline_.traffic_filter_.internal_target_ip_addr);
      TEST_ASSERT_TRUE(runtime.set_traffic_generator_mode(TrafficGeneratorMode::EXTERNAL_HOST));
      TEST_ASSERT_FALSE(generator.is_running());
      TEST_ASSERT_TRUE(runtime.set_traffic_generator_mode(mode));
      TEST_ASSERT_EQUAL(expected, generator.gateway_addr);
      TEST_ASSERT_EQUAL(expected, runtime.csi_pipeline_.traffic_filter_.internal_target_ip_addr);
      const auto starts = generator.start_calls;
      ip_info.gw.addr += 0x01000000U;
      runtime.on_wifi_connected_(ip_info);
      const uint32_t renewed = target[0] == '\0' ? ip_info.gw.addr : expected;
      TEST_ASSERT_EQUAL(starts + (renewed == expected ? 0U : 1U), generator.start_calls);
      TEST_ASSERT_EQUAL(renewed, generator.gateway_addr);
      TEST_ASSERT_EQUAL(renewed, runtime.csi_pipeline_.traffic_filter_.internal_target_ip_addr);
    }
    runtime.shutdown();
  }
}

void test_traffic_source_target_support_applies_to_config_controls_persistence_and_discovery(void) {
  TEST_ASSERT_FALSE(runtime_traffic_generator_mode_supported(static_cast<TrafficGeneratorMode>(0xff)));
  for (const auto mode : {TrafficGeneratorMode::PING, TrafficGeneratorMode::DNS,
                          TrafficGeneratorMode::DNS_TCP, TrafficGeneratorMode::WIFI_RAW}) {
    nvs_mock_reset();
    esp_event_mock_reset();
    const bool supported = mode != TrafficGeneratorMode::WIFI_RAW || kSupportsWifiRaw;
    TEST_ASSERT_EQUAL(supported, runtime_traffic_generator_mode_supported(mode));
    RuntimeConfig config;
    config.persist_runtime_overrides = true;
    config.traffic_generator_mode = mode;
    TEST_ASSERT_EQUAL(supported ? RuntimeConfigError::NONE : RuntimeConfigError::TRAFFIC_GENERATOR_MODE,
                      validate_runtime_config(config));
    RuntimeFrontendController controller;
    TEST_ASSERT_EQUAL(supported, controller.set_traffic_generator_mode(mode));
    TEST_ASSERT_EQUAL(supported ? mode : RuntimeConfig{}.traffic_generator_mode,
                      controller.config().traffic_generator_mode);
    FakeCsiTrafficGenerator generator;
    FakeCsiTrafficIngress ingress;
    {
      EspIdfRuntime runtime(config, generator, ingress);
      TEST_ASSERT_EQUAL(supported, runtime.setup());
      runtime.shutdown();
    }
    // Seed a value saved by older firmware, including a now-unsupported mode.
    TEST_ASSERT_EQUAL(ESP_OK, save_runtime_traffic_generator_mode(mode));
    esp_event_mock_reset();
    config.traffic_generator_mode = TrafficGeneratorMode::DNS;
    EspIdfRuntime restored(config, generator, ingress);
    TEST_ASSERT_TRUE(restored.setup());
    TEST_ASSERT_EQUAL(supported ? mode : config.traffic_generator_mode,
                      restored.config_.traffic_generator_mode);
    restored.shutdown();
  }
  FrontendHaMqttSettings settings;
  settings.traffic_generator_mode_object_id = "traffic_generator_mode";
  const auto messages = build_frontend_ha_discovery_messages(settings, {}, false, false, true);
  const auto message = std::find_if(messages.begin(), messages.end(), [](const auto &entry) {
    return entry.topic.find("/traffic_generator_mode/config") != std::string::npos;
  });
  TEST_ASSERT_TRUE(message != messages.end());
  const std::string &discovery = message->payload;
  TEST_ASSERT_EQUAL(kSupportsWifiRaw, discovery.find("\"wifi_raw\"") != std::string::npos);
  for (const char *mode : {"\"ping\"", "\"dns\"", "\"dns_tcp\""}) {
    TEST_ASSERT_TRUE(discovery.find(mode) != std::string::npos);
  }
}

void test_raw_destination_persists_and_restarts_only_raw_traffic(void) {
  RuntimeConfig config;
  config.persist_runtime_overrides = true;
  config.detection_algorithm = DetectionAlgorithm::HIGH_ACCURACY;
  FakeCsiTrafficGenerator generator;
  FakeCsiTrafficIngress ingress;
  EspIdfRuntime runtime(config, generator, ingress);
  TEST_ASSERT_TRUE(runtime.setup());
  if (!runtime_traffic_generator_mode_supported(TrafficGeneratorMode::WIFI_RAW)) {
    TEST_ASSERT_FALSE(runtime.set_traffic_generator_target_mac("10:b4:1d:e8:ec:00"));
    runtime.shutdown();
    return;
  }
  esp_netif_ip_info_t ip{};
  ip.ip.addr = ip.gw.addr = 0x0101A8C0U;
  runtime.on_wifi_connected_(ip);
  const auto starts = generator.start_calls;
  TEST_ASSERT_TRUE(runtime.set_traffic_generator_target_mac("10:b4:1d:e8:ec:00"));
  TEST_ASSERT_EQUAL(starts, generator.start_calls);
  TEST_ASSERT_TRUE(runtime.set_traffic_generator_mode(TrafficGeneratorMode::WIFI_RAW));
  TEST_ASSERT_EQUAL_STRING("10:b4:1d:e8:ec:00", generator.target_mac.c_str());
  TEST_ASSERT_TRUE(runtime.set_traffic_generator_target_mac("auto"));
  TEST_ASSERT_EQUAL_STRING("auto", generator.target_mac.c_str());
  TEST_ASSERT_TRUE(generator.start_calls > starts);
  nvs_mock_set_open_result(ESP_FAIL);
  TEST_ASSERT_FALSE(runtime.set_traffic_generator_target_mac("10:b4:1d:e8:ec:02"));
  TEST_ASSERT_EQUAL_STRING("auto", runtime.effective_config().traffic_generator_target_mac.c_str());
  TEST_ASSERT_EQUAL_STRING("auto", generator.target_mac.c_str());
  nvs_mock_set_open_result(ESP_OK);
  TEST_ASSERT_FALSE(runtime.set_traffic_generator_target_mac("ff:ff:ff:ff:ff:ff"));
  const uint8_t station[6] = {0x02, 0x11, 0x22, 0x33, 0x44, 0x55};
  std::memcpy(g_esp_wifi_mock.mac, station, sizeof(station));
  TEST_ASSERT_FALSE(runtime.set_traffic_generator_target_mac("02:11:22:33:44:55"));
  TEST_ASSERT_EQUAL_STRING("auto", runtime.effective_config().traffic_generator_target_mac.c_str());
  // Hex case does not change the destination, so the stored form is canonical.
  TEST_ASSERT_TRUE(runtime.set_traffic_generator_target_mac("10:B4:1D:E8:EC:00"));
  TEST_ASSERT_EQUAL_STRING("10:b4:1d:e8:ec:00", runtime.effective_config().traffic_generator_target_mac.c_str());
  const auto restarts = generator.start_calls;
  TEST_ASSERT_TRUE(runtime.set_traffic_generator_target_mac("10:b4:1d:e8:ec:00"));
  TEST_ASSERT_EQUAL(restarts, generator.start_calls);
  runtime.shutdown();
  EspIdfRuntime restored(config, generator, ingress);
  TEST_ASSERT_TRUE(restored.setup());
  TEST_ASSERT_EQUAL_STRING("10:b4:1d:e8:ec:00", restored.effective_config().traffic_generator_target_mac.c_str());
  restored.shutdown();
}

void test_csi_sample_spacing_reaches_the_sampler_and_persists(void) {
  RuntimeConfig config;
  config.persist_runtime_overrides = true;
  FakeCsiTrafficGenerator generator;
  FakeCsiTrafficIngress ingress;
  EspIdfRuntime runtime(config, generator, ingress);
  TEST_ASSERT_TRUE(runtime.setup());
  TEST_ASSERT_TRUE(runtime.capabilities_.supports_csi_sample_spacing);
  TEST_ASSERT_TRUE(runtime.csi_pipeline_.csi_sample_spacing() == TemporalCsiSpacing::HALF_SLOT);
  TEST_ASSERT_EQUAL(5000U, runtime.csi_pipeline_.sampler_.minimum_sample_spacing_us());

  // Ping, the default source, applies the setting.
  TEST_ASSERT_TRUE(runtime.set_csi_sample_spacing(TemporalCsiSpacing::DISTINCT));
  TEST_ASSERT_TRUE(runtime.effective_config().csi_sample_spacing == TemporalCsiSpacing::DISTINCT);
  TEST_ASSERT_TRUE(runtime.csi_pipeline_.csi_sample_spacing() == TemporalCsiSpacing::DISTINCT);
  TEST_ASSERT_EQUAL(1U, runtime.csi_pipeline_.sampler_.minimum_sample_spacing_us());
  TEST_ASSERT_FALSE(runtime.set_csi_sample_spacing(static_cast<TemporalCsiSpacing>(0x7f)));

  // Every traffic source keeps the rule.
  for (TrafficGeneratorMode mode : {TrafficGeneratorMode::DNS, TrafficGeneratorMode::DNS_TCP,
                                    TrafficGeneratorMode::WIFI_RAW, TrafficGeneratorMode::EXTERNAL_HOST}) {
    if (mode == TrafficGeneratorMode::WIFI_RAW && !kSupportsWifiRaw) continue;
    TEST_ASSERT_TRUE(runtime.set_traffic_generator_mode(mode));
    TEST_ASSERT_TRUE(runtime.csi_pipeline_.csi_sample_spacing() == TemporalCsiSpacing::DISTINCT);
    TEST_ASSERT_EQUAL(1U, runtime.csi_pipeline_.sampler_.minimum_sample_spacing_us());
  }

  // A failed save leaves the active rule unchanged.
  nvs_mock_set_open_result(ESP_FAIL);
  TEST_ASSERT_FALSE(runtime.set_csi_sample_spacing(TemporalCsiSpacing::HALF_SLOT));
  TEST_ASSERT_TRUE(runtime.csi_pipeline_.csi_sample_spacing() == TemporalCsiSpacing::DISTINCT);
  nvs_mock_set_open_result(ESP_OK);
  runtime.shutdown();

  EspIdfRuntime restored(config, generator, ingress);
  TEST_ASSERT_TRUE(restored.setup());
  TEST_ASSERT_TRUE(restored.effective_config().csi_sample_spacing == TemporalCsiSpacing::DISTINCT);
  TEST_ASSERT_TRUE(restored.csi_pipeline_.csi_sample_spacing() == TemporalCsiSpacing::DISTINCT);
  restored.shutdown();
}

int main(int argc, char **argv) {
  (void)argc;
  (void)argv;
  UNITY_BEGIN();
  RUN_TEST(test_raw_destination_persists_and_restarts_only_raw_traffic);
  RUN_TEST(test_csi_sample_spacing_reaches_the_sampler_and_persists);
  RUN_TEST(test_runtime_healthy_startup_does_not_scan_even_when_csi_is_rejected);
  RUN_TEST(test_presence_requires_a_c5_and_accepts_all_supported_rates);
#if CONFIG_IDF_TARGET_ESP32C5
  RUN_TEST(test_c5_vht20_presence_observes_motion_without_changing_its_transitions);
  RUN_TEST(test_c5_presence_at_50_pps_without_live_telemetry_rejects_sparse_input);
  RUN_TEST(test_c5_presence_restarts_grid_only_after_a_full_second_of_silence);
  RUN_TEST(test_c5_presence_warms_up_during_motion_calibration_and_expires_on_loss);
  RUN_TEST(test_c5_presence_receives_shared_amplitudes_from_both_motion_detectors);
  RUN_TEST(test_c5_presence_tracks_ht20_vht20_and_lltf_profile_changes);
  RUN_TEST(test_c5_budget_shortens_only_early_batches_and_prioritizes_a_due_heartbeat);
  RUN_TEST(test_c5_heartbeat_retries_once_without_losing_packet_counts);
  RUN_TEST(test_c5_shared_budget_preserves_high_accuracy_and_finishes_each_presence_bin);
  RUN_TEST(test_c5_foreign_callbacks_do_not_mask_missing_auto_vht_samples);
  RUN_TEST(test_c5_external_requires_markers_and_rearms_after_mode_change);
  RUN_TEST(test_c5_one_accepted_vht_sample_does_not_hide_a_stalled_receiver);
  RUN_TEST(test_c5_inconclusive_reception_stops_tracking_without_recovery);
  RUN_TEST(test_c5_only_tracks_replies_for_auto_vht20);
#endif
  RUN_TEST(test_runtime_silent_startup_refreshes_once_then_resumes_on_failure_or_timeout);
  RUN_TEST(test_runtime_stray_callbacks_do_not_hide_a_silent_receive_path);
  RUN_TEST(test_runtime_absent_or_stopped_traffic_does_not_trigger_a_refresh);
  RUN_TEST(test_runtime_external_wifi_stack_owns_recovery_scan_results);
  RUN_TEST(test_runtime_defers_busy_refresh_with_capture_running_and_a_bounded_request_window);
  RUN_TEST(test_runtime_profile_change_rechecks_the_receive_path);
  RUN_TEST(test_runtime_reports_a_receive_path_still_silent_after_its_refresh);
  RUN_TEST(test_runtime_detector_switch_preserves_state_when_calibrator_allocation_fails);
  RUN_TEST(test_runtime_calibration_can_restart_from_completion_callback);
  RUN_TEST(test_runtime_calibration_allocation_failure_does_not_emit_started);
  RUN_TEST(test_runtime_calibration_id_wrap_skips_the_uninitialized_value);
  RUN_TEST(test_traffic_source_target_support_applies_to_config_controls_persistence_and_discovery);
  RUN_TEST(test_runtime_traffic_destination_tracks_config_across_restarts_and_gateway_changes);
  RUN_TEST(test_runtime_gateway_renewal_retargets_the_sender_after_a_held_stop);
  RUN_TEST(test_runtime_gateway_renewal_preserves_raw_collection_and_independent_sources);
  RUN_TEST(test_runtime_motion_callback_includes_the_transition_score);
  RUN_TEST(test_runtime_motion_callback_uses_the_threshold_that_just_settled);
  RUN_TEST(test_runtime_two_packets_per_second_stay_ready_until_input_expires);
  RUN_TEST(test_runtime_pending_sample_keeps_readiness_across_a_heartbeat_deadline);
  RUN_TEST(test_runtime_one_packet_per_second_keeps_a_1500_ms_window_ready);
  RUN_TEST(test_runtime_two_packets_per_second_with_jitter_stay_ready_between_callbacks);
  RUN_TEST(test_runtime_readiness_requires_valid_recent_csi_and_recovers_after_quality_gap);
  RUN_TEST(test_runtime_readiness_holds_brief_coverage_dips_and_drops_on_real_loss);
  RUN_TEST(test_duplicate_ip_overflow_preserves_external_raw_collection);
  if (kSupportsWifiRaw) {
    RUN_TEST(test_raw_disconnect_during_csi_settle_with_cached_ap_cancels_launch);
    RUN_TEST(test_raw_disconnect_during_csi_settle_with_unavailable_ap_avoids_fault);
    RUN_TEST(test_raw_disconnect_before_driver_entry_cancels_send_without_error);
    RUN_TEST(test_raw_disconnect_prevents_sends_before_the_runtime_loop);
    RUN_TEST(test_raw_station_stop_without_disconnect_prevents_sends_and_allows_restart);
    RUN_TEST(test_raw_sender_recovers_when_duplicate_ip_events_overwrite_disconnect);
    RUN_TEST(test_raw_sender_recovers_before_overflow_counter_is_published);
    RUN_TEST(test_raw_disconnect_preserves_an_in_flight_error_and_blocks_retries);
    RUN_TEST(test_raw_reassociation_without_disconnect_blocks_the_old_worker);
  }
  RUN_TEST(test_runtime_stop_retires_diagnostics_before_notifying);
  RUN_TEST(test_runtime_reassociation_restarts_traffic_without_ip_or_channel_change);
  RUN_TEST(test_wifi_raw_switch_preserves_ml_threshold_and_recalibrates_lightweight_only);
  RUN_TEST(test_runtime_calibration_consumes_evaluations_resets_on_gaps_and_finishes);
  RUN_TEST(test_runtime_recalibration_during_motion_keeps_the_live_threshold);
  RUN_TEST(test_runtime_traffic_change_restarts_a_running_calibration);
  RUN_TEST(test_runtime_calibration_id_follows_only_effective_source_changes);
  RUN_TEST(test_runtime_detector_cancellation_rejects_reentrant_source_changes);
  RUN_TEST(test_controller_rearm_during_detector_switch_cannot_calibrate_the_old_detector);
  RUN_TEST(test_controller_rearm_from_cancellation_delivers_idle_before_the_next_start);
  RUN_TEST(test_controller_restart_requested_during_a_threshold_write_needs_a_retry);
  RUN_TEST(test_runtime_high_accuracy_reset_preserves_completion_across_a_detector_switch);
  RUN_TEST(test_controller_keeps_the_last_nested_edit_across_callbacks_and_restart);
  RUN_TEST(test_runtime_blocks_nested_raw_transitions_during_cancellation);
  RUN_TEST(test_runtime_rearm_from_a_stop_notification_resumes_capture);
  RUN_TEST(test_runtime_profile_change_keeps_traffic_stopped_if_cancellation_disarms_sensing);
  RUN_TEST(test_runtime_profile_change_rearms_once_after_cancellation);
  RUN_TEST(test_runtime_discards_previous_source_evidence_during_deferred_traffic_changes);
  RUN_TEST(test_runtime_cancels_the_previous_calibration_when_a_traffic_change_fails);
  RUN_TEST(test_runtime_rejects_recalibration_with_stopped_capture);
  RUN_TEST(test_runtime_applies_only_the_latest_source_when_traffic_changes_overlap);
  RUN_TEST(test_runtime_defers_new_calibration_id_until_the_new_source_is_live);
  RUN_TEST(test_runtime_startup_calibration_during_motion_keeps_the_default);
  RUN_TEST(test_runtime_rejects_invalid_detector_geometry_before_starting_services);
  RUN_TEST(test_runtime_default_threshold_follows_the_configured_detector);
  RUN_TEST(test_runtime_ignores_saved_controls_unless_persistence_is_enabled);
  RUN_TEST(test_runtime_rejects_invalid_or_unpersisted_controls_without_changing_config);
  RUN_TEST(test_runtime_external_traffic_recovers_motion_after_ping_start_fails);
  RUN_TEST(test_runtime_restores_internal_traffic_when_external_source_cannot_start);
  RUN_TEST(test_runtime_detector_switch_updates_pipeline_threshold_and_calibration);
  RUN_TEST(test_runtime_detector_configuration_preserves_the_requested_threshold);
  RUN_TEST(test_runtime_traffic_updates_roll_back_when_persistence_fails);
  RUN_TEST(test_runtime_detector_adaptation_emits_threshold_changed_without_live_telemetry);
  RUN_TEST(test_runtime_motion_hits_runtime_updates_pipeline_and_persists);
  RUN_TEST(test_runtime_setup_loads_all_persisted_runtime_controls);
  RUN_TEST(test_runtime_without_persistence_ignores_and_never_writes_saved_controls);
  RUN_TEST(test_runtime_diagnostics_cache_current_wifi_association);
  RUN_TEST(test_runtime_channel_change_rearms_csi_and_restarts_calibration);
  RUN_TEST(test_runtime_services_armed_preserves_wifi_ip_and_restarts_capture);
  RUN_TEST(test_runtime_sensing_reasserts_promiscuous_disabled_before_capture);
  RUN_TEST(test_runtime_disconnect_or_disarm_cancels_refresh_and_discards_queued_completion);
  RUN_TEST(test_runtime_raw_collection_restores_armed_and_disarmed_sensing);
  RUN_TEST(test_runtime_raw_collection_terminates_on_wifi_loss_and_channel_change);
  RUN_TEST(test_raw_restart_waits_for_the_previous_capture_to_finish);
  RUN_TEST(test_raw_stop_requires_a_clean_disable_before_resuming_sensing);
  RUN_TEST(test_runtime_disables_capture_only_after_the_traffic_task_exits);
  RUN_TEST(test_runtime_channel_change_rearms_after_the_traffic_task_and_held_radio_work);
  RUN_TEST(test_runtime_reconnect_while_traffic_stops_rearms_capture_after_its_disable);
  RUN_TEST(test_runtime_reports_a_traffic_task_that_does_not_stop_and_keeps_waiting);
  RUN_TEST(test_controller_setup_after_shutdown_waits_for_the_previous_traffic_task);
  RUN_TEST(test_recovered_traffic_stop_does_not_fault_the_next_runtime);
  RUN_TEST(test_runtime_channel_change_cold_resets_ml_without_calibration);
  return UNITY_END();
}

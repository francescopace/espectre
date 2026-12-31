/*
 * ESPectre - CSI Pipeline
 *
 * Runs CSI capture, detector evaluation, and motion-state publishing for
 * sensing runtimes.
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#include "csi_pipeline.h"
#include <algorithm>
#include <sdkconfig.h>
#include "core/espectre_log.h"
#include "esp_timer.h"
#include "csi_frame_identity.h"
#include "csi_phy_filter.h"
#include "raw_csi_metadata.h"

namespace espectre {

static const char *TAG = "CsiPipeline";

void CsiPipeline::init(BaseDetector* detector, IWiFiCSI* wifi_csi) {
#if CONFIG_ESPECTRE_HT40_PAIRS_2G || CONFIG_ESPECTRE_HT40_PAIRS_5G
  ht40_realigner_.reset();
#endif
  detector_ = detector;
  last_heartbeat_ms_ = 0U;
  has_detector_input_ = false;
  packets_processed_.store(0U, std::memory_order_relaxed);
  capture_service_.init(wifi_csi);
  capture_service_.set_packet_callback(&CsiPipeline::capture_packet_callback_, this);
  capture_service_.set_channel_change_callback(&CsiPipeline::capture_channel_change_callback_, this);
  accepted_packets_total_.store(0U, std::memory_order_relaxed);
  traffic_rejected_packets_total_.store(0U, std::memory_order_relaxed);
  pending_frames_.clear();
  pending_frame_drops_.store(0U, std::memory_order_relaxed);
  sampler_.reset();
  pending_candidate_valid_ = false;
  if (detector_ != nullptr) {
    detector_->set_minimum_valid_samples(
        static_cast<uint16_t>(sampler_.minimum_valid_slots()));
  }
  reset_motion_state_filter_();
  
  ESPECTRE_LOGD(TAG, "CSI Pipeline initialized with %s detector",
           detector_ ? detector_->get_name() : "NULL");
}

bool CsiPipeline::set_threshold(float threshold) {
  if (detector_ == nullptr) {
    return false;
  }
  if (!detector_->set_threshold(threshold)) {
    ESPECTRE_LOGW(TAG, "Rejected invalid threshold: %.3f", threshold);
    return false;
  }
  ESPECTRE_LOGD(TAG, "Threshold updated: %.2f", threshold);
  return true;
}

void CsiPipeline::set_motion_hit_thresholds(uint8_t motion_on_hits, uint8_t motion_off_hits, bool reset_filter) {
  set_motion_on_hits(motion_on_hits);
  set_motion_off_hits(motion_off_hits);
  if (reset_filter) {
    reset_motion_state_filter_(effective_motion_state_);
  }
}

void CsiPipeline::set_detector(BaseDetector *detector) {
  detector_ = detector;
  if (detector_ != nullptr) {
    detector_->set_minimum_valid_samples(
        static_cast<uint16_t>(sampler_.minimum_valid_slots()));
  }
  clear_detector_state_();
  ESPECTRE_LOGD(TAG, "Detector updated to %s", detector_ != nullptr ? detector_->get_name() : "NULL");
}

void CsiPipeline::clear_detector_buffer(bool preserve_presence) {
  // Frames accepted before this reset belong to the previous calibration or
  // channel epoch and must not repopulate the freshly cleared detector.
  pending_frames_.clear();
  live_telemetry_event_.clear();
  clear_detector_state_(preserve_presence);
  dispatch_motion_state_();
}

bool CsiPipeline::start_raw_capture(raw_csi_packet_callback_t callback, void *context) {
  if (callback == nullptr || raw_capture_active()) {
    return false;
  }
  pending_frames_.clear();
  pending_candidate_valid_ = false;
  live_telemetry_event_.clear();
  motion_state_event_.clear();
  detection_timing_.clear();
  clear_detector_state_();
  // Snapshot the association once, outside Wi-Fi callback context. An
  // unavailable or mismatched BSSID leaves the AP provenance unknown.
  wifi_ap_record_t ap{};
  const bool associated = esp_wifi_sta_get_ap_info(&ap) == ESP_OK;
  {
    std::lock_guard<std::mutex> lock(raw_packet_lock_);
    if (associated) {
      std::copy_n(ap.bssid, raw_ap_bssid_.size(), raw_ap_bssid_.begin());
    } else {
      raw_ap_bssid_.fill(0U);
    }
    raw_packet_context_ = context;
    raw_packet_callback_.store(callback, std::memory_order_release);
  }
  return true;
}

void CsiPipeline::stop_raw_capture() {
  {
    std::lock_guard<std::mutex> lock(raw_packet_lock_);
    raw_packet_callback_.store(nullptr, std::memory_order_release);
    raw_packet_context_ = nullptr;
  }
  pending_frames_.clear();
  pending_candidate_valid_ = false;
  live_telemetry_event_.clear();
  motion_state_event_.clear();
  detection_timing_.clear();
  clear_detector_state_();
}

void CsiPipeline::clear_detector_state_(bool preserve_presence) {
#if CONFIG_ESPECTRE_HT40_PAIRS_2G || CONFIG_ESPECTRE_HT40_PAIRS_5G
  ht40_realigner_.reset();
#endif
  if (!preserve_presence) reset_presence();
  has_detector_input_ = false;
  if (detector_) {
    MotionState previous_state = effective_motion_state_;
    // Cold reset: clear turbulence history and state.
    // Required after channel switch and post-calibration to avoid stale samples.
    detector_->clear_buffer();
    cadence_.reset_window();
    // Detector changes and calibration boundaries invalidate feature data,
    // but they are not discontinuities in the Wi-Fi RX clock. Preserve the
    // temporal grid phase so the same packet stream keeps the same slot map.
    sampler_.clear_window_preserving_phase();
    pending_candidate_valid_ = false;
    reset_motion_state_filter_();
    request_motion_state_callback_(previous_state, effective_motion_state_);
  }
}

void CsiPipeline::request_motion_state_callback_(MotionState previous_state, MotionState current_state) {
  if (previous_state == current_state) {
    return;
  }
  // Later evaluations in this batch can change both values before dispatch.
  motion_state_event_.post(current_state, detector_->get_motion_metric(), detector_->get_threshold());
}

void CsiPipeline::dispatch_motion_state_() {
  MotionState motion_state = MotionState::IDLE;
  float movement = 0.0f;
  float threshold = 0.0f;
  if (motion_state_event_.take(motion_state, movement, threshold) && motion_state_callback_) {
    motion_state_callback_(motion_state, movement, threshold);
  }
}

void CsiPipeline::process_capture() {
#if ESPECTRE_RUNTIME_HAS_PRESENCE
  if (loop_budget_ && presence_ && (presence_->pending() || presence_->sequence())) {
    loop_budget_->activate();
  }
#endif
  drain_pending_frames_();
  // At 1 or 2 pps, the previous input can expire before the next packet
  // arrives. Commit a fresh candidate at that deadline without bridging
  // a full window of missing traffic.
  if (enabled_ && has_detector_input_ && has_sparse_candidate_()) {
    const int64_t window_us = static_cast<int64_t>(sampler_.window_size_ms()) * 1000;
    const int64_t now_us = esp_timer_get_time();
    if (now_us - last_detector_input_us_ >= window_us &&
        candidate_covers_deadline_(now_us, window_us) && sampler_.flush()) {
      process_admitted_candidate_(now_us);
    }
  }
#if ESPECTRE_RUNTIME_HAS_PRESENCE
  // Idle time can invalidate a result even when no further packet arrives.
  // Never close a bin ahead of a candidate held by the temporal sampler.
  if (presence_ != nullptr && has_detector_input_ &&
      esp_timer_get_time() - last_detector_input_us_ >= PresenceDetector::GAP_US) {
    reset_presence();
  }
  // The pending timestamp uses the same monotonic clock as callback arrival.
  // Check elapsed time again after every step, including preemption by Wi-Fi.
  if (loop_budget_ && presence_ && presence_->pending()) {
    loop_budget_->activate();
    do {
      const uint64_t now = esp_timer_get_time();
      const uint64_t end = presence_->pending_since_us();
      const uint64_t age = now >= end ? now - end : 0U;
      if (!loop_budget_->reserve_step(now, age, presence_->next_step_us(), pending_frames_.size() > 1U)) break;
      presence_->run_step();
    } while (presence_->pending());
  }
#endif
  capture_service_.loop();
}

void CsiPipeline::dispatch_detector_events() {
  dispatch_motion_state_();
  float movement = 0.0f;
  float threshold = 0.0f;
  if (live_telemetry_event_.take(movement, threshold) && live_telemetry_callback_) {
    live_telemetry_callback_(movement, threshold);
  }
}

void CsiPipeline::heartbeat_if_due(uint32_t now_ms) {
  if (!enabled_ || !packet_callback_) {
    return;
  }
  if (last_heartbeat_ms_ == 0U) {
    last_heartbeat_ms_ = now_ms;
    return;
  }
  if (now_ms - last_heartbeat_ms_ < RUNTIME_HEARTBEAT_INTERVAL_MS) {
    return;
  }
#if ESPECTRE_RUNTIME_HAS_PRESENCE
  if (loop_budget_ && presence_ && loop_budget_->defer_heartbeat(esp_timer_get_time())) return;
#endif
  last_heartbeat_ms_ = now_ms;
  const uint32_t packets_received =
      packets_processed_.exchange(0U, std::memory_order_relaxed);
  packet_callback_(heartbeat_motion_state_.load(std::memory_order_relaxed), packets_received);
}

void CsiPipeline::set_traffic_filter(const CsiFrameFilterConfig &config) {
#if CONFIG_ESPECTRE_HT40_PAIRS_2G || CONFIG_ESPECTRE_HT40_PAIRS_5G
  ht40_realigner_.reset();
#endif
  reset_presence();
  std::lock_guard<detail::PendingEventLock> lock(traffic_filter_lock_);
  traffic_filter_ = config;
  traffic_filter_configured_ = true;
}

MotionState CsiPipeline::update_effective_motion_state_(MotionState detector_state) {
  if (detector_state == effective_motion_state_) {
    pending_motion_state_ = effective_motion_state_;
    pending_state_hits_ = 0;
    return effective_motion_state_;
  }

  if (detector_state != pending_motion_state_) {
    pending_motion_state_ = detector_state;
    pending_state_hits_ = 1;
  } else if (pending_state_hits_ < UINT8_MAX) {
    pending_state_hits_++;
  }

  uint8_t required_hits = (pending_motion_state_ == MotionState::MOTION) ? motion_on_hits_ : motion_off_hits_;
  if (pending_state_hits_ >= required_hits) {
    effective_motion_state_ = pending_motion_state_;
    pending_state_hits_ = 0;
  }

  return effective_motion_state_;
}

void CsiPipeline::reset_motion_state_filter_(MotionState state) {
  effective_motion_state_ = state;
  heartbeat_motion_state_.store(state, std::memory_order_relaxed);
  pending_motion_state_ = state;
  pending_state_hits_ = 0;
}

void CsiPipeline::process_packet(wifi_csi_info_t* data) {
  if (!data || !detector_) {
    return;
  }
  capture_service_.process_packet(data);
  // Direct callers are synchronous test/host paths. The hardware callback
  // enters through CsiCaptureService and is drained by the runtime loop.
  loop();
}

bool CsiPipeline::flush_pending_candidate() {
  if (!pending_candidate_valid_ || !sampler_.flush()) {
    return false;
  }
  process_admitted_candidate_(esp_timer_get_time());
  loop();
  return true;
}

bool CsiPipeline::process_next_frame_() {
  PendingCsiFrame frame;
  if (!pending_frames_.take(frame)) return false;
  if (detector_ == nullptr || frame.len != HT20_CSI_LEN) return true;
  if (frame.reset_detector_before_consume) {
    clear_detector_state_();
  }

  accepted_packets_total_.fetch_add(1U, std::memory_order_relaxed);

  const int8_t rssi_dbm = frame.rx_ctrl.rssi;
  last_rssi_dbm_ = rssi_dbm;
  last_channel_ = frame.rx_ctrl.channel;

  // The Wi-Fi RX timestamp belongs to the MAC clock, not the esp_timer clock.
  // Measure only callback-to-loop queue age with esp_timer, then translate that
  // duration into the RX timestamp domain for the sampler's unsigned age check.
  const int64_t processing_time_us = esp_timer_get_time();
  const uint32_t queue_age_us = static_cast<uint32_t>(processing_time_us) - frame.callback_time_us;
  const uint32_t sampler_now_us = frame.rx_ctrl.timestamp + queue_age_us;
  const bool emitted = sampler_.admit(
      frame.rx_ctrl.timestamp, true, sampler_now_us, true);
  if (emitted && pending_candidate_valid_) {
    process_admitted_candidate_(processing_time_us - queue_age_us);
  }
  if (sampler_.gap_reset_required()) {
    apply_gap_history_reset_();
  }
#if CONFIG_ESPECTRE_HT40_PAIRS_2G || CONFIG_ESPECTRE_HT40_PAIRS_5G
  // The smoothing history uses the full accepted stream, even when the
  // temporal sampler replaces or skips the current candidate.
  auto *sums = std::get_if<SumGrid>(&frame.csi);
  if (sums && frame.has_ht40_smoothing_flag) {
    ht40_realigner_.process(sums->data(), frame.callback_time_us,
                            csi_rx_ht_smoothing_recommended(frame.rx_ctrl));
  } else {
    ht40_realigner_.reset();
  }
#endif
  if (sampler_.selected_current()) {
    // Reconstruct the selected frame's full arrival time across low-word wrap.
    // A later frame or flush can commit it long after this loop iteration.
    pending_candidate_.callback_time_us = processing_time_us - queue_age_us;
    pending_candidate_.timestamp_us = frame.rx_ctrl.timestamp;
    pending_candidate_.rssi_dbm = rssi_dbm;
    pending_candidate_.channel = frame.rx_ctrl.channel;
    pending_candidate_.len = frame.len;
    pending_candidate_.csi = frame.csi;
    pending_candidate_valid_ = true;
  }
  return true;
}

void CsiPipeline::drain_pending_frames_() {
  // Bound one runtime-loop iteration to the backlog observed on entry. The
  // Wi-Fi callback may refill the queue while detector work is in progress;
  // consuming that refill here could keep ESPHome's watched loop task inside
  // the pipeline indefinitely.
  const size_t pending_at_loop_start = pending_frames_.size();
  for (size_t processed = 0U; processed < pending_at_loop_start; ++processed) {
    if (!process_next_frame_()) break;
#if ESPECTRE_RUNTIME_HAS_PRESENCE
    // Keep arrival timestamps and FIFO order. Sparse streams must finish
    // the batch before checking whether a held candidate has expired.
    if (loop_budget_ && presence_ && sampler_.target_pps() > 2U && processed + 1U < pending_at_loop_start &&
        loop_budget_->yield_frames(esp_timer_get_time())) {
      break;
    }
#endif
  }
}

void CsiPipeline::apply_gap_history_reset_() {
#if CONFIG_ESPECTRE_HT40_PAIRS_2G || CONFIG_ESPECTRE_HT40_PAIRS_5G
  ht40_realigner_.reset();
#endif
  reset_presence();
  if (detector_ == nullptr) {
    return;
  }
  const MotionState previous_state = effective_motion_state_;
  detector_->clear_buffer();
  cadence_.reset_window();
  reset_motion_state_filter_();
  request_motion_state_callback_(previous_state, effective_motion_state_);
}

void CsiPipeline::process_admitted_candidate_([[maybe_unused]] int64_t release_us) {
  if (!pending_candidate_valid_ || detector_ == nullptr) {
    return;
  }
  pending_candidate_valid_ = false;
  last_detector_input_us_ = pending_candidate_.callback_time_us;
  has_detector_input_ = true;
#if CONFIG_ESPECTRE_HT40_PAIRS_2G || CONFIG_ESPECTRE_HT40_PAIRS_5G
  // Keep the byte view for existing packet interceptors. Both calibration
  // and steady-state processing take their energies from the exact sums.
  ByteGrid rounded;
  const auto *sums = std::get_if<SumGrid>(&pending_candidate_.csi);
  if (sums) round_ht40_sums(sums->data(), rounded.data());
  const int8_t *csi_data = sums ? rounded.data() : std::get<ByteGrid>(pending_candidate_.csi).data();
#else
  const int8_t *csi_data = pending_candidate_.csi.data();
#endif
  const size_t csi_len = pending_candidate_.len;
  const int8_t rssi_dbm = pending_candidate_.rssi_dbm;
  const uint32_t timestamp_us = pending_candidate_.timestamp_us;
  detector_->set_packet_timestamp_us(timestamp_us);
  if (sampler_.reset_required()) {
    reset_presence();
    const MotionState previous_state = effective_motion_state_;
    detector_->clear_buffer();
    cadence_.reset_window();
    reset_motion_state_filter_();
    request_motion_state_callback_(previous_state, effective_motion_state_);
  }
  if (sampler_.missing_slots_before() > 0U) {
    detector_->advance_missing_slots(
        static_cast<uint32_t>(std::min<uint64_t>(
            sampler_.missing_slots_before(), sampler_.window_slots())));
  }

  // Evaluation cadence consumes the same admitted stream as calibration and
  // feature processing. Elapsed packet time still drives the deadline.
  const bool cadence_due = cadence_.observe(timestamp_us);

  // The startup interceptor also processes the packet during calibration.
#if CONFIG_ESPECTRE_HT40_PAIRS_2G || CONFIG_ESPECTRE_HT40_PAIRS_5G
  if (sums) detector_->set_ht40_sums(sums->data());
#endif
#if ESPECTRE_RUNTIME_HAS_PRESENCE
  PacketAmplitudes frame;
  if (presence_) detector_->request_packet_amplitudes(frame);
#endif
  const bool intercepted = packet_interceptor_ &&
      packet_interceptor_(packet_interceptor_context_, csi_data, csi_len, rssi_dbm,
                          cadence_due, cadence_.packets_since_evaluation(),
                          sampler_.reset_required());
  if (!intercepted) {
    detector_->process_packet(csi_data, csi_len, DEFAULT_SUBCARRIERS, NUM_SUBCARRIERS, rssi_dbm);
  }
#if CONFIG_ESPECTRE_HT40_PAIRS_2G || CONFIG_ESPECTRE_HT40_PAIRS_5G
  // An interceptor can consume the packet without calling the detector.
  if (sums) detector_->set_ht40_sums(nullptr);
#endif
#if ESPECTRE_RUNTIME_HAS_PRESENCE
  if (presence_) {
#if CONFIG_ESPECTRE_HT40_PAIRS_2G || CONFIG_ESPECTRE_HT40_PAIRS_5G
    if (sums) {
      presence_->process_ht40_packet(last_detector_input_us_, *sums, pending_candidate_.channel, frame);
    } else
#endif
    {
      presence_->process_packet(last_detector_input_us_, csi_data, csi_len, pending_candidate_.channel, frame);
    }
  }
#endif
  if (intercepted) {
    if (cadence_due) cadence_.after_evaluation();
    return;
  }

  packets_processed_.fetch_add(1U, std::memory_order_relaxed);

  if (cadence_due) {
    const int64_t start_us = esp_timer_get_time();
    // Update detector state on the internal cadence.
    MotionState previous_state = effective_motion_state_;
    detector_->update_state();
#if ESPECTRE_RUNTIME_HAS_PRESENCE
    if (loop_budget_ && presence_) loop_budget_->note_motion();
#endif
    // A detector that is not ready reports IDLE without evidence. Hold the
    // debounced state instead of counting that as an IDLE hit, as replay does.
    MotionState current_state = detector_->is_ready()
                                    ? update_effective_motion_state_(detector_->get_state())
                                    : effective_motion_state_;
    heartbeat_motion_state_.store(current_state, std::memory_order_relaxed);
#if ESPECTRE_RUNTIME_HAS_PRESENCE
    // A later frame releases the selected sample. Its motion evaluation
    // belongs to the release group, even across a five-second boundary.
    if (presence_ != nullptr) {
      presence_->observe_motion(release_us, detector_->is_ready(), current_state == MotionState::MOTION);
    }
#endif
    request_motion_state_callback_(previous_state, current_state);
    cadence_.after_evaluation();

    const int64_t elapsed_us = esp_timer_get_time() - start_us;
    detection_timing_.record(static_cast<uint32_t>(elapsed_us));

    // Emit live telemetry on each ready evaluation tick. A detector that is not
    // ready clears its metric, so skipping it keeps the last metric in force
    // alongside the held state.
    if (live_telemetry_callback_ && detector_->is_ready()) {
      live_telemetry_event_.post(detector_->get_motion_metric(), detector_->get_threshold());
    }
  }
}

bool CsiPipeline::take_detection_timing(DetectionTimingStats *stats) {
  return detection_timing_.take(stats);
}

void CsiPipeline::capture_packet_callback_(void *context,
                                           const wifi_csi_info_t *data,
                                           const NormalizedCSIPayload &normalized) {
  auto *pipeline = static_cast<CsiPipeline *>(context);
  if (pipeline == nullptr || data == nullptr || !normalized.valid() ||
      normalized.len != HT20_CSI_LEN) {
    return;
  }

  CsiFrameFilterConfig traffic_filter;
  bool traffic_filter_configured = false;
  {
    std::lock_guard<detail::PendingEventLock> lock(pipeline->traffic_filter_lock_);
    traffic_filter = pipeline->traffic_filter_;
    traffic_filter_configured = pipeline->traffic_filter_configured_;
  }
#if CONFIG_ESPECTRE_HT40_PAIRS_2G || CONFIG_ESPECTRE_HT40_PAIRS_5G
  if (pipeline->capture_profile() == CsiCaptureProfile::HT40 &&
      (!traffic_filter_configured || data->rx_ctrl.channel != pipeline->ht40_channel_ ||
       raw_csi_source_v9(*data, traffic_filter.local_mac_addr, pipeline->ht40_ap_bssid_.data()) != 1U)) {
    pipeline->traffic_rejected_packets_total_.fetch_add(1U, std::memory_order_relaxed);
    return;
  }
#endif
  if (traffic_filter_configured) {
    if (!csi_frame_matches_traffic(data, traffic_filter, pipeline->capture_profile(),
                                   static_cast<uint32_t>(esp_timer_get_time()),
                                   csi_station_ack_credit(),
                                   pipeline->traffic_retransmissions_)) {
      pipeline->traffic_rejected_packets_total_.fetch_add(1U, std::memory_order_relaxed);
      return;
    }
  }

  if (pipeline->raw_packet_callback_.load(std::memory_order_acquire) != nullptr) {
    // Never wait in Wi-Fi capture context. Contention means the owner is
    // changing raw sessions; this frame belongs to that transition.
    std::unique_lock<std::mutex> lock(pipeline->raw_packet_lock_, std::try_to_lock);
    if (!lock.owns_lock()) return;
    raw_csi_packet_callback_t raw_callback =
        pipeline->raw_packet_callback_.load(std::memory_order_acquire);
    if (raw_callback == nullptr) return;
    RawCsiPacketView packet;
    packet.csi = normalized.data;
#if CONFIG_ESPECTRE_HT40_PAIRS_2G || CONFIG_ESPECTRE_HT40_PAIRS_5G
    ByteGrid rounded;
    if (normalized.ht40_sums) {
      round_ht40_sums(normalized.ht40_sums, rounded.data());
      packet.csi = rounded.data();
    }
#endif
    packet.csi_len = static_cast<uint16_t>(normalized.len);
    packet.captured_at_us = static_cast<uint64_t>(esp_timer_get_time());
    packet.wifi_rx_ts_us = data->rx_ctrl.timestamp;
    packet.record_flags = RAW_CSI_FLAG_FRESH;
    if (data->first_word_invalid) {
      packet.record_flags |= RAW_CSI_FLAG_FIRST_WORD_INVALID;
    }
    if (data->rx_ctrl.timestamp != 0U) {
      packet.record_flags |= RAW_CSI_FLAG_WIFI_RX_TS_VALID;
    }
    packet.channel = data->rx_ctrl.channel;
    packet.rssi_dbm = data->rx_ctrl.rssi;
    packet.noise_floor_dbm = static_cast<int8_t>(data->rx_ctrl.noise_floor);
    const CsiCaptureProfile profile = pipeline->capture_profile();
    packet.phy_mode = profile == CsiCaptureProfile::VHT20
                          ? RawCsiPhyMode::VHT
                          : (csi_info_is_legacy_lltf(data, profile)
                                 ? RawCsiPhyMode::LEGACY
                                 : RawCsiPhyMode::HT);
    packet.ltf_type = profile == CsiCaptureProfile::VHT20
                          ? RawCsiLtfType::VHT_LTF
                          : (csi_capture_profile_uses_lltf(profile)
                                 ? RawCsiLtfType::LLTF
                                 : RawCsiLtfType::HT_LTF);
    packet.driver_csi = data->buf;
    packet.driver_len = data->len;
    if (HT40_PAIRS_ENABLED && profile == CsiCaptureProfile::HT40) {
      packet.channel_width = RawCsiChannelWidth::MHZ_40;
      packet.driver_metadata = raw_ht40_metadata_v9(*data);
    } else {
      packet.channel_width = RawCsiChannelWidth::MHZ_20;
      const bool doubled = normalized.tag == NormalizedCSIPayloadTag::DOUBLE_HT20 ||
                           normalized.tag == NormalizedCSIPayloadTag::DOUBLE_HT57_TO_64;
      const uint16_t estimate_bytes = doubled ? data->len / 2U : data->len;
      const uint8_t layout = estimate_bytes == LLTF20_CSI_LEN_SHORT ? 4U
                             : estimate_bytes == HT20_CSI_LEN_SHORT ? 3U
                             : normalized.rotated_to_centered ? 2U : 1U;
      const uint8_t source = raw_csi_source_v9(*data, traffic_filter.local_mac_addr,
                                                pipeline->raw_ap_bssid_.data());
      packet.driver_metadata = raw_csi_metadata_v9(*data, packet.phy_mode, layout, source, 1U,
                                                   estimate_bytes, doubled ? 2U : 1U);
    }
#if CONFIG_SOC_WIFI_HE_SUPPORT
    packet.record_flags |= raw_ht_smoothing_flags_v9(packet.phy_mode, packet.channel_width,
                                                     packet.driver_metadata);
#else
    if (packet.phy_mode == RawCsiPhyMode::HT) {
      packet.record_flags |= raw_ht_smoothing_flags_v9(csi_rx_ht_smoothing_recommended(data->rx_ctrl));
    }
#endif
    (void) raw_callback(pipeline->raw_packet_context_, packet);
    return;
  }

  PendingCsiFrame frame;
  frame.rx_ctrl = data->rx_ctrl;
  frame.callback_time_us =
      static_cast<uint32_t>(static_cast<uint64_t>(esp_timer_get_time()));
  frame.len = static_cast<uint16_t>(normalized.len);
  frame.reset_detector_before_consume = normalized.reset_detector_before_consume;
#if CONFIG_ESPECTRE_HT40_PAIRS_2G || CONFIG_ESPECTRE_HT40_PAIRS_5G
  // V9 validates one non-STBC estimate using HT-SIG or the classic RX fields.
  // Raw capture returns above and always sees the uncorrected projection and bytes.
  frame.has_ht40_smoothing_flag = normalized.tag == NormalizedCSIPayloadTag::HT40_PAIRS &&
                                  raw_ht40_metadata_v9(*data).stbc == 1U;
  if (normalized.ht40_sums) {
    auto &sums = frame.csi.emplace<SumGrid>();
    std::copy_n(normalized.ht40_sums, sums.size(), sums.begin());
  } else
#endif
  {
#if CONFIG_ESPECTRE_HT40_PAIRS_2G || CONFIG_ESPECTRE_HT40_PAIRS_5G
    auto &bytes = std::get<ByteGrid>(frame.csi);
#else
    auto &bytes = frame.csi;
#endif
    std::copy_n(normalized.data, normalized.len, bytes.begin());
    (void) prepare_ht20_detector_input(
        bytes.data(), frame.len,
        csi_capture_profile_uses_lltf(pipeline->capture_profile()),
        data->first_word_invalid,
        normalized.rotated_to_centered ? Ht20BinLayout::CLASSIC : Ht20BinLayout::CENTERED);
  }
  if (!pipeline->pending_frames_.post(frame)) {
    pipeline->pending_frame_drops_.fetch_add(1U, std::memory_order_relaxed);
  }
}

void CsiPipeline::capture_channel_change_callback_(void *context,
                                                   uint8_t previous_channel,
                                                   uint8_t current_channel) {
  auto *pipeline = static_cast<CsiPipeline *>(context);
  if (pipeline != nullptr && pipeline->channel_change_callback_) {
    pipeline->channel_change_callback_(previous_channel, current_channel);
  }
}

void CsiPipeline::configure_presence_() {
#if ESPECTRE_RUNTIME_HAS_PRESENCE
  if (!presence_) return;
  const auto profile = capture_profile();
  // The HT40 projection changes the grid, not the physical band.
  bool c5_5g = profile == CsiCaptureProfile::VHT20;
  bool c5_2g = profile == CsiCaptureProfile::HT20;
#if CONFIG_ESPECTRE_HT40_PAIRS_2G || CONFIG_ESPECTRE_HT40_PAIRS_5G
  if (profile == CsiCaptureProfile::HT40) {
    c5_5g = ht40_channel_ > 14U;
    c5_2g = !c5_5g;
  }
#endif
  presence_->set_shared_breathing(c5_2g || c5_5g);
  if (c5_2g) {
    presence_->set_c5_ht20(true);
  } else {
    // LLTF on the same channel must keep the default entry policy.
    presence_->set_c5_vht20(c5_5g);
  }
  presence_->set_deferred(loop_budget_ != nullptr);
#endif
}

esp_err_t CsiPipeline::enable(csi_processed_callback_t packet_callback,
                              CsiCaptureProfile profile) {
  if (enabled_) {
    return ESP_OK;
  }
  
#if CONFIG_ESPECTRE_HT40_PAIRS_2G || CONFIG_ESPECTRE_HT40_PAIRS_5G
  if (profile == CsiCaptureProfile::HT40) {
    wifi_ap_record_t ap{};
    wifi_phy_mode_t mode{};
    if (esp_wifi_sta_get_ap_info(&ap) != ESP_OK || !ht40_pairs_on_channel(ap.primary) ||
        esp_wifi_sta_get_negotiated_phymode(&mode) != ESP_OK || mode != WIFI_PHY_MODE_HT40) {
      ESPECTRE_LOGW(TAG, "HT40 pairs require a negotiated HT40 association on an enabled band");
      return ESP_ERR_NOT_SUPPORTED;
    }
    std::copy_n(ap.bssid, ht40_ap_bssid_.size(), ht40_ap_bssid_.begin());
    ht40_channel_ = ap.primary;
    ESPECTRE_LOGI(TAG, "HT40 pairs on channel %u, 56 tones", static_cast<unsigned>(ap.primary));
  }
#endif
  packet_callback_ = packet_callback;
  capture_service_.set_packet_callback(&CsiPipeline::capture_packet_callback_, this);

  esp_err_t err = capture_service_.enable(profile);
  if (err == ESP_OK) {
    configure_presence_();
    enabled_ = true;
    last_heartbeat_ms_ = 0U;
    has_detector_input_ = false;
    packets_processed_.store(0U, std::memory_order_relaxed);
  }
  return err;
}

esp_err_t CsiPipeline::reconfigure_capture(CsiCaptureProfile profile) {
  if (!enabled_) return ESP_ERR_INVALID_STATE;
  if (capture_profile() == profile) return ESP_OK;
  const CsiCaptureProfile previous_profile = capture_profile();
  const auto callback = packet_callback_;
  const esp_err_t disable_err = disable();
  if (disable_err != ESP_OK) return disable_err;
  const esp_err_t err = enable(callback, profile);
  if (err != ESP_OK) {
    const esp_err_t restore_err = enable(callback, previous_profile);
    if (restore_err != ESP_OK) {
      ESPECTRE_LOGE(TAG, "Failed to restore CSI profile: %s", esp_err_to_name(restore_err));
    }
  }
  return err;
}

esp_err_t CsiPipeline::disable() {
  if (!enabled_) {
    return ESP_OK;
  }
  
  esp_err_t err = capture_service_.disable();
  if (err != ESP_OK && capture_service_.is_enabled()) {
    return err;
  }
  
  enabled_ = false;
  stop_raw_capture();
  packet_callback_ = nullptr;
  capture_service_.set_packet_callback(nullptr, nullptr);
  motion_state_event_.clear();
  packets_processed_.store(0U, std::memory_order_relaxed);
  last_heartbeat_ms_ = 0U;
  has_detector_input_ = false;
  last_rssi_dbm_ = INT8_MIN;
  last_channel_ = 0U;
  cadence_.reset();
  sampler_.reset();
  pending_candidate_valid_ = false;
  reset_motion_state_filter_();
  return err;
}

}  // namespace espectre

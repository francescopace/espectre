/*
 * ESPectre - ESP-IDF Direct HTTP Service
 *
 * Bounded local HTTP, SSE, and binary streaming transport.
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#pragma once

#include <array>
#include <atomic>
#include <deque>
#include <list>
#include <memory>
#include <string>
#include <vector>

#include <esp_err.h>
#include <freertos/FreeRTOS.h>
#include <freertos/semphr.h>
#include <freertos/task.h>

#include "core/csi_types.h"
#include "runtime/direct_http_service.h"
#include "runtime/pending_event.h"
#include "runtime/sensing_loop_budget.h"

// HTTP request details are private to the implementation. Keep the services
// facade usable without the HTTP server component when Direct is disabled.
struct httpd_req;

namespace espectre {

/**
 * IDirectHttpService over the ESP-IDF HTTP server.
 *
 * Serves the versioned API, the event stream, and raw collection on
 * `DirectHttpServiceConfig::port`. Server and worker tasks only queue work;
 * callbacks run from loop() on the owner task. Raw buffers are allocated
 * while a raw session is open.
 */
class EspIdfDirectHttpService final : public IDirectHttpService {
 public:
  EspIdfDirectHttpService();
  ~EspIdfDirectHttpService() override;

  /** Share the owner task's sensing budget for diagnostics reads. Set before setup and keep alive through shutdown. */
  void set_loop_budget(SensingLoopBudget &budget) { loop_budget_ = &budget; }

  bool setup(const DirectHttpServiceConfig &config,
             RequestHandler request_handler,
             ClientCountCallback client_count_callback) override;
  bool setup_deferred(const DirectHttpServiceConfig &config,
                      DeferredRequestHandler request_handler,
                      ClientCountCallback client_count_callback) override;
  bool complete_deferred_response(uint64_t request_token, std::string response) override;
  void loop() override;
  void shutdown() override;
  bool running() const override;
  size_t event_client_count() const override;
  bool publish_event(const std::string &event_name,
                     const std::string &data_json,
                     bool replaceable_telemetry) override;
  DirectHttpServiceDiagnostics diagnostics() const override;
  void set_raw_session_requested_callback(RawSessionRequestedCallback callback) override;
  bool start_raw_session(const RawCsiSessionConfig &config,
                         RawSessionStoppedCallback stopped_callback) override;
  bool stop_raw_session(RawCsiStopReason reason) override;
  bool offer_raw_packet(const RawCsiPacketView &packet) override;
  RawCsiSessionDiagnostics raw_diagnostics() const override;

 private:
  SensingLoopBudget *loop_budget_{nullptr};
  struct OutboundEvent {
    std::string payload;
    std::string event_name;
    bool replaceable_telemetry{false};
  };

  struct EventClient {
    httpd_req *request{nullptr};
    int fd{-1};
    uint8_t consecutive_send_failures{0U};
    uint64_t last_send_us{0U};
    std::deque<OutboundEvent> outbound;
  };

  struct PendingRequest {
    uint64_t token{0U};
    httpd_req *request{nullptr};
    DirectRequest direct;
    std::string origin;
  };

  struct CompletedResponse {
    PendingRequest request;
    std::string response;
    ResponseSentCallback response_sent_callback;
  };

  struct ResponseCompletion {
    ResponseSentCallback callback;
    bool sent{false};
  };

  static_assert(HT20_CSI_LEN_DOUBLE <= RAW_CSI_MAX_PAYLOAD_BYTES);

  struct RawSampleSlot {
    RawCsiPacketView metadata{};
    uint64_t stream_sequence{0U};
  };

  struct RawSessionState {
    RawCsiSessionConfig config{};
    RawSessionStoppedCallback stopped_callback{};
    httpd_req *request{nullptr};
    int fd{-1};
#if CONFIG_ESPECTRE_RAW_USB_SERIAL_JTAG
    bool usb{false};
#endif
    bool binary_bound{false};
    uint64_t generation{0U};
    uint64_t opened_at_us{0U};
    uint64_t last_send_us{0U};
    uint64_t stream_sequence{0U};
    std::string origin;
  };

  struct PendingRawOpen {
    uint8_t record_version{RAW_CSI_RECORD_VERSION_V8};
#if CONFIG_ESPECTRE_RAW_USB_SERIAL_JTAG
    bool usb{false};
#endif
    httpd_req *request{nullptr};
    std::string origin;
    // Only the owner task records the callback result. Keep it until the
    // request can be bound or rejected under the service mutex.
    enum class Result : uint8_t { PENDING, STARTED, REJECTED } result{Result::PENDING};
    std::string message;
  };

  static esp_err_t request_uri_handler_(httpd_req *request);
  static esp_err_t options_handler_(httpd_req *request);
  static esp_err_t open_session_(void *server, int socket);
  static void worker_entry_(void *context);
  static void raw_worker_entry_(void *context);

  esp_err_t handle_request_(httpd_req *request);
  esp_err_t handle_upload_(httpd_req *request, const std::string &origin);
  esp_err_t handle_events_(httpd_req *request);
  esp_err_t handle_raw_(httpd_req *request);
  esp_err_t handle_options_(httpd_req *request);
  bool validate_origin_(httpd_req *request, std::string *origin);
  void set_response_headers_(httpd_req *request, const std::string &origin) const;
  esp_err_t send_error_(httpd_req *request,
                        const char *status,
                        const char *message,
                        const std::string &origin) const;
  bool read_header_(httpd_req *request, const char *name, std::string *value) const;
  bool request_allowed_locked_(uint64_t now_us);
  bool mutation_allowed_locked_(const std::string &method, uint64_t now_us);
  size_t deferred_count_() const;
  bool flush_deferred_locked_();
  bool enqueue_event_locked_(EventClient *client, OutboundEvent event);
  void enqueue_completed_response_locked_(PendingRequest request,
                                          std::string response,
                                          ResponseSentCallback response_sent_callback = {});
  bool enqueue_completed_response_(PendingRequest request,
                                   std::string response,
                                   ResponseSentCallback response_sent_callback = {});
  static void release_request_(PendingRequest request);
  bool finish_request_(PendingRequest request, const std::string &response);
  void service_event_streams_();
  bool service_raw_stream_();
  static int send_raw_bytes_(void *server, int fd, const char *bytes, size_t length, int flags);
  void dispatch_pending_callbacks_();
  void shutdown_(bool dispatch_callbacks);
  void worker_loop_();
  void reset_raw_session_locked_();
  void notify_client_count_(size_t count);
  void notify_worker_();
  void notify_raw_worker_();
  void request_raw_worker_stop_();
  void close_failed_raw_request_();
  bool lock_() const;
  void unlock_() const;

  mutable SemaphoreHandle_t mutex_{nullptr};
  SemaphoreHandle_t raw_send_mutex_{nullptr};
  void *server_{nullptr};
  DirectHttpServiceConfig config_{};
  RequestHandler request_handler_{};
  DeferredRequestHandler deferred_request_handler_{};
  ClientCountCallback client_count_callback_{};
  PendingEvent<size_t> pending_client_count_event_{};
  std::vector<EventClient> event_clients_;
  // Only the opening handler releases its slot, even on lock timeout or shutdown.
  std::atomic<size_t> pending_event_connections_{0U};
  std::deque<PendingRequest> inbound_;
  // Keep the response in its original slot until the service mutex is available.
  // Only swap strings and splice existing nodes under this short critical section.
  mutable detail::PendingEventLock deferred_lock_{};
  std::list<CompletedResponse> deferred_;
  std::deque<CompletedResponse> completed_;
  std::deque<ResponseCompletion> response_completions_;
  DirectHttpServiceDiagnostics diagnostics_{};
  uint64_t next_request_token_{1U};
  uint64_t request_window_started_us_{0U};
  uint16_t request_count_{0U};
  uint64_t mutation_window_started_us_{0U};
  uint16_t mutation_count_{0U};
  uint64_t next_raw_session_generation_{1U};
  std::atomic<bool> stopping_{true};
  std::atomic<bool> worker_running_{false};
  std::atomic<TaskHandle_t> worker_task_{nullptr};
  std::atomic<uint32_t> worker_notifications_active_{0U};
  std::atomic<bool> raw_worker_running_{false};
  [[maybe_unused]] std::atomic<TaskHandle_t> raw_worker_task_{nullptr};
  std::atomic<uint32_t> raw_worker_notifications_active_{0U};

  std::atomic<bool> raw_session_active_{false};
  std::atomic<uint32_t> raw_producer_active_{0U};
  struct RawBuffers {
    explicit RawBuffers(uint8_t version);
    const uint8_t record_version;
    const size_t slot_bytes;
    const size_t header_bytes;
    // Contiguous queue payloads and batch workspace, sized once per session.
    // Neither the producer nor the worker allocates storage per packet.
    std::unique_ptr<uint8_t[]> storage;
    uint8_t *send{nullptr};
#if CONFIG_ESPECTRE_RAW_USB_SERIAL_JTAG
    bool owns_usb_driver{false};
    int64_t next_control_probe_us{0};
#endif
    std::array<RawSampleSlot, ESPECTRE_RAW_CSI_QUEUE_DEPTH> samples{};
  };
  std::unique_ptr<RawBuffers> raw_buffers_;
  std::atomic<uint64_t> raw_sample_head_{0U};
  std::atomic<uint64_t> raw_sample_tail_{0U};
  std::atomic<uint64_t> raw_offer_sequence_{0U};
  // The sender owns these fields under raw_send_mutex_. The frontend can
  // shorten an in-flight write's deadline without acquiring that mutex.
  struct RawWriteState {
    std::atomic<int64_t> stop_deadline_us{INT64_MAX};
    int64_t batch_deadline_us{INT64_MAX};
    int socket_flags{-1};
    bool cancelled{false};
    bool failed{false};
  } raw_write_;
  std::atomic<httpd_req *> failed_raw_request_{nullptr};
  RawSessionState raw_session_{};
  PendingRawOpen pending_raw_open_{};
  RawSessionRequestedCallback raw_session_requested_callback_{};
  RawSessionStoppedCallback pending_raw_stopped_callback_{};
  RawCsiStopReason pending_raw_stop_reason_{RawCsiStopReason::INTERNAL_ERROR};
  std::atomic<uint64_t> raw_drop_total_{0U};
  std::atomic<uint64_t> raw_send_backpressure_total_{0U};
  std::atomic<uint64_t> raw_fresh_record_total_{0U};
};

}  // namespace espectre

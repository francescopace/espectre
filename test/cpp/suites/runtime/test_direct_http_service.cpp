/*
 * ESPectre - ESP-IDF Direct HTTP Service Tests
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#include "test_harness.h"
#include <fcntl.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <thread>

#include <cerrno>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <string>
#include <new>

#include "direct_http_service_esp_idf.h"
#include "esp_http_server.h"
#include "esp_timer.h"
#include "espectre_protocol.h"

#if CONFIG_ESPECTRE_RAW_USB_SERIAL_JTAG
#include "driver/usb_serial_jtag.h"

namespace {
bool raw_usb_installed = false;
std::string raw_usb_bytes;
}

bool usb_serial_jtag_is_driver_installed() { return raw_usb_installed; }

esp_err_t usb_serial_jtag_driver_install(usb_serial_jtag_driver_config_t *) {
  raw_usb_installed = true;
  raw_usb_bytes.clear();
  return ESP_OK;
}

esp_err_t usb_serial_jtag_driver_uninstall() {
  raw_usb_installed = false;
  return ESP_OK;
}

esp_err_t usb_serial_jtag_wait_tx_done(uint32_t) { return ESP_OK; }

int usb_serial_jtag_write_bytes(const void *data, size_t size, TickType_t) {
  if (!raw_usb_installed) return -1;
  raw_usb_bytes.append(static_cast<const char *>(data), size);
  return static_cast<int>(size);
}
#endif

namespace {
bool reject_nothrow_allocation = false;
bool count_allocations = false;
size_t allocation_count = 0U;
}

void* operator new(std::size_t size) {
  if (count_allocations) ++allocation_count;
  if (void *memory = std::malloc(size > 0U ? size : 1U)) return memory;
  throw std::bad_alloc();
}

void operator delete(void *memory) noexcept { std::free(memory); }
void operator delete(void *memory, std::size_t) noexcept { std::free(memory); }

void* operator new(std::size_t size, const std::nothrow_t&) noexcept {
  if (reject_nothrow_allocation) return nullptr;
  try {
    return ::operator new(size);
  } catch (...) {
    return nullptr;
  }
}

using namespace espectre;

namespace {

DirectHttpServiceConfig config() {
  DirectHttpServiceConfig value = DirectHttpServiceConfig::for_first_party_portals();
  value.max_event_clients = 2U;
  value.max_pending_requests = 2U;
  value.outbound_queue_depth = 2U;
  value.max_requests_per_second = 20U;
  value.max_mutations_per_minute = 2U;
  value.allow_http_loopback_origins = true;
  return value;
}

httpd_req_t request_for(size_t registered_index, int fd = 7) {
  httpd_req_t request{};
  request.user_ctx = g_httpd_mock.registered_uris[0].user_ctx;
  request.fd = fd;
  request.method = registered_index == 0U ? HTTP_PATCH
                   : registered_index == 3U ? HTTP_OPTIONS
                                            : HTTP_GET;
  request.uri = registered_index == 1U ? ESPECTRE_DIRECT_HTTP_EVENTS_ENDPOINT
                : registered_index == 2U ? ESPECTRE_RAW_CSI_ENDPOINT
                                         : "/espectre/v1/sensing";
  request.content_len = g_httpd_mock.incoming_length;
  return request;
}

httpd_req_t request_for_route(httpd_method_t method, const char *uri, int fd = 7) {
  httpd_req_t request{};
  request.user_ctx = g_httpd_mock.registered_uris[0].user_ctx;
  request.fd = fd;
  request.method = method;
  request.uri = uri;
  request.content_len = g_httpd_mock.incoming_length;
  return request;
}

esp_err_t dispatch_request(httpd_req_t *request) {
  for (int index = 0; index < g_httpd_mock.register_calls; ++index) {
    if (g_httpd_mock.registered_uris[index].method == request->method) {
      return g_httpd_mock.registered_uris[index].handler(request);
    }
  }
  return ESP_ERR_NOT_FOUND;
}

void prepare_json(const char *payload, const char *origin = "https://espectre.dev") {
  httpd_mock_set_incoming(payload);
  httpd_mock_set_header("Origin", origin);
  httpd_mock_set_header("Content-Type", "application/json; charset=utf-8");
}

std::string sent_payload(int index) {
  return std::string(reinterpret_cast<const char *>(g_httpd_mock.sent_payloads[index]),
                     g_httpd_mock.sent_lengths[index]);
}

std::string command_result(const DirectRequest &request, const std::string &data_json = "{}") {
  EspectreDeviceConfig device;
  EspectreCommand command;
  command.command_id = request.command_id;
  command.command = request.command;
  return espectre_command_result_payload(device, command, true, "ok", "completed", data_json);
}

void accept_raw_open(EspIdfDirectHttpService *service,
                     RawCsiSessionConfig session,
                     IDirectHttpService::RawSessionStoppedCallback stopped_callback = {}) {
  service->set_raw_session_requested_callback(
      [service, session, stopped_callback = std::move(stopped_callback)](std::string *) mutable {
        return service->start_raw_session(session, std::move(stopped_callback));
      });
}

void test_binary_upload_checks_origin_target_framing_and_rate_before_streaming() {
  httpd_mock_reset();
  EspIdfDirectHttpService service;
  auto cfg = config();
  cfg.device_id = 0x1234U;
  cfg.upload_path = "/espectre/v1/ota/image";
  const std::string digest(64U, 'b');
  std::string image(6000U, 'x');
  image[10] = '\0';
  unsigned calls = 0;
  using Result = DirectHttpServiceConfig::UploadResult;
  cfg.upload_handler = [&](size_t length, const std::string &hash, const auto &read, std::string &error) {
    ++calls;
    if (calls == 1) return Result::BUSY;
    if (length != image.size() || hash != digest) return Result::REJECTED;
    std::string received;
    while (received.size() < length) {
      char chunk[99];
      int n = read(chunk, sizeof(chunk));
      if (n <= 0) {
        error = "interrupted";
        return Result::REJECTED;
      }
      received.append(chunk, n);
    }
    return received == image ? Result::ACCEPTED : Result::REJECTED;
  };
  TEST_ASSERT_TRUE(service.setup(cfg, [](const DirectRequest &) { return std::string("{}"); }, {}));
  TEST_ASSERT_TRUE(g_httpd_mock.last_config.stack_size >= 8192U);
  httpd_mock_set_incoming_bytes(image.data(), image.size());
  auto send = [&](const char *expected, const char *path = "/espectre/v1/ota/image") {
    auto request = request_for_route(HTTP_PUT, path);
    const auto result = dispatch_request(&request);
    TEST_ASSERT_EQUAL_STRING(expected, g_httpd_mock.response_status);
    TEST_ASSERT_EQUAL(expected[0] == '2' ? ESP_OK : ESP_FAIL, result);
    TEST_ASSERT_EQUAL(expected[0] == '2' ? image.size() : 0U, request.receive_offset);
  };
  send("403 Forbidden");
  httpd_mock_set_header("Origin", "https://espectre.dev");
  send("415 Unsupported Media Type");
  httpd_mock_set_header("Content-Type", "application/octet-stream");
  send("409 Conflict");
  httpd_mock_set_header("X-ESPectre-Device-ID", "0000000000001234");
  httpd_mock_set_header("X-ESPectre-SHA256", std::string(64U, 'z').c_str());
  send("400 Bad Request");
  httpd_mock_set_header("X-ESPectre-SHA256", digest.c_str());
  httpd_mock_set_header("Transfer-Encoding", "chunked");
  send("400 Bad Request");
  httpd_mock_set_header("Transfer-Encoding", "");
  send("415 Unsupported Media Type", "/espectre/v1/ota/image?force=true");
  TEST_ASSERT_EQUAL(0, calls);
  send("409 Conflict");
  send("202 Accepted");
  send("429 Too Many Requests");
  TEST_ASSERT_EQUAL(2, calls);
  TEST_ASSERT_EQUAL(1, service.diagnostics().rate_limited_requests);
}

void test_binary_upload_rejects_pending_raw_open_and_incomplete_body() {
  httpd_mock_reset();
  EspIdfDirectHttpService service;
  auto cfg = config();
  cfg.device_id = 1U;
  cfg.upload_path = "/espectre/v1/ota/image";
  unsigned calls = 0;
  cfg.upload_handler = [&](size_t, const std::string &, const auto &read, std::string &) {
    ++calls;
    char data[5];
    read(data, sizeof(data));
    return DirectHttpServiceConfig::UploadResult::ACCEPTED;
  };
  TEST_ASSERT_TRUE(service.setup(cfg, [](const DirectRequest &) { return std::string("{}"); }, {}));
  httpd_mock_set_header("Origin", "https://espectre.dev");
  httpd_mock_set_header("Content-Type", "application/octet-stream");
  httpd_mock_set_header("X-ESPectre-Device-ID", "0000000000000001");
  httpd_mock_set_header("X-ESPectre-SHA256", std::string(64U, 'a').c_str());
  httpd_mock_set_incoming("bytes");
  auto put = request_for_route(HTTP_PUT, cfg.upload_path.c_str());
  put.content_len++;
  TEST_ASSERT_EQUAL(ESP_FAIL, dispatch_request(&put));
  TEST_ASSERT_EQUAL_STRING("400 Bad Request", g_httpd_mock.response_status);
  httpd_mock_set_incoming("");
  accept_raw_open(&service, RawCsiSessionConfig{});
  auto raw = request_for(2U);
  TEST_ASSERT_EQUAL(ESP_OK, dispatch_request(&raw));
  httpd_mock_set_incoming("bytes");
  put = request_for_route(HTTP_PUT, cfg.upload_path.c_str());
  TEST_ASSERT_EQUAL(ESP_FAIL, dispatch_request(&put));
  TEST_ASSERT_EQUAL_STRING("409 Conflict", g_httpd_mock.response_status);
  TEST_ASSERT_EQUAL(1, calls);
}

void test_idle_loop_does_not_allocate() {
  httpd_mock_reset();
  EspIdfDirectHttpService service;
  TEST_ASSERT_TRUE(service.setup(config(), [](const DirectRequest &) { return std::string("{}"); }, {}));
  allocation_count = 0U;
  count_allocations = true;
  for (size_t iteration = 0U; iteration < 100U; ++iteration) service.loop();
  count_allocations = false;
  TEST_ASSERT_EQUAL(0U, allocation_count);
}

void test_raw_storage_failure_and_repeated_sessions_preserve_capacity() {
  httpd_mock_reset();
  // Raw packet storage must not be embedded in the always-present service.
  TEST_ASSERT_TRUE(sizeof(EspIdfDirectHttpService) < 4096U);
  EspIdfDirectHttpService service;
  TEST_ASSERT_TRUE(service.setup(config(), [](const DirectRequest &) { return std::string("{}"); }, {}));
  RawCsiSessionConfig session;
  session.session_id[0] = 1U;
  reject_nothrow_allocation = true;
  const bool started_without_storage = service.start_raw_session(session, {});
  reject_nothrow_allocation = false;
  TEST_ASSERT_FALSE(started_without_storage);
  TEST_ASSERT_FALSE(service.raw_diagnostics().active);
  int8_t payload[2]{};
  RawCsiPacketView packet;
  packet.csi = payload;
  packet.csi_len = sizeof(payload);
  size_t capacity = 0U;
  for (uint8_t cycle = 0U; cycle < 3U; ++cycle) {
    TEST_ASSERT_TRUE(service.start_raw_session(session, {}));
    size_t accepted = 0U;
    while (accepted < 100U && service.offer_raw_packet(packet)) ++accepted;
    TEST_ASSERT_TRUE(accepted > 0U && accepted < 100U);
    if (cycle == 0U) capacity = accepted;
    TEST_ASSERT_EQUAL(capacity, accepted);
    TEST_ASSERT_TRUE(service.stop_raw_session(RawCsiStopReason::REQUESTED));
    TEST_ASSERT_FALSE(service.offer_raw_packet(packet));
    TEST_ASSERT_EQUAL(capacity + 1U, service.raw_diagnostics().raw_drop_total);
    service.loop();
  }
}

void test_setup_registers_http_post_sse_raw_and_preflight() {
  httpd_mock_reset();
  EspIdfDirectHttpService service;
  DirectHttpServiceConfig invalid;
  TEST_ASSERT_FALSE(service.setup(invalid, [](const auto &) { return std::string{"{}"}; }, {}));
  DirectHttpServiceConfig zero_request_budget = config();
  zero_request_budget.max_requests_per_second = 0U;
  TEST_ASSERT_FALSE(service.setup(
      zero_request_budget, [](const auto &) { return std::string{"{}"}; }, {}));
  TEST_ASSERT_TRUE(service.setup(config(), [](const auto &) { return std::string{"{}"}; }, {}));
  TEST_ASSERT_TRUE(service.running());
  TEST_ASSERT_EQUAL(6, g_httpd_mock.register_calls);
  TEST_ASSERT_EQUAL_STRING("/espectre/v1/*",
                           g_httpd_mock.registered_uris[0].uri);
  TEST_ASSERT_EQUAL(HTTP_GET, g_httpd_mock.registered_uris[0].method);
  TEST_ASSERT_EQUAL_STRING("/espectre/v1/*",
                           g_httpd_mock.registered_uris[1].uri);
  TEST_ASSERT_EQUAL(HTTP_POST, g_httpd_mock.registered_uris[1].method);
  TEST_ASSERT_EQUAL(HTTP_PUT, g_httpd_mock.registered_uris[2].method);
  TEST_ASSERT_EQUAL(HTTP_DELETE, g_httpd_mock.registered_uris[3].method);
  TEST_ASSERT_EQUAL(HTTP_PATCH, g_httpd_mock.registered_uris[4].method);
  TEST_ASSERT_EQUAL(HTTP_OPTIONS, g_httpd_mock.registered_uris[5].method);
  TEST_ASSERT_EQUAL(7U, g_httpd_mock.last_config.max_open_sockets);
  TEST_ASSERT_EQUAL(8U, g_httpd_mock.last_config.max_uri_handlers);
  TEST_ASSERT_EQUAL(ESPECTRE_DIRECT_HTTP_PORT, g_httpd_mock.last_config.server_port);
  TEST_ASSERT_EQUAL(1U, g_httpd_mock.last_config.task_priority);
  TEST_ASSERT_EQUAL(5U, g_httpd_mock.last_config.recv_wait_timeout);
  TEST_ASSERT_EQUAL(1U, g_httpd_mock.last_config.send_wait_timeout);
  TEST_ASSERT_TRUE(g_httpd_mock.last_config.open_fn != nullptr);
  TEST_ASSERT_EQUAL(ESP_FAIL, g_httpd_mock.last_config.open_fn(nullptr, -1));
  service.shutdown();
  TEST_ASSERT_EQUAL(1, g_httpd_mock.stop_calls);
}

void test_setup_failure_releases_server_and_allows_retry() {
  httpd_mock_reset();
  EspIdfDirectHttpService service;
  const auto handler = [](const DirectRequest &) { return std::string("{}"); };
  g_httpd_mock.start_result = ESP_FAIL;
  TEST_ASSERT_FALSE(service.setup(config(), handler, {}));
  TEST_ASSERT_FALSE(service.running());
  TEST_ASSERT_EQUAL(0, g_httpd_mock.stop_calls);
  g_httpd_mock.start_result = ESP_OK;
  g_httpd_mock.register_result = ESP_FAIL;
  TEST_ASSERT_FALSE(service.setup(config(), handler, {}));
  TEST_ASSERT_FALSE(service.running());
  TEST_ASSERT_EQUAL(1, g_httpd_mock.stop_calls);
  g_httpd_mock.register_result = ESP_OK;
  TEST_ASSERT_TRUE(service.setup(config(), handler, {}));
  TEST_ASSERT_TRUE(service.running());
  service.shutdown();
  TEST_ASSERT_EQUAL(2, g_httpd_mock.stop_calls);
}

void test_empty_and_oversized_application_responses_return_bounded_command_errors() {
  for (size_t size : {size_t{0}, ESPECTRE_DIRECT_MAX_RESPONSE_SIZE + 1U}) {
    httpd_mock_reset();
    EspIdfDirectHttpService service;
    TEST_ASSERT_TRUE(service.setup(config(), [size](const DirectRequest &) {
      return std::string(size, 'x');
    }, {}));
    prepare_json("{\"enabled\":true}");
    httpd_req_t request = request_for(0U);
    TEST_ASSERT_EQUAL(ESP_OK, dispatch_request(&request));
    service.loop();
    const std::string payload = sent_payload(g_httpd_mock.send_calls - 1);
    TEST_ASSERT_TRUE(payload.size() <= ESPECTRE_DIRECT_MAX_RESPONSE_SIZE);
    TEST_ASSERT_TRUE(payload.find("\"accepted\":false") != std::string::npos);
    TEST_ASSERT_TRUE(payload.find("\"code\":\"internal_error\"") != std::string::npos);
    TEST_ASSERT_EQUAL(1, g_httpd_mock.async_complete_calls);
    service.shutdown();
  }
}

void test_incomplete_request_never_reaches_application_handler() {
  httpd_mock_reset();
  EspIdfDirectHttpService service;
  int requests = 0;
  TEST_ASSERT_TRUE(service.setup(config(), [&](const DirectRequest &) {
    requests++;
    return std::string("{}");
  }, {}));
  prepare_json("{\"enabled\":true}");
  g_httpd_mock.receive_result = ESP_FAIL;
  httpd_req_t request = request_for(0U);
  TEST_ASSERT_EQUAL(ESP_FAIL, dispatch_request(&request));
  TEST_ASSERT_EQUAL_STRING(HTTPD_400_BAD_REQUEST, g_httpd_mock.response_status);
  service.loop();
  TEST_ASSERT_EQUAL(0, requests);
  TEST_ASSERT_EQUAL(0, g_httpd_mock.async_begin_calls);
  service.shutdown();
}

void test_sse_initial_send_failure_releases_the_client_slot() {
  httpd_mock_reset();
  EspIdfDirectHttpService service;
  auto limited = config();
  limited.max_event_clients = 1U;
  TEST_ASSERT_TRUE(service.setup(limited, [](const DirectRequest &) { return std::string("{}"); }, {}));
  prepare_json("");
  g_httpd_mock.send_result = ESP_FAIL;
  httpd_req_t failed = request_for(1U);
  TEST_ASSERT_EQUAL(ESP_FAIL, dispatch_request(&failed));
  TEST_ASSERT_EQUAL(1U, service.diagnostics().send_failures);
  TEST_ASSERT_EQUAL(1U, service.diagnostics().rejected_connections);
  TEST_ASSERT_EQUAL(1, g_httpd_mock.async_complete_calls);
  g_httpd_mock.send_result = ESP_OK;
  httpd_req_t retry = request_for(1U);
  TEST_ASSERT_EQUAL(ESP_OK, dispatch_request(&retry));
  TEST_ASSERT_EQUAL(1U, service.diagnostics().accepted_connections);
  service.shutdown();
}

void test_sse_open_lock_timeouts_release_all_pending_slots() {
  enum class Phase { BEGIN_FAILURE, AFTER_BEGIN, SEND_FAILURE, AFTER_SEND };
  for (auto phase : {Phase::BEGIN_FAILURE, Phase::AFTER_BEGIN, Phase::SEND_FAILURE, Phase::AFTER_SEND}) {
    httpd_mock_reset();
    EspIdfDirectHttpService service;
    TEST_ASSERT_TRUE(service.setup(config(), [](const auto &) { return std::string("{}"); }, {}));
    httpd_mock_set_header("Origin", "https://espectre.dev");
    auto fail_lock = [](void *) { g_freertos_fail_next_take = true; };
    if (phase == Phase::BEGIN_FAILURE || phase == Phase::AFTER_BEGIN) {
      g_httpd_mock.async_begin_callback = fail_lock;
      if (phase == Phase::BEGIN_FAILURE) g_httpd_mock.async_begin_result = ESP_FAIL;
    } else {
      g_httpd_mock.before_chunk = fail_lock;
      if (phase == Phase::SEND_FAILURE) g_httpd_mock.send_result = ESP_FAIL;
    }
    for (int fd : {11, 12}) {
      httpd_req_t failed = request_for(1U, fd);
      TEST_ASSERT_EQUAL(ESP_FAIL, dispatch_request(&failed));
    }
    TEST_ASSERT_EQUAL(phase == Phase::BEGIN_FAILURE ? 0 : 2, g_httpd_mock.async_complete_calls);
    TEST_ASSERT_EQUAL(0U, service.event_client_count());

    g_httpd_mock.async_begin_callback = nullptr;
    g_httpd_mock.before_chunk = nullptr;
    g_httpd_mock.async_begin_result = ESP_OK;
    g_httpd_mock.send_result = ESP_OK;
    for (int fd : {13, 14}) {
      httpd_req_t retry = request_for(1U, fd);
      TEST_ASSERT_EQUAL(ESP_OK, dispatch_request(&retry));
    }
    TEST_ASSERT_EQUAL(2U, service.event_client_count());
    httpd_req_t extra = request_for(1U, 15);
    TEST_ASSERT_EQUAL(ESP_FAIL, dispatch_request(&extra));
    TEST_ASSERT_EQUAL_STRING(HTTPD_503_SERVICE_UNAVAILABLE, g_httpd_mock.response_status);
    service.shutdown();
  }
}

void test_destructor_does_not_dispatch_application_callbacks() {
  httpd_mock_reset();
  size_t client_count_callbacks = 0U;
  size_t raw_stop_callbacks = 0U;
  {
    EspIdfDirectHttpService service;
    TEST_ASSERT_TRUE(service.setup(
        config(),
        [](const auto &) { return std::string{"{}"}; },
        [&client_count_callbacks](size_t) { ++client_count_callbacks; }));
    RawCsiSessionConfig session{};
    session.session_id[0] = 1U;
    TEST_ASSERT_TRUE(service.start_raw_session(
        session, [&raw_stop_callbacks](RawCsiStopReason) { ++raw_stop_callbacks; }));
  }
  TEST_ASSERT_EQUAL(0U, client_count_callbacks);
  TEST_ASSERT_EQUAL(0U, raw_stop_callbacks);
}

void test_shutdown_releases_the_client_count_callback_before_reuse() {
  httpd_mock_reset();
  EspIdfDirectHttpService service;
  size_t first_callback_calls = 0U;
  size_t second_callback_calls = 0U;

  TEST_ASSERT_TRUE(service.setup(
      config(),
      [](const auto &) { return std::string{"{}"}; },
      [&first_callback_calls](size_t) { ++first_callback_calls; }));
  service.shutdown();
  TEST_ASSERT_EQUAL(1U, first_callback_calls);

  TEST_ASSERT_TRUE(service.setup(
      config(),
      [](const auto &) { return std::string{"{}"}; },
      [&second_callback_calls](size_t) { ++second_callback_calls; }));
  TEST_ASSERT_EQUAL(1U, first_callback_calls);
  service.shutdown();
  TEST_ASSERT_EQUAL(1U, second_callback_calls);

  service.shutdown();
  TEST_ASSERT_EQUAL(1U, first_callback_calls);
  TEST_ASSERT_EQUAL(1U, second_callback_calls);
}

void test_post_does_not_enqueue_after_shutdown_starts() {
  httpd_mock_reset();
  EspIdfDirectHttpService service;
  TEST_ASSERT_TRUE(service.setup(config(), [](const auto &) { return std::string{"{}"}; }, {}));

  prepare_json("{\"protocol_version\":\"1.0\",\"command_id\":\"late\",\"command\":\"status\"}");
  g_httpd_mock.async_begin_callback_context = &service;
  g_httpd_mock.async_begin_callback = [](void *context) {
    static_cast<EspIdfDirectHttpService *>(context)->shutdown();
  };

  httpd_req_t request = request_for(0U, 40);
  TEST_ASSERT_EQUAL(ESP_FAIL, dispatch_request(&request));
  TEST_ASSERT_FALSE(service.running());
  TEST_ASSERT_EQUAL_STRING(HTTPD_503_SERVICE_UNAVAILABLE, g_httpd_mock.response_status);
  TEST_ASSERT_EQUAL(1, g_httpd_mock.async_complete_calls);
  TEST_ASSERT_EQUAL(0U, service.diagnostics().queued_messages);
}

void test_sse_does_not_register_after_shutdown_starts() {
  httpd_mock_reset();
  EspIdfDirectHttpService service;
  TEST_ASSERT_TRUE(service.setup(config(), [](const auto &) { return std::string{"{}"}; }, {}));

  httpd_mock_set_header("Origin", "https://espectre.dev");
  g_httpd_mock.async_begin_callback_context = &service;
  g_httpd_mock.async_begin_callback = [](void *context) {
    static_cast<EspIdfDirectHttpService *>(context)->shutdown();
  };

  httpd_req_t request = request_for(1U, 41);
  TEST_ASSERT_EQUAL(ESP_FAIL, dispatch_request(&request));
  TEST_ASSERT_FALSE(service.running());
  TEST_ASSERT_EQUAL(1, g_httpd_mock.async_complete_calls);
  TEST_ASSERT_EQUAL(0U, service.event_client_count());
}

void test_post_validates_origin_content_type_size_and_dispatches_on_loop() {
  httpd_mock_reset();
  EspIdfDirectHttpService service;
  std::string method;
  TEST_ASSERT_TRUE(service.setup(
      config(),
      [&method](const DirectRequest &request) {
        method = request.command;
        return command_result(request, "{\"methods\":[]}");
      },
      {}));

  prepare_json("{\"enabled\":true}",
               "https://evil.example");
  httpd_req_t rejected = request_for(0U);
  TEST_ASSERT_EQUAL(ESP_FAIL, dispatch_request(&rejected));
  TEST_ASSERT_EQUAL_STRING(HTTPD_403_FORBIDDEN, g_httpd_mock.response_status);

  prepare_json("{\"enabled\":true}");
  httpd_req_t request = request_for(0U);
  TEST_ASSERT_EQUAL(ESP_OK, dispatch_request(&request));
  TEST_ASSERT_EQUAL(1, g_httpd_mock.send_calls);
  service.loop();
  TEST_ASSERT_EQUAL_STRING("update_sensing", method.c_str());
  TEST_ASSERT_EQUAL(2, g_httpd_mock.send_calls);
  TEST_ASSERT_TRUE(sent_payload(1).find("\"accepted\":true") != std::string::npos);
  TEST_ASSERT_EQUAL_STRING("application/json; charset=utf-8", g_httpd_mock.response_type);
  TEST_ASSERT_EQUAL_STRING("no-store", g_httpd_mock.cache_control);
  TEST_ASSERT_EQUAL_STRING("https://espectre.dev", g_httpd_mock.allow_origin);
  TEST_ASSERT_EQUAL(1, g_httpd_mock.async_complete_calls);

  prepare_json("{\"enabled\":false}");
  httpd_req_t semantic_rejection = request_for(0U);
  TEST_ASSERT_EQUAL(ESP_OK, dispatch_request(&semantic_rejection));
  service.loop();
  TEST_ASSERT_EQUAL_STRING("update_sensing", method.c_str());
  TEST_ASSERT_EQUAL(0U, service.diagnostics().malformed_requests);

  prepare_json("{}");
  httpd_mock_set_header("Content-Type", "text/plain");
  httpd_req_t wrong_type = request_for(0U);
  TEST_ASSERT_EQUAL(ESP_FAIL, dispatch_request(&wrong_type));
  TEST_ASSERT_EQUAL_STRING(HTTPD_415_UNSUPPORTED_MEDIA_TYPE, g_httpd_mock.response_status);

  prepare_json("not-json");
  httpd_req_t malformed = request_for(0U);
  TEST_ASSERT_EQUAL(ESP_FAIL, dispatch_request(&malformed));
  TEST_ASSERT_EQUAL_STRING(HTTPD_400_BAD_REQUEST, g_httpd_mock.response_status);
  TEST_ASSERT_EQUAL(1U, service.diagnostics().malformed_requests);

  prepare_json("{}");
  httpd_req_t oversized = request_for(0U);
  oversized.content_len = ESPECTRE_DIRECT_MAX_REQUEST_SIZE + 1U;
  TEST_ASSERT_EQUAL(ESP_FAIL, dispatch_request(&oversized));
  TEST_ASSERT_EQUAL_STRING(HTTPD_413_CONTENT_TOO_LARGE, g_httpd_mock.response_status);
  TEST_ASSERT_EQUAL(1U, service.diagnostics().oversized_requests);
}

void test_options_returns_private_network_cors_headers() {
  httpd_mock_reset();
  EspIdfDirectHttpService service;
  TEST_ASSERT_TRUE(service.setup(config(), [](const auto &) { return std::string{"{}"}; }, {}));
  httpd_mock_set_header("Origin", "https://test.espectre.dev");
  httpd_mock_set_header("Access-Control-Request-Private-Network", "true");
  httpd_req_t request = request_for(3U);
  TEST_ASSERT_EQUAL(ESP_OK, dispatch_request(&request));
  TEST_ASSERT_EQUAL_STRING("204 No Content", g_httpd_mock.response_status);
  TEST_ASSERT_EQUAL_STRING("https://test.espectre.dev", g_httpd_mock.allow_origin);
  TEST_ASSERT_EQUAL_STRING("true", g_httpd_mock.allow_private_network);
  TEST_ASSERT_EQUAL_STRING("no-store", g_httpd_mock.cache_control);
}

void test_post_distinguishes_queue_saturation_from_mutation_rate_limit() {
  httpd_mock_reset();
  EspIdfDirectHttpService service;
  DirectHttpServiceConfig limits = config();
  limits.max_pending_requests = 1U;
  limits.max_mutations_per_minute = 1U;
  TEST_ASSERT_TRUE(service.setup(
      limits, [](const DirectRequest &request) {
        return command_result(request);
      }, {}));

  prepare_json("{}");
  httpd_req_t queued = request_for_route(HTTP_GET, "/espectre/v1/health", 20);
  TEST_ASSERT_EQUAL(ESP_OK, dispatch_request(&queued));
  prepare_json("{}");
  httpd_req_t full = request_for_route(HTTP_GET, "/espectre/v1/device", 21);
  TEST_ASSERT_EQUAL(ESP_FAIL, dispatch_request(&full));
  TEST_ASSERT_EQUAL_STRING(HTTPD_503_SERVICE_UNAVAILABLE, g_httpd_mock.response_status);
  service.loop();

  prepare_json("{\"protocol_version\":\"1.0\",\"command_id\":\"m1\",\"command\":\"set_threshold\",\"threshold\":0.5}");
  httpd_req_t first_mutation = request_for(0U, 22);
  TEST_ASSERT_EQUAL(ESP_OK, dispatch_request(&first_mutation));
  service.loop();
  prepare_json("{\"protocol_version\":\"1.0\",\"command_id\":\"m2\",\"command\":\"recalibrate\"}");
  httpd_req_t limited = request_for(0U, 23);
  TEST_ASSERT_EQUAL(ESP_FAIL, dispatch_request(&limited));
  TEST_ASSERT_EQUAL_STRING(HTTPD_429_TOO_MANY_REQUESTS, g_httpd_mock.response_status);
  TEST_ASSERT_EQUAL(1U, service.diagnostics().rate_limited_requests);
}

void test_frontend_routes_obey_read_mutation_and_raw_collection_policies() {
  httpd_mock_reset();
  esp_timer_mock::reset(100000U, 0U);
  const auto validate = +[](const std::vector<JsonObjectField> &, EspectreCommand *, std::string *) { return true; };
  const EspectreProtocolExtension extension{
      {
          {"GET", "/espectre/v1/vendor", "vendor", "vendor", EspectreApiRouteKind::RESOURCE,
           false, false, true, validate},
          {"POST", "/espectre/v1/vendor/actions", "vendor_action", "vendor_action",
           EspectreApiRouteKind::OPERATION, true, true, false, validate},
      }, {"vendor_done"}};
  DirectHttpServiceConfig limits = config();
  limits.protocol_extension = &extension;
  limits.max_mutations_per_minute = 1U;
  EspIdfDirectHttpService service;
  size_t executed = 0U;
  TEST_ASSERT_TRUE(service.setup(limits, [&executed](const DirectRequest &request) {
    ++executed;
    return command_result(request);
  }, {}));

  RawCsiSessionConfig session{};
  session.session_id[0] = 1U;
  TEST_ASSERT_TRUE(service.start_raw_session(session, {}));
  prepare_json("{}");
  httpd_req_t read = request_for_route(HTTP_GET, "/espectre/v1/vendor");
  TEST_ASSERT_EQUAL(ESP_OK, dispatch_request(&read));
  service.loop();
  TEST_ASSERT_EQUAL(1U, executed);

  prepare_json("{}");
  httpd_req_t action = request_for_route(HTTP_POST, "/espectre/v1/vendor/actions");
  TEST_ASSERT_EQUAL(ESP_FAIL, dispatch_request(&action));
  TEST_ASSERT_EQUAL_STRING("409 Conflict", g_httpd_mock.response_status);
  TEST_ASSERT_EQUAL(1U, executed);
  TEST_ASSERT_TRUE(service.stop_raw_session(RawCsiStopReason::REQUESTED));

  prepare_json("{}");
  action = request_for_route(HTTP_POST, "/espectre/v1/vendor/actions");
  TEST_ASSERT_EQUAL(ESP_OK, dispatch_request(&action));
  service.loop();
  TEST_ASSERT_EQUAL(2U, executed);
  prepare_json("{}");
  action = request_for_route(HTTP_POST, "/espectre/v1/vendor/actions");
  TEST_ASSERT_EQUAL(ESP_FAIL, dispatch_request(&action));
  TEST_ASSERT_EQUAL_STRING(HTTPD_429_TOO_MANY_REQUESTS, g_httpd_mock.response_status);
  prepare_json("{}");
  read = request_for_route(HTTP_GET, "/espectre/v1/vendor");
  TEST_ASSERT_EQUAL(ESP_OK, dispatch_request(&read));
  service.loop();
  TEST_ASSERT_EQUAL(3U, executed);
}

void test_sensing_budget_delays_only_diagnostics_and_bounds_fifo_wait() {
  httpd_mock_reset();
  esp_timer_mock::reset(100000U, 0U);
  SensingLoopBudget budget;
  EspIdfDirectHttpService service;
  service.set_loop_budget(budget);
  unsigned handled = 0;
  TEST_ASSERT_TRUE(service.setup(config(), [&](const DirectRequest &request) {
    TEST_ASSERT_EQUAL_STRING(handled == 0 ? "read_diagnostics" : "health", request.command.c_str());
    ++handled;
    return command_result(request);
  }, {}));
  prepare_json("{}");
  httpd_req_t diagnostics = request_for_route(HTTP_GET, "/espectre/v1/diagnostics", 30);
  httpd_req_t health = request_for_route(HTTP_GET, "/espectre/v1/health", 31);
  TEST_ASSERT_EQUAL(ESP_OK, dispatch_request(&diagnostics));
  TEST_ASSERT_EQUAL(ESP_OK, dispatch_request(&health));
  for (unsigned cycle = 0; cycle < 5; ++cycle) {
    budget.begin(esp_timer_get_time());
    budget.activate();
    budget.note_motion();
    service.loop();
    if (cycle < 3) {
      TEST_ASSERT_EQUAL(0U, handled);
      TEST_ASSERT_EQUAL(1U, budget.delay_ms(esp_timer_get_time()));
    } else if (cycle == 3) {
      TEST_ASSERT_EQUAL(1U, handled);
    }
    esp_timer_mock::advance(1000);
  }
  TEST_ASSERT_EQUAL(2U, handled);
  // A stopped service cannot renew its retry request. Do not keep
  // suppressing spectral work or shortening the delay after shutdown.
  prepare_json("{}");
  httpd_req_t last = request_for_route(HTTP_GET, "/espectre/v1/diagnostics", 32);
  TEST_ASSERT_EQUAL(ESP_OK, dispatch_request(&last));
  budget.begin(esp_timer_get_time());
  budget.activate();
  budget.note_motion();
  service.loop();
  TEST_ASSERT_EQUAL(1U, budget.delay_ms(esp_timer_get_time()));
  service.shutdown();
  for (unsigned cycle = 0; cycle < 2; ++cycle) {
    esp_timer_mock::advance(1000);
    budget.begin(esp_timer_get_time());
    budget.activate();
    TEST_ASSERT_EQUAL(10U, budget.delay_ms(esp_timer_get_time()));
  }
  TEST_ASSERT_TRUE(budget.reserve_step(esp_timer_get_time(), 10000U, 3500U, false));
}

void test_post_limits_total_request_rate_before_parsing() {
  httpd_mock_reset();
  esp_timer_mock::reset(100000U, 0U);
  EspIdfDirectHttpService service;
  DirectHttpServiceConfig limits = config();
  limits.max_requests_per_second = 2U;
  TEST_ASSERT_TRUE(service.setup(
      limits, [](const DirectRequest &request) { return command_result(request); }, {}));

  prepare_json("{}");
  httpd_req_t first = request_for_route(HTTP_GET, "/espectre/v1/health", 30);
  TEST_ASSERT_EQUAL(ESP_OK, dispatch_request(&first));
  service.loop();
  prepare_json("{}");
  httpd_req_t second = request_for_route(HTTP_GET, "/espectre/v1/diagnostics", 31);
  TEST_ASSERT_EQUAL(ESP_OK, dispatch_request(&second));
  service.loop();

  prepare_json("not-json");
  httpd_req_t limited = request_for(0U, 32);
  TEST_ASSERT_EQUAL(ESP_FAIL, dispatch_request(&limited));
  TEST_ASSERT_EQUAL_STRING(HTTPD_429_TOO_MANY_REQUESTS, g_httpd_mock.response_status);
  TEST_ASSERT_EQUAL(1U, service.diagnostics().rate_limited_requests);
  TEST_ASSERT_EQUAL(0U, service.diagnostics().malformed_requests);

  esp_timer_mock::advance(1000000U);
  prepare_json("{}");
  httpd_req_t next_window = request_for_route(HTTP_GET, "/espectre/v1/device", 33);
  TEST_ASSERT_EQUAL(ESP_OK, dispatch_request(&next_window));
}

void test_sse_limits_clients_frames_events_coalesces_and_heartbeats() {
  httpd_mock_reset();
  esp_timer_mock::reset(100000U, 0U);
  EspIdfDirectHttpService service;
  size_t reported_clients = 0U;
  TEST_ASSERT_TRUE(service.setup(config(), [](const auto &) { return std::string{"{}"}; },
                                 [&reported_clients](size_t count) { reported_clients = count; }));
  httpd_mock_set_header("Origin", "https://espectre.dev");
  httpd_req_t first = request_for(1U, 11);
  TEST_ASSERT_EQUAL(ESP_OK, dispatch_request(&first));
  TEST_ASSERT_EQUAL_STRING("text/event-stream; charset=utf-8", g_httpd_mock.response_type);
  TEST_ASSERT_EQUAL(1U, service.event_client_count());
  TEST_ASSERT_EQUAL(0U, reported_clients);
  service.loop();
  TEST_ASSERT_EQUAL(1U, reported_clients);
  TEST_ASSERT_TRUE(sent_payload(0).find("retry: 3000") != std::string::npos);

  TEST_ASSERT_TRUE(service.publish_event("telemetry", "{\"movement\":0.1}", true));
  TEST_ASSERT_TRUE(service.publish_event("telemetry", "{\"movement\":0.9}", true));
  service.loop();
  TEST_ASSERT_EQUAL(2, g_httpd_mock.send_calls);
  TEST_ASSERT_TRUE(sent_payload(1).find("event: telemetry") != std::string::npos);
  TEST_ASSERT_TRUE(sent_payload(1).find("0.9") != std::string::npos);
  TEST_ASSERT_TRUE(sent_payload(1).find("0.1") == std::string::npos);

  esp_timer_mock::advance(10000000U);
  service.loop();
  TEST_ASSERT_EQUAL_STRING(": ping\n\n", sent_payload(2).c_str());

  httpd_req_t second = request_for(1U, 12);
  TEST_ASSERT_EQUAL(ESP_OK, dispatch_request(&second));
  httpd_req_t extra = request_for(1U, 13);
  TEST_ASSERT_EQUAL(ESP_FAIL, dispatch_request(&extra));
  TEST_ASSERT_EQUAL_STRING(HTTPD_503_SERVICE_UNAVAILABLE, g_httpd_mock.response_status);
  TEST_ASSERT_EQUAL(1U, service.diagnostics().rejected_connections);
}

void test_sse_queue_preserves_control_events_when_telemetry_fills_capacity() {
  httpd_mock_reset();
  EspIdfDirectHttpService service;
  TEST_ASSERT_TRUE(service.setup(config(), [](const auto &) { return std::string("{}"); }, {}));
  prepare_json("");
  httpd_req_t request = request_for(1U);
  TEST_ASSERT_EQUAL(ESP_OK, dispatch_request(&request));
  TEST_ASSERT_FALSE(service.publish_event("", "{}", false));
  TEST_ASSERT_FALSE(service.publish_event("health", "[]", false));
  TEST_ASSERT_TRUE(service.publish_event("telemetry", "{\"movement\":0.1}", true));
  TEST_ASSERT_TRUE(service.publish_event("health", "{\"ready\":true}", false));
  TEST_ASSERT_TRUE(service.publish_event("sensing", "{\"enabled\":false}", false));
  TEST_ASSERT_EQUAL(1U, service.diagnostics().dropped_motion_events);
  TEST_ASSERT_FALSE(service.publish_event("telemetry", "{\"movement\":0.2}", true));
  TEST_ASSERT_EQUAL(2U, service.diagnostics().dropped_motion_events);
  TEST_ASSERT_FALSE(service.publish_event("device", "{}", false));
  service.loop();
  service.loop();
  TEST_ASSERT_EQUAL(3, g_httpd_mock.send_calls);
  TEST_ASSERT_TRUE(sent_payload(1).find("event: health") != std::string::npos);
  TEST_ASSERT_TRUE(sent_payload(2).find("event: sensing") != std::string::npos);
  service.shutdown();
}

void test_raw_open_rejection_releases_request_and_permits_retry() {
  httpd_mock_reset();
  EspIdfDirectHttpService service;
  TEST_ASSERT_TRUE(service.setup(config(), [](const auto &) { return std::string("{}"); }, {}));
  for (bool has_callback : {false, true}) {
    if (has_callback) {
      service.set_raw_session_requested_callback([](std::string *message) {
        *message = "runtime busy";
        return false;
      });
    }
    prepare_json("");
    httpd_req_t request = request_for(2U);
    TEST_ASSERT_EQUAL(has_callback ? ESP_OK : ESP_FAIL, dispatch_request(&request));
    service.loop();
    TEST_ASSERT_EQUAL_STRING("409 Conflict", g_httpd_mock.response_status);
    TEST_ASSERT_FALSE(service.raw_diagnostics().active);
  }
  TEST_ASSERT_EQUAL(1, g_httpd_mock.async_complete_calls);
  service.shutdown();
}

void test_raw_open_preserves_rejection_across_bind_lock_timeout() {
  httpd_mock_reset();
  EspIdfDirectHttpService service;
  TEST_ASSERT_TRUE(service.setup(config(), [](const auto &) { return std::string("{}"); }, {}));
  unsigned attempts = 0U;
  service.set_raw_session_requested_callback([&](std::string *message) {
    *message = "runtime busy";
    if (++attempts == 1U) g_freertos_fail_next_take = true;
    return false;
  });
  prepare_json("");
  httpd_req_t request = request_for(2U);
  TEST_ASSERT_EQUAL(ESP_OK, dispatch_request(&request));
  service.loop();
  service.loop();
  TEST_ASSERT_EQUAL(1U, attempts);
  TEST_ASSERT_EQUAL_STRING("409 Conflict", g_httpd_mock.response_status);
  TEST_ASSERT_EQUAL(1, g_httpd_mock.send_calls);
  TEST_ASSERT_TRUE(sent_payload(0).find("runtime busy") != std::string::npos);
  TEST_ASSERT_EQUAL(1, g_httpd_mock.async_complete_calls);
}

void test_sse_peer_close_is_not_a_send_failure() {
  httpd_mock_reset();
  EspIdfDirectHttpService service;
  TEST_ASSERT_TRUE(service.setup(config(), [](const auto &) { return std::string{"{}"}; }, {}));
  httpd_mock_set_header("Origin", "https://espectre.dev");
  httpd_req_t request = request_for(1U, 14);
  TEST_ASSERT_EQUAL(ESP_OK, dispatch_request(&request));
  TEST_ASSERT_TRUE(service.publish_event("telemetry", "{\"movement\":0.1}", true));

  g_httpd_mock.send_result = ESP_FAIL;
  errno = ECONNRESET;
  service.loop();

  const DirectHttpServiceDiagnostics diagnostics = service.diagnostics();
  TEST_ASSERT_EQUAL(0U, diagnostics.send_failures);
  TEST_ASSERT_EQUAL(0U, service.event_client_count());
  TEST_ASSERT_EQUAL(1, g_httpd_mock.async_complete_calls);
}

void test_sse_retries_backpressure_before_disconnect() {
  httpd_mock_reset();
  EspIdfDirectHttpService service;
  TEST_ASSERT_TRUE(service.setup(config(), [](const auto &) { return std::string{"{}"}; }, {}));
  httpd_mock_set_header("Origin", "https://espectre.dev");
  httpd_req_t request = request_for(1U, 14);
  TEST_ASSERT_EQUAL(ESP_OK, dispatch_request(&request));

  g_httpd_mock.send_result = ESP_FAIL;
  for (size_t attempt = 0; attempt < 3U; ++attempt) {
    TEST_ASSERT_TRUE(service.publish_event("telemetry", "{\"movement\":0.1}", true));
    errno = EAGAIN;
    service.loop();
  }

  const DirectHttpServiceDiagnostics diagnostics = service.diagnostics();
  TEST_ASSERT_EQUAL(3U, diagnostics.send_failures);
  TEST_ASSERT_EQUAL(0U, service.event_client_count());
  TEST_ASSERT_EQUAL(1, g_httpd_mock.async_complete_calls);
}

void test_deferred_post_completes_only_once() {
  httpd_mock_reset();
  EspIdfDirectHttpService service;
  uint64_t token = 0U;
  std::string request_id;
  TEST_ASSERT_TRUE(service.setup_deferred(
      config(),
      [&token, &request_id](uint64_t current, const DirectRequest &request) {
        token = current;
        request_id = request.command_id;
        return IDirectHttpService::DeferredRequestResult{true, {}, {}};
      },
      {}));
  prepare_json("{}");
  httpd_req_t request = request_for_route(HTTP_GET, "/espectre/v1/devices");
  TEST_ASSERT_EQUAL(ESP_OK, dispatch_request(&request));
  service.loop();
  TEST_ASSERT_TRUE(token != 0U);
  TEST_ASSERT_TRUE(request_id.empty());
  TEST_ASSERT_TRUE(service.complete_deferred_response(
      token, command_result(DirectRequest{request_id, "discover_peers", "{}"}, "{\"devices\":[]}")));
  TEST_ASSERT_FALSE(service.complete_deferred_response(
      token, command_result(DirectRequest{request_id, "discover_peers", "{}"}, "{\"devices\":[]}")));
  TEST_ASSERT_EQUAL(0, g_httpd_mock.send_calls);
  TEST_ASSERT_EQUAL(1U, service.diagnostics().queued_messages);
  service.loop();
  TEST_ASSERT_EQUAL(1, g_httpd_mock.send_calls);
  TEST_ASSERT_EQUAL(0U, service.diagnostics().queued_messages);
  TEST_ASSERT_EQUAL(1, g_httpd_mock.async_complete_calls);
}

void test_deferred_responses_survive_lock_timeouts_and_release_their_slots() {
  httpd_mock_reset();
  EspIdfDirectHttpService service;
  std::vector<uint64_t> tokens;
  const auto settings = config();
  TEST_ASSERT_TRUE(service.setup_deferred(
      settings,
      [&](uint64_t token, const DirectRequest &) {
        tokens.push_back(token);
        return IDirectHttpService::DeferredRequestResult{true, {}, {}};
      },
      {}));
  prepare_json("");
  for (size_t i = 0U; i < settings.max_pending_requests; ++i) {
    httpd_req_t request = request_for_route(HTTP_GET, "/espectre/v1/devices", 61 + i);
    TEST_ASSERT_EQUAL(ESP_OK, dispatch_request(&request));
    service.loop();
  }
  TEST_ASSERT_EQUAL(settings.max_pending_requests, tokens.size());
  for (uint64_t token : tokens) {
    g_freertos_fail_next_take = true;
    TEST_ASSERT_TRUE(service.complete_deferred_response(token, "{\"devices\":[]}"));
    TEST_ASSERT_FALSE(service.complete_deferred_response(token, "{}"));
  }
  TEST_ASSERT_EQUAL(0, g_httpd_mock.send_calls);
  for (size_t i = 0U; i < tokens.size(); ++i) {
    service.loop();
    TEST_ASSERT_EQUAL_STRING("{\"devices\":[]}", sent_payload(i).c_str());
  }
  TEST_ASSERT_EQUAL(tokens.size(), g_httpd_mock.async_complete_calls);
  TEST_ASSERT_EQUAL(0U, service.diagnostics().queued_messages);

  httpd_req_t request = request_for_route(HTTP_GET, "/espectre/v1/sensing");
  TEST_ASSERT_EQUAL(ESP_OK, dispatch_request(&request));
  service.loop();
  TEST_ASSERT_EQUAL(settings.max_pending_requests + 1U, tokens.size());
  g_freertos_fail_next_take = true;
  TEST_ASSERT_TRUE(service.complete_deferred_response(tokens.back(), "{}"));
  service.shutdown();
  TEST_ASSERT_EQUAL(g_httpd_mock.async_begin_calls, g_httpd_mock.async_complete_calls);
  TEST_ASSERT_FALSE(service.complete_deferred_response(tokens.back(), "{}"));
  TEST_ASSERT_EQUAL(0U, service.diagnostics().queued_messages);
}

void test_discovery_releases_its_socket_and_other_resources_keep_alive() {
  for (bool discovery : {false, true}) {
    for (esp_err_t send_result : {ESP_OK, ESP_FAIL}) {
      httpd_mock_reset();
      EspIdfDirectHttpService service;
      TEST_ASSERT_TRUE(service.setup(
          config(), [](const DirectRequest &request) { return command_result(request); }, {}));
      int sockets[2];
      TEST_ASSERT_EQUAL(0, socketpair(AF_UNIX, SOCK_STREAM, 0, sockets));
      prepare_json("{}");
      httpd_req_t request = request_for_route(
          HTTP_GET, discovery ? "/espectre/v1/devices" : "/espectre/v1/health", sockets[0]);
      TEST_ASSERT_EQUAL(ESP_OK, dispatch_request(&request));
      char byte;
      TEST_ASSERT_EQUAL(-1, recv(sockets[1], &byte, 1U, MSG_DONTWAIT));
      // Leave input unread while the server completes its response.
      const char pending_input[] = "unread request bytes";
      TEST_ASSERT_EQUAL(sizeof(pending_input), send(sockets[1], pending_input, sizeof(pending_input), 0));
      g_httpd_mock.send_to_socket = true;
      g_httpd_mock.send_result = send_result;
      service.loop();
      TEST_ASSERT_EQUAL(1, g_httpd_mock.async_complete_calls);
      TEST_ASSERT_EQUAL_STRING(discovery ? "close" : "", g_httpd_mock.connection);
      if (send_result == ESP_OK) {
        char body[8192];
        const int size = recv(sockets[1], body, sizeof(body), MSG_DONTWAIT);
        TEST_ASSERT_EQUAL(g_httpd_mock.sent_lengths[0], size);
        TEST_ASSERT_TRUE(size > 0);
        TEST_ASSERT_EQUAL(0, std::memcmp(body, g_httpd_mock.sent_payloads[0], size));
      }
      const int received = recv(sockets[1], &byte, 1U, MSG_DONTWAIT);
      TEST_ASSERT_EQUAL(discovery ? 0 : -1, received);
      // The server can release discovery sockets without waiting for peer FIN.
      char input[sizeof(pending_input)];
      const int input_size = recv(sockets[0], input, sizeof(input), MSG_DONTWAIT);
      TEST_ASSERT_TRUE(input_size >= 0);
      TEST_ASSERT_EQUAL(discovery ? 0 : -1, recv(sockets[0], &byte, 1U, MSG_DONTWAIT));
      TEST_ASSERT_EQUAL(send_result == ESP_OK ? 0U : 1U, service.diagnostics().send_failures);
      close(sockets[0]);
      close(sockets[1]);
    }
  }
}

void test_response_completion_runs_after_send_and_reports_delivery(void) {
  httpd_mock_reset();
  EspIdfDirectHttpService service;
  bool callback_called = false;
  bool response_sent = false;
  int sends_observed_by_callback = 0;
  TEST_ASSERT_TRUE(service.setup_deferred(
      config(),
      [&callback_called, &response_sent, &sends_observed_by_callback](
          uint64_t, const DirectRequest &request) {
        return IDirectHttpService::DeferredRequestResult{
            false,
            command_result(request),
            [&callback_called, &response_sent, &sends_observed_by_callback](bool sent) {
              callback_called = true;
              response_sent = sent;
              sends_observed_by_callback = g_httpd_mock.send_calls;
            },
        };
      },
      {}));

  prepare_json("{\"bssid\":\"AA:BB:CC:DD:EE:FF\"}");
  httpd_req_t request = request_for_route(HTTP_PUT, "/espectre/v1/wifi/bssid");
  TEST_ASSERT_EQUAL(ESP_OK, dispatch_request(&request));
  TEST_ASSERT_FALSE(callback_called);
  service.loop();
  TEST_ASSERT_TRUE(callback_called);
  TEST_ASSERT_TRUE(response_sent);
  TEST_ASSERT_EQUAL(1, sends_observed_by_callback);

  callback_called = false;
  response_sent = true;
  g_httpd_mock.send_result = ESP_FAIL;
  prepare_json("{}");
  request = request_for_route(HTTP_DELETE, "/espectre/v1/wifi/bssid");
  TEST_ASSERT_EQUAL(ESP_OK, dispatch_request(&request));
  service.loop();
  TEST_ASSERT_TRUE(callback_called);
  TEST_ASSERT_FALSE(response_sent);
}

void assert_raw_get_opens_automatic_session_and_emits_v2_frame(const char *origin) {
  httpd_mock_reset();
  esp_timer_mock::reset(100000U, 0U);
  EspIdfDirectHttpService service;
  TEST_ASSERT_TRUE(service.setup(config(), [](const auto &) { return std::string{"{}"}; }, {}));
  RawCsiSessionConfig session{};
  session.device_id = 0x112233445566ULL;
  session.chip = RawCsiChipType::C3;
  for (size_t index = 0U; index < sizeof(session.session_id); ++index) {
    session.session_id[index] = static_cast<uint8_t>(index);
  }
  accept_raw_open(&service, session);

  httpd_mock_set_header("Origin", origin);
  httpd_req_t raw_request = request_for(2U, 9);
  TEST_ASSERT_EQUAL(ESP_OK, dispatch_request(&raw_request));
  service.loop();
  TEST_ASSERT_TRUE(service.raw_diagnostics().binary_bound);
  TEST_ASSERT_EQUAL_STRING("application/octet-stream", g_httpd_mock.response_type);

  int8_t csi[HT20_CSI_LEN]{};
  for (size_t index = 0U; index < sizeof(csi); ++index) {
    csi[index] = static_cast<int8_t>(static_cast<int>(index) - 64);
  }
  RawCsiPacketView packet{};
  packet.csi = csi;
  packet.csi_len = sizeof(csi);
  packet.captured_at_us = 100000U;
  packet.record_flags = RAW_CSI_FLAG_FRESH;
  packet.channel = 6U;
  packet.rssi_dbm = -45;
  packet.noise_floor_dbm = -96;
  packet.phy_mode = RawCsiPhyMode::HT;
  packet.ltf_type = RawCsiLtfType::HT_LTF;
  packet.channel_width = RawCsiChannelWidth::MHZ_20;
  TEST_ASSERT_TRUE(service.offer_raw_packet(packet));
  service.loop();
  TEST_ASSERT_EQUAL(1, g_httpd_mock.send_calls);
  TEST_ASSERT_EQUAL_STRING(origin, g_httpd_mock.allow_origin);
  TEST_ASSERT_EQUAL(9, g_httpd_mock.sent_fds[0]);
  TEST_ASSERT_EQUAL(sizeof(RawCsiHttpFramePrefix) + sizeof(RawCsiRecordHeaderV8) + sizeof(csi),
                    g_httpd_mock.sent_lengths[0]);
  const auto *prefix = reinterpret_cast<const RawCsiHttpFramePrefix *>(
      g_httpd_mock.sent_payloads[0]);
  TEST_ASSERT_EQUAL(ESPECTRE_RAW_CSI_RESPONSE_MAGIC, prefix->magic);
  TEST_ASSERT_EQUAL(ESPECTRE_RAW_CSI_PROTOCOL_VERSION, prefix->version);
  TEST_ASSERT_EQUAL(RAW_CSI_RECORD_VERSION_V8, prefix->record_version);
  TEST_ASSERT_EQUAL(0U, prefix->flags);
  TEST_ASSERT_EQUAL(1U, prefix->stream_sequence);
  TEST_ASSERT_EQUAL(sizeof(RawCsiRecordHeaderV8) + sizeof(csi), prefix->record_len);
  const auto *header = reinterpret_cast<const RawCsiRecordHeaderV8 *>(
      g_httpd_mock.sent_payloads[0] + sizeof(RawCsiHttpFramePrefix));
  TEST_ASSERT_EQUAL(RAW_CSI_RECORD_VERSION_V8, header->version);
  TEST_ASSERT_EQUAL(100000U, header->device_ticks_us);
  TEST_ASSERT_EQUAL(1U, header->fresh_record_total);
  TEST_ASSERT_EQUAL(sizeof(csi), header->csi_len_bytes);
  TEST_ASSERT_EQUAL(0, std::memcmp(csi,
                                 g_httpd_mock.sent_payloads[0] + sizeof(RawCsiHttpFramePrefix) +
                                     sizeof(RawCsiRecordHeaderV8),
                                 sizeof(csi)));
  TEST_ASSERT_TRUE(service.stop_raw_session(RawCsiStopReason::REQUESTED));
  TEST_ASSERT_FALSE(service.raw_diagnostics().active);
}

void test_raw_get_opens_automatic_session_and_emits_v2_frame() {
  assert_raw_get_opens_automatic_session_and_emits_v2_frame("https://test.espectre.dev");
}

void test_raw_classic_ht_smoothing_flags_are_v9_only() {
  for (const bool v9 : {false, true}) {
    httpd_mock_reset();
    EspIdfDirectHttpService service;
    TEST_ASSERT_TRUE(service.setup(config(), [](const auto &) { return std::string{"{}"}; }, {}));
    RawCsiSessionConfig session{};
    session.chip = RawCsiChipType::C3;
    session.session_id[0] = 4U;
    accept_raw_open(&service, session);
    httpd_mock_set_header("Origin", "https://espectre.dev");
    httpd_mock_set_header("X-ESPectre-CSI-Version", v9 ? "9" : "8");
#if CONFIG_ESPECTRE_RAW_USB_SERIAL_JTAG
    httpd_mock_set_header("Accept", "application/vnd.espectre.csi-usb");
#endif
    httpd_req_t request = request_for(2U, 9);
    TEST_ASSERT_EQUAL(ESP_OK, dispatch_request(&request));
    service.loop();
    int8_t payload[HT20_CSI_LEN]{};
    RawCsiPacketView packet{};
    packet.csi = payload;
    packet.csi_len = sizeof(payload);
    packet.driver_csi = payload;
    packet.driver_len = sizeof(payload);
    packet.channel = 6U;
    packet.phy_mode = RawCsiPhyMode::HT;
    packet.ltf_type = RawCsiLtfType::HT_LTF;
    packet.channel_width = RawCsiChannelWidth::MHZ_20;
    auto &meta = packet.driver_metadata;
    meta.band = 2U;
    meta.precision = 8U;
    meta.packing = 1U;
    meta.layout = 2U;
    meta.estimate_count = 1U;
    meta.estimate_bytes = sizeof(payload);
    meta.rx_flags = 8U;
    meta.stbc = 1U;
    for (const bool high : {false, true}) {
      packet.wifi_rx_ts_us += 10000U;
      packet.record_flags = RAW_CSI_FLAG_FRESH | RAW_CSI_FLAG_WIFI_RX_TS_VALID | RAW_CSI_FLAG_HT_SMOOTHING_VALID;
      if (high) packet.record_flags |= RAW_CSI_FLAG_HT_SMOOTHING;
      TEST_ASSERT_TRUE(service.offer_raw_packet(packet));
    }
    service.loop();
    const size_t header_size = v9 ? sizeof(RawCsiRecordHeaderV9) : sizeof(RawCsiRecordHeaderV8);
    const size_t frame_size = sizeof(RawCsiHttpFramePrefix) + header_size + sizeof(payload);
#if CONFIG_ESPECTRE_RAW_USB_SERIAL_JTAG
    TEST_ASSERT_EQUAL(2U * frame_size, raw_usb_bytes.size());
    const auto *frame = raw_usb_bytes.data();
#else
    TEST_ASSERT_EQUAL(1, g_httpd_mock.send_calls);
    TEST_ASSERT_EQUAL(2U * frame_size, g_httpd_mock.sent_lengths[0]);
    const auto *frame = g_httpd_mock.sent_payloads[0];
#endif
    // Both versions retain freshness and the RX timestamp. V9 adds bits 4 and 5.
    for (const uint8_t expected : {0x1AU, 0x3AU}) {
      const auto *base = reinterpret_cast<const RawCsiRecordHeaderV8 *>(frame + sizeof(RawCsiHttpFramePrefix));
      TEST_ASSERT_EQUAL(v9 ? 9U : 8U, base->version);
      TEST_ASSERT_EQUAL(v9 ? expected : 0x0AU, base->flags);
      frame += frame_size;
    }
    TEST_ASSERT_TRUE(service.stop_raw_session(RawCsiStopReason::REQUESTED));
  }
}

void test_raw_v9_preserves_driver_bytes_and_rejects_incomplete_estimates() {
  httpd_mock_reset();
  EspIdfDirectHttpService service;
  TEST_ASSERT_TRUE(service.setup(config(), [](const auto &) { return std::string{"{}"}; }, {}));
  RawCsiSessionConfig session{};
  session.chip = RawCsiChipType::C5;
  session.session_id[0] = 4;
  accept_raw_open(&service, session);
  httpd_mock_set_header("Origin", "https://espectre.dev");
  httpd_mock_set_header("X-ESPectre-CSI-Version", "10");
  httpd_req_t request = request_for(2U, 9);
  TEST_ASSERT_EQUAL(ESP_FAIL, dispatch_request(&request));
  TEST_ASSERT_EQUAL_STRING("400 Bad Request", g_httpd_mock.response_status);
  TEST_ASSERT_FALSE(service.raw_diagnostics().active);
  httpd_mock_set_header("X-ESPectre-CSI-Version", "9");
  TEST_ASSERT_EQUAL(ESP_OK, dispatch_request(&request));
  service.loop();
  TEST_ASSERT_TRUE(service.raw_diagnostics().binary_bound);
  int8_t normalized[128]{};
  int8_t driver[256]{};
  driver[2] = 42;
  driver[255] = -13;
  RawCsiPacketView packet{};
  packet.csi = normalized;
  packet.csi_len = sizeof(normalized);
  packet.driver_csi = driver;
  packet.driver_len = sizeof(driver);
  packet.record_flags = RAW_CSI_FLAG_FRESH;
  packet.channel = 40;
  packet.phy_mode = RawCsiPhyMode::VHT;
  packet.ltf_type = RawCsiLtfType::VHT_LTF;
  packet.channel_width = RawCsiChannelWidth::MHZ_20;
  auto &meta = packet.driver_metadata;
  meta.band = 5;
  meta.precision = 8;
  meta.packing = 1;
  meta.layout = 1;
  meta.estimate_count = 2;
  meta.estimate_bytes = 128;
  meta.sig1 = 0x12345678U;
  TEST_ASSERT_FALSE(service.offer_raw_packet(packet));
  meta.estimate2_offset = 128;
  TEST_ASSERT_TRUE(service.offer_raw_packet(packet));
  std::memset(driver, 0, sizeof(driver));
  service.loop();
  const auto i = g_httpd_mock.send_calls - 1;
  TEST_ASSERT_TRUE(i >= 0);
  TEST_ASSERT_EQUAL(60 + 88 + 256, g_httpd_mock.sent_lengths[i]);
  const auto *frame = g_httpd_mock.sent_payloads[i];
  const auto *prefix = reinterpret_cast<const RawCsiHttpFramePrefix *>(frame);
  TEST_ASSERT_EQUAL(9, prefix->record_version);
  TEST_ASSERT_EQUAL(88 + 256, prefix->record_len);
  TEST_ASSERT_EQUAL(1, prefix->raw_drop_total);
  const auto *header = reinterpret_cast<const RawCsiRecordHeaderV9 *>(frame + 60);
  TEST_ASSERT_EQUAL(9, header->base.version);
  TEST_ASSERT_EQUAL(RAW_CSI_FLAG_FRESH, header->base.flags);
  TEST_ASSERT_EQUAL(88, header->base.header_len);
  TEST_ASSERT_EQUAL(64, header->base.num_subcarriers);
  TEST_ASSERT_EQUAL(256, header->base.csi_len_bytes);
  TEST_ASSERT_EQUAL(0x12345678U, header->metadata.sig1);
  TEST_ASSERT_EQUAL(128, header->metadata.estimate2_offset);
  TEST_ASSERT_EQUAL_INT8(42, frame[60 + 88 + 2]);
  TEST_ASSERT_EQUAL_INT8(-13, frame[60 + 88 + 255]);
  TEST_ASSERT_TRUE(service.stop_raw_session(RawCsiStopReason::REQUESTED));
}

#if CONFIG_ESPECTRE_RAW_USB_SERIAL_JTAG && (CONFIG_ESPECTRE_HT40_PAIRS_2G || CONFIG_ESPECTRE_HT40_PAIRS_5G)
void test_raw_ht40_v9_preserves_both_estimates_and_alignment_over_http_and_usb() {
  struct Layout {
    uint8_t id;
    uint16_t bytes;
    uint8_t count;
    uint16_t length;
  };
  constexpr Layout layouts[] = {{9, 256, 2, 512}, {6, 234, 2, 468}, {8, 256, 1, 256}, {10, 242, 1, 244}};
  std::string http_bytes;
  for (const bool usb : {false, true}) {
    httpd_mock_reset();
    EspIdfDirectHttpService service;
    TEST_ASSERT_TRUE(service.setup(config(), [](const auto &) { return std::string{"{}"}; }, {}));
    RawCsiSessionConfig session{};
    session.chip = RawCsiChipType::C6;
    session.session_id[0] = 12U;
    accept_raw_open(&service, session);
    httpd_mock_set_header("Origin", "https://espectre.dev");
    httpd_mock_set_header("X-ESPectre-CSI-Version", "9");
    if (usb) httpd_mock_set_header("Accept", "application/vnd.espectre.csi-usb");
    httpd_req_t request = request_for(2U, 9);
    TEST_ASSERT_EQUAL(ESP_OK, dispatch_request(&request));
    service.loop();
    TEST_ASSERT_TRUE(service.raw_diagnostics().binary_bound);
    RawCsiPacketView packet{};
    int8_t driver[512]{};
    packet.driver_csi = driver;
    packet.channel = 6U;
    packet.phy_mode = RawCsiPhyMode::HT;
    packet.ltf_type = RawCsiLtfType::HT_LTF;
    packet.channel_width = RawCsiChannelWidth::MHZ_40;
    auto &meta = packet.driver_metadata;
    meta.band = 2U;
    meta.precision = 8U;
    meta.packing = 1U;
    for (const auto &layout : layouts) {
      // Include a verified C6 HT-SIG in the compact record of this mixed batch.
      const bool compact = layout.id == RAW_CSI_LAYOUT_HT40_COMPACT;
      packet.record_flags = RAW_CSI_FLAG_FRESH;
      if (compact) packet.record_flags |= RAW_CSI_FLAG_HT_SMOOTHING_VALID | RAW_CSI_FLAG_HT_SMOOTHING;
      meta.rx_flags = compact ? 7U : 0U;
      meta.sig1 = compact ? 0x17006485U : 0U;
      meta.sig2 = compact ? 0x4321U : 0U;
      meta.mcs = compact ? 5U : 255U;
      meta.stbc = compact ? 2U : 0U;
      meta.stbc_raw = compact ? 1U : 255U;
      meta.layout = layout.id;
      meta.estimate_count = layout.count;
      meta.estimate_bytes = layout.bytes;
      meta.estimate2_offset = layout.count == 2U ? layout.bytes : 0U;
      packet.driver_len = layout.length;
      std::memset(driver, layout.id, layout.length);
      driver[layout.length - 1U] = -25;
      auto invalid = packet;
      invalid.channel_width = RawCsiChannelWidth::MHZ_20;
      TEST_ASSERT_FALSE(service.offer_raw_packet(invalid));
      invalid = packet;
      invalid.phy_mode = RawCsiPhyMode::VHT;
      TEST_ASSERT_FALSE(service.offer_raw_packet(invalid));
      invalid = packet;
      invalid.ltf_type = RawCsiLtfType::LLTF;
      TEST_ASSERT_FALSE(service.offer_raw_packet(invalid));
      invalid = packet;
      invalid.driver_len -= 2U;
      TEST_ASSERT_FALSE(service.offer_raw_packet(invalid));
      TEST_ASSERT_TRUE(service.offer_raw_packet(packet));
    }
    std::memset(driver, 0, sizeof(driver));
    service.loop();
    TEST_ASSERT_EQUAL(1, g_httpd_mock.send_calls);
    if (usb) {
      TEST_ASSERT_TRUE(raw_usb_installed);
      TEST_ASSERT_EQUAL(sizeof(session.session_id), g_httpd_mock.sent_lengths[0]);
      TEST_ASSERT_EQUAL(0, std::memcmp(session.session_id, g_httpd_mock.sent_payloads[0], sizeof(session.session_id)));
      TEST_ASSERT_TRUE(http_bytes == raw_usb_bytes);
    } else {
      http_bytes.assign(reinterpret_cast<const char *>(g_httpd_mock.sent_payloads[0]), g_httpd_mock.sent_lengths[0]);
      const auto *frame = reinterpret_cast<const uint8_t *>(http_bytes.data());
      size_t remaining = http_bytes.size();
      for (const auto &layout : layouts) {
        const size_t frame_size = 60U + 88U + layout.length;
        TEST_ASSERT_TRUE(remaining >= frame_size);
        const auto *prefix = reinterpret_cast<const RawCsiHttpFramePrefix *>(frame);
        const auto *header = reinterpret_cast<const RawCsiRecordHeaderV9 *>(frame + 60U);
        TEST_ASSERT_EQUAL(9, prefix->record_version);
        TEST_ASSERT_EQUAL(88U + layout.length, prefix->record_len);
        TEST_ASSERT_EQUAL(2, header->base.channel_width);
        TEST_ASSERT_EQUAL(layout.length, header->base.csi_len_bytes);
        TEST_ASSERT_EQUAL(layout.bytes / 2U, header->base.num_subcarriers);
        TEST_ASSERT_EQUAL(layout.id, header->metadata.layout);
        const bool compact = layout.id == RAW_CSI_LAYOUT_HT40_COMPACT;
        TEST_ASSERT_EQUAL(compact ? 0x38U : 0x08U, header->base.flags);
        TEST_ASSERT_EQUAL(compact ? 0x17006485U : 0U, header->metadata.sig1);
        TEST_ASSERT_EQUAL(compact ? 0x4321U : 0U, header->metadata.sig2);
        TEST_ASSERT_EQUAL(layout.count, header->metadata.estimate_count);
        TEST_ASSERT_EQUAL(layout.count == 2U ? layout.bytes : 0U, header->metadata.estimate2_offset);
        std::memset(driver, layout.id, layout.length);
        driver[layout.length - 1U] = -25;
        TEST_ASSERT_EQUAL(0, std::memcmp(frame + 60U + 88U, driver, layout.length));
        frame += frame_size;
        remaining -= frame_size;
      }
      TEST_ASSERT_EQUAL(0U, remaining);
    }
    TEST_ASSERT_TRUE(service.stop_raw_session(RawCsiStopReason::REQUESTED));
    TEST_ASSERT_FALSE(raw_usb_installed);
  }
}
#endif

void test_raw_loopback_origin_survives_until_first_packet() {
  assert_raw_get_opens_automatic_session_and_emits_v2_frame("http://localhost:5173");
}

void test_raw_loopback_origin_is_sent_when_closed_before_first_packet() {
  httpd_mock_reset();
  EspIdfDirectHttpService service;
  TEST_ASSERT_TRUE(service.setup(config(), [](const auto &) { return std::string{"{}"}; }, {}));
  RawCsiSessionConfig session{};
  session.session_id[0] = 1U;
  accept_raw_open(&service, session);
  httpd_mock_set_header("Origin", "http://localhost:5173");
  httpd_req_t raw_request = request_for(2U, 9);
  TEST_ASSERT_EQUAL(ESP_OK, dispatch_request(&raw_request));
  service.loop();
  TEST_ASSERT_EQUAL(0, g_httpd_mock.send_calls);
  TEST_ASSERT_TRUE(service.stop_raw_session(RawCsiStopReason::REQUESTED));
  TEST_ASSERT_EQUAL(1, g_httpd_mock.send_calls);
  TEST_ASSERT_EQUAL_STRING("http://localhost:5173", g_httpd_mock.allow_origin);
  TEST_ASSERT_EQUAL(0U, g_httpd_mock.sent_lengths[0]);
}

enum class RawStopCase { FULL_FINAL_CHUNK, FULL_DATA_CHUNK, FAILED_DATA_CHUNK };

void check_raw_send_during_stop(RawStopCase scenario) {
  using Clock = std::chrono::steady_clock;
  esp_timer_mock::clock_us = []() -> int64_t {
    return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now().time_since_epoch()).count();
  };
  httpd_mock_reset();
  EspIdfDirectHttpService service;
  TEST_ASSERT_TRUE(service.setup(config(), [](const auto &) { return std::string{"{}"}; }, {}));
  RawCsiSessionConfig session{};
  session.session_id[0] = 1U;
  RawCsiStopReason reported = RawCsiStopReason::INTERNAL_ERROR;
  accept_raw_open(&service, session, [&](RawCsiStopReason reason) { reported = reason; });
  httpd_mock_set_header("Origin", "https://test.espectre.dev");
  int sockets[2];
  TEST_ASSERT_EQUAL(0, socketpair(AF_UNIX, SOCK_STREAM, 0, sockets));
  httpd_req_t request = request_for(2U, sockets[0]);
  TEST_ASSERT_EQUAL(ESP_OK, dispatch_request(&request));
  service.loop();

  // A full socket blocks even a five-byte HTTP terminator.
  const int flags = fcntl(sockets[0], F_GETFL, 0);
  TEST_ASSERT_TRUE(flags >= 0);
  TEST_ASSERT_EQUAL(0, fcntl(sockets[0], F_SETFL, flags | O_NONBLOCK));
  char filler[4096]{};
  size_t filled = 0;
  for (size_t size : {sizeof(filler), size_t{1}}) {
    ssize_t sent;
    while ((sent = send(sockets[0], filler, size, MSG_DONTWAIT)) > 0) filled += sent;
    TEST_ASSERT_TRUE(errno == EAGAIN || errno == EWOULDBLOCK);
  }
  TEST_ASSERT_EQUAL(0, fcntl(sockets[0], F_SETFL, flags));
  g_httpd_mock.send_to_socket = true;
  const auto start = Clock::now();
  if (scenario == RawStopCase::FULL_FINAL_CHUNK) {
    TEST_ASSERT_TRUE(service.stop_raw_session(RawCsiStopReason::REQUESTED));
  } else {
    struct SendGate {
      explicit SendGate(EspIdfDirectHttpService &owner) : service(owner) {}
      EspIdfDirectHttpService &service;
      std::atomic<bool> entered{false};
    } gate{service};
    g_httpd_mock.before_chunk_ctx = &gate;
    g_httpd_mock.before_chunk = [](void *ctx) {
      auto &gate = *static_cast<SendGate *>(ctx);
      gate.entered.store(true);
      while (gate.service.raw_diagnostics().active) std::this_thread::yield();
    };
    if (scenario == RawStopCase::FAILED_DATA_CHUNK) g_httpd_mock.send_result = ESP_FAIL;
    const int8_t csi[] = {1, -2};
    RawCsiPacketView packet{};
    packet.csi = csi;
    packet.csi_len = sizeof(csi);
    TEST_ASSERT_TRUE(service.offer_raw_packet(packet));
    bool stopped = false;
    std::thread stopper([&] {
      while (!gate.entered.load()) std::this_thread::yield();
      stopped = service.stop_raw_session(RawCsiStopReason::REQUESTED);
    });
    service.loop();
    stopper.join();
    TEST_ASSERT_TRUE(stopped);
    g_httpd_mock.before_chunk = nullptr;
  }
  // Allow host scheduler jitter. A data-socket timeout would take three seconds.
  TEST_ASSERT_TRUE(Clock::now() - start < std::chrono::milliseconds(500));
  service.loop();
  const bool failed = scenario == RawStopCase::FAILED_DATA_CHUNK;
  TEST_ASSERT_EQUAL(static_cast<int>(failed ? RawCsiStopReason::SLOW_CLIENT : RawCsiStopReason::REQUESTED),
                    static_cast<int>(reported));
  TEST_ASSERT_EQUAL(failed ? 1U : 0U, service.raw_diagnostics().raw_send_backpressure_total);
  TEST_ASSERT_EQUAL(scenario == RawStopCase::FULL_FINAL_CHUNK ? 0U : 1U, service.raw_diagnostics().raw_drop_total);
  TEST_ASSERT_EQUAL(1, g_httpd_mock.chunk_attempts);
  TEST_ASSERT_EQUAL(1, g_httpd_mock.async_complete_calls);
  size_t received = 0;
  ssize_t count;
  while ((count = recv(sockets[1], filler, sizeof(filler), MSG_DONTWAIT)) > 0) received += count;
  TEST_ASSERT_EQUAL(filled, received);
  TEST_ASSERT_EQUAL(0, count);
  close(sockets[0]);
  close(sockets[1]);
  esp_timer_mock::clock_us = nullptr;
}

void test_raw_stop_bounds_the_final_chunk_on_a_full_socket() {
  check_raw_send_during_stop(RawStopCase::FULL_FINAL_CHUNK);
}

void test_raw_stop_bounds_an_inflight_send_on_a_full_socket() {
  check_raw_send_during_stop(RawStopCase::FULL_DATA_CHUNK);
}

void test_raw_stop_preserves_a_concurrent_data_send_failure() {
  check_raw_send_during_stop(RawStopCase::FAILED_DATA_CHUNK);
}

void test_raw_sends_a_full_batch_without_pacing() {
  httpd_mock_reset();
  esp_timer_mock::reset(100000U, 0U);
  EspIdfDirectHttpService service;
  TEST_ASSERT_TRUE(service.setup(config(), [](const auto &) { return std::string{"{}"}; }, {}));
  RawCsiSessionConfig session{};
  session.device_id = 0x112233445566ULL;
  session.chip = RawCsiChipType::C3;
  session.session_id[0] = 1U;
  accept_raw_open(&service, session);

  httpd_mock_set_header("Origin", "https://espectre.dev");
  httpd_req_t raw_request = request_for(2U, 9);
  TEST_ASSERT_EQUAL(ESP_OK, dispatch_request(&raw_request));
  service.loop();

  const int8_t csi[] = {1, -2, 3, -4};
  RawCsiPacketView packet{};
  packet.csi = csi;
  packet.csi_len = sizeof(csi);
  packet.captured_at_us = 100000U;
  for (uint64_t index = 0U; index < ESPECTRE_RAW_CSI_BATCH_RECORDS; ++index) {
    packet.captured_at_us = 100000U + index;
    TEST_ASSERT_TRUE(service.offer_raw_packet(packet));
  }
  service.loop();
  TEST_ASSERT_EQUAL(1, g_httpd_mock.send_calls);
  const size_t frame_size = sizeof(RawCsiHttpFramePrefix) + sizeof(RawCsiRecordHeaderV8) + sizeof(csi);
  TEST_ASSERT_EQUAL(ESPECTRE_RAW_CSI_BATCH_RECORDS * frame_size, g_httpd_mock.sent_lengths[0]);
}

void test_second_raw_get_is_rejected_while_the_first_open_is_pending() {
  httpd_mock_reset();
  EspIdfDirectHttpService service;
  TEST_ASSERT_TRUE(service.setup(config(), [](const auto &) { return std::string{"{}"}; }, {}));
  RawCsiSessionConfig session{};
  session.session_id[0] = 7U;
  accept_raw_open(&service, session);

  httpd_mock_set_header("Origin", "https://espectre.dev");
  httpd_req_t first = request_for(2U, 9);
  TEST_ASSERT_EQUAL(ESP_OK, dispatch_request(&first));
  httpd_req_t second = request_for(2U, 10);
  TEST_ASSERT_EQUAL(ESP_FAIL, dispatch_request(&second));
  TEST_ASSERT_EQUAL_STRING("409 Conflict", g_httpd_mock.response_status);
  prepare_json("{\"enabled\":false}");
  httpd_req_t mutation = request_for_route(HTTP_PATCH, "/espectre/v1/sensing", 11);
  TEST_ASSERT_EQUAL(ESP_FAIL, dispatch_request(&mutation));
  TEST_ASSERT_EQUAL_STRING("409 Conflict", g_httpd_mock.response_status);
  TEST_ASSERT_FALSE(service.raw_diagnostics().active);
  TEST_ASSERT_FALSE(service.raw_diagnostics().binary_bound);
  service.loop();
  TEST_ASSERT_TRUE(service.raw_diagnostics().active);
  TEST_ASSERT_TRUE(service.raw_diagnostics().binary_bound);
}

void test_raw_ring_drops_new_record_and_accounts_every_offer() {
  httpd_mock_reset();
  esp_timer_mock::reset(100000U, 0U);
  EspIdfDirectHttpService service;
  TEST_ASSERT_TRUE(service.setup(config(), [](const auto &) { return std::string{"{}"}; }, {}));
  RawCsiSessionConfig session{};
  session.session_id[0] = 2U;
  accept_raw_open(&service, session);

  httpd_mock_set_header("Origin", "https://espectre.dev");
  httpd_req_t raw_request = request_for(2U, 9);
  TEST_ASSERT_EQUAL(ESP_OK, dispatch_request(&raw_request));
  service.loop();

  const int8_t csi[] = {1, -2, 3, -4};
  RawCsiPacketView packet{};
  packet.csi = csi;
  packet.csi_len = sizeof(csi);
  for (size_t index = 0U; index < ESPECTRE_RAW_CSI_QUEUE_DEPTH; ++index) {
    packet.captured_at_us = 100000U + index;
    TEST_ASSERT_TRUE(service.offer_raw_packet(packet));
  }
  TEST_ASSERT_FALSE(service.offer_raw_packet(packet));

  for (size_t drained = 0U; drained < ESPECTRE_RAW_CSI_QUEUE_DEPTH; drained += ESPECTRE_RAW_CSI_BATCH_RECORDS) {
    service.loop();
  }
  const auto next_chunk = g_httpd_mock.send_calls;
  packet.captured_at_us = 200000U;
  TEST_ASSERT_TRUE(service.offer_raw_packet(packet));
  service.loop();
  const RawCsiSessionDiagnostics diagnostics = service.raw_diagnostics();
  TEST_ASSERT_EQUAL(ESPECTRE_RAW_CSI_QUEUE_DEPTH + 1U, diagnostics.fresh_record_total);
  TEST_ASSERT_EQUAL(1U, diagnostics.raw_drop_total);
  TEST_ASSERT_EQUAL(diagnostics.stream_sequence,
                    diagnostics.fresh_record_total + diagnostics.raw_drop_total);
  const auto *prefix = reinterpret_cast<const RawCsiHttpFramePrefix *>(
      g_httpd_mock.sent_payloads[next_chunk]);
  TEST_ASSERT_EQUAL(ESPECTRE_RAW_CSI_QUEUE_DEPTH + 2U, prefix->stream_sequence);
}

void test_raw_session_has_no_bind_timeout() {
  httpd_mock_reset();
  esp_timer_mock::reset(100000U, 0U);
  EspIdfDirectHttpService service;
  RawCsiStopReason stopped_reason = RawCsiStopReason::INTERNAL_ERROR;
  TEST_ASSERT_TRUE(service.setup(config(), [](const auto &) { return std::string{"{}"}; }, {}));
  RawCsiSessionConfig session{};
  session.session_id[0] = 4U;
  TEST_ASSERT_TRUE(service.start_raw_session(
      session, [&stopped_reason](RawCsiStopReason reason) { stopped_reason = reason; }));

  esp_timer_mock::advance(5000000U);
  service.loop();
  TEST_ASSERT_TRUE(service.raw_diagnostics().active);
  TEST_ASSERT_EQUAL(static_cast<uint8_t>(RawCsiStopReason::INTERNAL_ERROR),
                    static_cast<uint8_t>(stopped_reason));
}

void test_raw_open_retries_binding_without_starting_capture_twice() {
  httpd_mock_reset();
  EspIdfDirectHttpService service;
  TEST_ASSERT_TRUE(service.setup(config(), [](const auto &) { return std::string("{}"); }, {}));
  RawCsiSessionConfig session{};
  session.session_id[0] = 1U;
  unsigned starts = 0U;
  unsigned stops = 0U;
  service.set_raw_session_requested_callback([&](std::string *) {
    ++starts;
    const bool started = service.start_raw_session(session, [&](RawCsiStopReason) { ++stops; });
    if (starts == 1U) g_freertos_fail_next_take = true;  // Fail the post-callback bind.
    return started;
  });
  httpd_mock_set_header("Origin", "https://espectre.dev");
  for (unsigned attempt = 1U; attempt <= 2U; ++attempt) {
    int sockets[2];
    TEST_ASSERT_EQUAL(0, socketpair(AF_UNIX, SOCK_STREAM, 0, sockets));
    httpd_req_t request = request_for(2U, sockets[0]);
    TEST_ASSERT_EQUAL(ESP_OK, dispatch_request(&request));
    service.loop();
    service.loop();
    TEST_ASSERT_EQUAL(attempt, starts);
    TEST_ASSERT_TRUE(service.raw_diagnostics().binary_bound);
    close(sockets[1]);
    service.loop();
    service.loop();
    TEST_ASSERT_FALSE(service.raw_diagnostics().active);
    TEST_ASSERT_EQUAL(attempt, stops);
    TEST_ASSERT_EQUAL(attempt, g_httpd_mock.async_complete_calls);
    close(sockets[0]);
  }
}

void test_empty_raw_session_closes_when_peer_disconnects() {
  httpd_mock_reset();
  EspIdfDirectHttpService service;
  TEST_ASSERT_TRUE(service.setup(config(), [](const DirectRequest &) { return std::string("{}"); }, {}));
  int sockets[2];
  TEST_ASSERT_EQUAL(0, socketpair(AF_UNIX, SOCK_STREAM, 0, sockets));
  RawCsiSessionConfig session{};
  session.session_id[0] = 1U;
  RawCsiStopReason stopped_reason = RawCsiStopReason::INTERNAL_ERROR;
  accept_raw_open(&service, session,
                  [&stopped_reason](RawCsiStopReason reason) { stopped_reason = reason; });
  httpd_mock_set_header("Origin", "https://espectre.dev");
  httpd_req_t raw_request = request_for(2U, sockets[0]);
  TEST_ASSERT_EQUAL(ESP_OK, dispatch_request(&raw_request));
  service.loop();
  TEST_ASSERT_TRUE(service.raw_diagnostics().active);
  // The raw socket outlives one TCP retransmission; other sockets keep 1 s.
  timeval send_timeout{};
  socklen_t send_timeout_len = sizeof(send_timeout);
  TEST_ASSERT_EQUAL(0, getsockopt(sockets[0], SOL_SOCKET, SO_SNDTIMEO, &send_timeout, &send_timeout_len));
  TEST_ASSERT_EQUAL(3, static_cast<int>(send_timeout.tv_sec));
  // An idle connected peer is not a failure, even when no CSI is available.
  service.loop();
  TEST_ASSERT_TRUE(service.raw_diagnostics().active);
  close(sockets[1]);
  service.loop();
  service.loop();
  TEST_ASSERT_FALSE(service.raw_diagnostics().active);
  TEST_ASSERT_EQUAL(static_cast<uint8_t>(RawCsiStopReason::RAW_DISCONNECTED),
                    static_cast<uint8_t>(stopped_reason));
  close(sockets[0]);
}

void test_raw_send_failure_accounts_batch_and_stops_slow_client() {
  httpd_mock_reset();
  esp_timer_mock::reset(100000U, 0U);
  int sockets[2];
  TEST_ASSERT_EQUAL(0, socketpair(AF_UNIX, SOCK_STREAM, 0, sockets));
  EspIdfDirectHttpService service;
  RawCsiStopReason stopped_reason = RawCsiStopReason::INTERNAL_ERROR;
  TEST_ASSERT_TRUE(service.setup(config(), [](const auto &) { return std::string{"{}"}; }, {}));
  RawCsiSessionConfig session{};
  session.session_id[0] = 3U;
  accept_raw_open(&service, session,
                  [&stopped_reason](RawCsiStopReason reason) { stopped_reason = reason; });
  httpd_mock_set_header("Origin", "https://espectre.dev");
  httpd_req_t raw_request = request_for(2U, sockets[0]);
  TEST_ASSERT_EQUAL(ESP_OK, dispatch_request(&raw_request));
  service.loop();

  const int8_t csi[] = {1, -2, 3, -4};
  RawCsiPacketView packet{};
  packet.csi = csi;
  packet.csi_len = sizeof(csi);
  TEST_ASSERT_TRUE(service.offer_raw_packet(packet));
  g_httpd_mock.send_result = ESP_FAIL;
  service.loop();
  const RawCsiSessionDiagnostics diagnostics = service.raw_diagnostics();
  TEST_ASSERT_FALSE(diagnostics.active);
  TEST_ASSERT_EQUAL(0U, diagnostics.fresh_record_total);
  TEST_ASSERT_EQUAL(1U, diagnostics.raw_drop_total);
  TEST_ASSERT_EQUAL(1U, diagnostics.raw_send_backpressure_total);
  TEST_ASSERT_EQUAL(diagnostics.stream_sequence,
                    diagnostics.fresh_record_total + diagnostics.raw_drop_total);
  TEST_ASSERT_EQUAL(static_cast<uint8_t>(RawCsiStopReason::SLOW_CLIENT),
                    static_cast<uint8_t>(stopped_reason));
  // Completing the async request alone leaves the peer waiting for more data.
  char byte = 0;
  TEST_ASSERT_EQUAL(0, recv(sockets[1], &byte, 1U, MSG_DONTWAIT));
  TEST_ASSERT_EQUAL(1, g_httpd_mock.async_complete_calls);
  close(sockets[0]);
  close(sockets[1]);
}

void test_raw_stop_closes_socket_when_final_chunk_fails() {
  httpd_mock_reset();
  int sockets[2];
  TEST_ASSERT_EQUAL(0, socketpair(AF_UNIX, SOCK_STREAM, 0, sockets));
  EspIdfDirectHttpService service;
  TEST_ASSERT_TRUE(service.setup(config(), [](const auto &) { return std::string{"{}"}; }, {}));
  RawCsiSessionConfig session{};
  session.session_id[0] = 3U;
  accept_raw_open(&service, session);
  httpd_mock_set_header("Origin", "https://espectre.dev");
  httpd_req_t raw_request = request_for(2U, sockets[0]);
  TEST_ASSERT_EQUAL(ESP_OK, dispatch_request(&raw_request));
  service.loop();

  g_httpd_mock.send_result = ESP_FAIL;
  TEST_ASSERT_TRUE(service.stop_raw_session(RawCsiStopReason::REQUESTED));
  char byte = 0;
  TEST_ASSERT_EQUAL(0, recv(sockets[1], &byte, 1U, MSG_DONTWAIT));
  TEST_ASSERT_EQUAL(1, g_httpd_mock.async_complete_calls);
  close(sockets[0]);
  close(sockets[1]);
}

void test_raw_stop_leaves_the_socket_open_when_the_final_chunk_succeeds() {
  httpd_mock_reset();
  int sockets[2];
  TEST_ASSERT_EQUAL(0, socketpair(AF_UNIX, SOCK_STREAM, 0, sockets));
  EspIdfDirectHttpService service;
  TEST_ASSERT_TRUE(service.setup(config(), [](const auto &) { return std::string{"{}"}; }, {}));
  RawCsiSessionConfig session{};
  session.session_id[0] = 3U;
  accept_raw_open(&service, session);
  httpd_mock_set_header("Origin", "https://espectre.dev");
  httpd_req_t raw_request = request_for(2U, sockets[0]);
  TEST_ASSERT_EQUAL(ESP_OK, dispatch_request(&raw_request));
  service.loop();

  g_httpd_mock.send_to_socket = true;
  TEST_ASSERT_TRUE(service.stop_raw_session(RawCsiStopReason::REQUESTED));
  char byte = 0;
  TEST_ASSERT_EQUAL(0, fcntl(sockets[0], F_GETFL, 0) & O_NONBLOCK);
  // The terminator reached the peer and the socket stays open.
  char terminator[5];
  TEST_ASSERT_EQUAL(5, recv(sockets[1], terminator, sizeof(terminator), MSG_DONTWAIT));
  TEST_ASSERT_EQUAL(0, std::memcmp(terminator, "0\r\n\r\n", sizeof(terminator)));
  TEST_ASSERT_EQUAL(-1, recv(sockets[1], &byte, 1U, MSG_DONTWAIT));
  TEST_ASSERT_EQUAL(1, g_httpd_mock.chunk_calls);
  TEST_ASSERT_EQUAL(1, g_httpd_mock.async_complete_calls);

  // The session keeps the send override; later requests get the default httpd error codes.
  TEST_ASSERT_TRUE(g_httpd_mock.send_override != nullptr);
  TEST_ASSERT_EQUAL(HTTPD_SOCK_ERR_INVALID, g_httpd_mock.send_override(&g_httpd_mock, sockets[0], nullptr, 1U, 0));
  const int flags = fcntl(sockets[0], F_GETFL, 0);
  TEST_ASSERT_EQUAL(0, fcntl(sockets[0], F_SETFL, flags | O_NONBLOCK));
  char filler[4096]{};
  while (send(sockets[0], filler, sizeof(filler), 0) > 0) {
  }
  while (send(sockets[0], filler, 1U, 0) > 0) {
  }
  TEST_ASSERT_EQUAL(HTTPD_SOCK_ERR_TIMEOUT, g_httpd_mock.send_override(&g_httpd_mock, sockets[0], filler, 1U, 0));
  close(sockets[1]);
  // Writing to a closed peer raises SIGPIPE on the host; the device has no signals.
  void (*previous)(int) = std::signal(SIGPIPE, SIG_IGN);
  TEST_ASSERT_EQUAL(HTTPD_SOCK_ERR_FAIL, g_httpd_mock.send_override(&g_httpd_mock, sockets[0], filler, 1U, 0));
  std::signal(SIGPIPE, previous);
  close(sockets[0]);
}

void test_raw_stop_accounts_records_accepted_but_not_sent() {
  httpd_mock_reset();
  EspIdfDirectHttpService service;
  TEST_ASSERT_TRUE(service.setup(config(), [](const auto &) { return std::string{"{}"}; }, {}));
  RawCsiSessionConfig session{};
  session.session_id[0] = 5U;
  TEST_ASSERT_TRUE(service.start_raw_session(session, {}));
  const int8_t csi[] = {1, -2, 3, -4};
  RawCsiPacketView packet{};
  packet.csi = csi;
  packet.csi_len = sizeof(csi);
  TEST_ASSERT_TRUE(service.offer_raw_packet(packet));
  TEST_ASSERT_TRUE(service.offer_raw_packet(packet));
  TEST_ASSERT_TRUE(service.offer_raw_packet(packet));
  TEST_ASSERT_TRUE(service.stop_raw_session(RawCsiStopReason::REQUESTED));
  const RawCsiSessionDiagnostics diagnostics = service.raw_diagnostics();
  TEST_ASSERT_EQUAL(0U, diagnostics.fresh_record_total);
  TEST_ASSERT_EQUAL(3U, diagnostics.raw_drop_total);
  TEST_ASSERT_EQUAL(3U, diagnostics.stream_sequence);
  TEST_ASSERT_EQUAL(diagnostics.stream_sequence,
                    diagnostics.fresh_record_total + diagnostics.raw_drop_total);
}

void test_raw_assigns_sequence_before_rejecting_an_invalid_offer() {
  httpd_mock_reset();
  EspIdfDirectHttpService service;
  TEST_ASSERT_TRUE(service.setup(config(), [](const auto &) { return std::string{"{}"}; }, {}));
  RawCsiSessionConfig session{};
  session.session_id[0] = 6U;
  TEST_ASSERT_TRUE(service.start_raw_session(session, {}));

  RawCsiPacketView invalid{};
  TEST_ASSERT_FALSE(service.offer_raw_packet(invalid));
  int8_t oversized[HT20_CSI_LEN + 2U]{};
  invalid.csi = oversized;
  invalid.csi_len = sizeof(oversized);
  TEST_ASSERT_FALSE(service.offer_raw_packet(invalid));
  const RawCsiSessionDiagnostics diagnostics = service.raw_diagnostics();
  TEST_ASSERT_EQUAL(2U, diagnostics.stream_sequence);
  TEST_ASSERT_EQUAL(0U, diagnostics.fresh_record_total);
  TEST_ASSERT_EQUAL(2U, diagnostics.raw_drop_total);
  TEST_ASSERT_EQUAL(diagnostics.stream_sequence,
                    diagnostics.fresh_record_total + diagnostics.raw_drop_total);
}

}  // namespace

int main() {
  espectre::test::begin_suite();
  RUN_TEST(test_idle_loop_does_not_allocate);
  RUN_TEST(test_raw_storage_failure_and_repeated_sessions_preserve_capacity);
  RUN_TEST(test_setup_registers_http_post_sse_raw_and_preflight);
  RUN_TEST(test_binary_upload_checks_origin_target_framing_and_rate_before_streaming);
  RUN_TEST(test_binary_upload_rejects_pending_raw_open_and_incomplete_body);
  RUN_TEST(test_setup_failure_releases_server_and_allows_retry);
  RUN_TEST(test_empty_and_oversized_application_responses_return_bounded_command_errors);
  RUN_TEST(test_incomplete_request_never_reaches_application_handler);
  RUN_TEST(test_sse_initial_send_failure_releases_the_client_slot);
  RUN_TEST(test_sse_open_lock_timeouts_release_all_pending_slots);
  RUN_TEST(test_destructor_does_not_dispatch_application_callbacks);
  RUN_TEST(test_shutdown_releases_the_client_count_callback_before_reuse);
  RUN_TEST(test_post_does_not_enqueue_after_shutdown_starts);
  RUN_TEST(test_sse_does_not_register_after_shutdown_starts);
  RUN_TEST(test_post_validates_origin_content_type_size_and_dispatches_on_loop);
  RUN_TEST(test_options_returns_private_network_cors_headers);
  RUN_TEST(test_post_distinguishes_queue_saturation_from_mutation_rate_limit);
  RUN_TEST(test_post_limits_total_request_rate_before_parsing);
  RUN_TEST(test_sensing_budget_delays_only_diagnostics_and_bounds_fifo_wait);
  RUN_TEST(test_frontend_routes_obey_read_mutation_and_raw_collection_policies);
  RUN_TEST(test_sse_limits_clients_frames_events_coalesces_and_heartbeats);
  RUN_TEST(test_sse_peer_close_is_not_a_send_failure);
  RUN_TEST(test_sse_queue_preserves_control_events_when_telemetry_fills_capacity);
  RUN_TEST(test_raw_open_rejection_releases_request_and_permits_retry);
  RUN_TEST(test_raw_open_preserves_rejection_across_bind_lock_timeout);
  RUN_TEST(test_sse_retries_backpressure_before_disconnect);
  RUN_TEST(test_deferred_post_completes_only_once);
  RUN_TEST(test_deferred_responses_survive_lock_timeouts_and_release_their_slots);
  RUN_TEST(test_discovery_releases_its_socket_and_other_resources_keep_alive);
  RUN_TEST(test_response_completion_runs_after_send_and_reports_delivery);
  RUN_TEST(test_raw_get_opens_automatic_session_and_emits_v2_frame);
  RUN_TEST(test_raw_classic_ht_smoothing_flags_are_v9_only);
  RUN_TEST(test_raw_v9_preserves_driver_bytes_and_rejects_incomplete_estimates);
#if CONFIG_ESPECTRE_RAW_USB_SERIAL_JTAG && (CONFIG_ESPECTRE_HT40_PAIRS_2G || CONFIG_ESPECTRE_HT40_PAIRS_5G)
  RUN_TEST(test_raw_ht40_v9_preserves_both_estimates_and_alignment_over_http_and_usb);
#endif
  RUN_TEST(test_raw_loopback_origin_survives_until_first_packet);
  RUN_TEST(test_raw_loopback_origin_is_sent_when_closed_before_first_packet);
  RUN_TEST(test_raw_stop_bounds_the_final_chunk_on_a_full_socket);
  RUN_TEST(test_raw_stop_bounds_an_inflight_send_on_a_full_socket);
  RUN_TEST(test_raw_stop_preserves_a_concurrent_data_send_failure);
  RUN_TEST(test_raw_sends_a_full_batch_without_pacing);
  RUN_TEST(test_second_raw_get_is_rejected_while_the_first_open_is_pending);
  RUN_TEST(test_raw_ring_drops_new_record_and_accounts_every_offer);
  RUN_TEST(test_raw_session_has_no_bind_timeout);
  RUN_TEST(test_raw_open_retries_binding_without_starting_capture_twice);
  RUN_TEST(test_empty_raw_session_closes_when_peer_disconnects);
  RUN_TEST(test_raw_send_failure_accounts_batch_and_stops_slow_client);
  RUN_TEST(test_raw_stop_closes_socket_when_final_chunk_fails);
  RUN_TEST(test_raw_stop_leaves_the_socket_open_when_the_final_chunk_succeeds);
  RUN_TEST(test_raw_stop_accounts_records_accepted_but_not_sent);
  RUN_TEST(test_raw_assigns_sequence_before_rejecting_an_invalid_offer);
  return espectre::test::end_suite();
}

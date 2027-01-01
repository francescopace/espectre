/*
 * ESPectre - HTTPS OTA Service
 *
 * Checks OTA manifests and applies HTTPS firmware updates.
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#include "espectre_sdk.h"
#include "ota_service_https.h"

#include <algorithm>
#include <cstring>
#include <memory>
#include <new>
#include <utility>

#include "esp_crt_bundle.h"
#include "esp_err.h"
#include "esp_http_client.h"
#include "esp_https_ota.h"
#include "esp_random.h"
#include "esp_system.h"
#include "esp_timer.h"
#include "ota_image_upload.h"
#include "ota_version.h"

namespace espectre {

namespace {

static const char *const TAG = "espectre.ota";
constexpr uint32_t kHttpTimeoutMs = 30000U;
constexpr uint32_t kPostSuccessDelayMs = 500U;
constexpr uint32_t kWorkerStackSize = 8192U;
constexpr UBaseType_t kWorkerPriority = 5U;
// GitHub Releases 302 responses include a multi-kilobyte Content-Security-Policy
// header and a JWT Location URL. The ESP-IDF default 512-byte HTTP buffer fails
// with "Out of buffer" / ESP_FAIL before the body is read.
constexpr int kHttpRxBufferBytes = 8192;
constexpr int kHttpTxBufferBytes = 1024;

void fill_https_client_config(esp_http_client_config_t *config, const char *url) {
  config->url = url;
  config->timeout_ms = static_cast<int>(kHttpTimeoutMs);
  config->crt_bundle_attach = esp_crt_bundle_attach;
  config->buffer_size = kHttpRxBufferBytes;
  config->buffer_size_tx = kHttpTxBufferBytes;
}

}  // namespace

esp_err_t HttpsOtaService::manifest_http_event_(esp_http_client_event_t *event) {
  auto *context = static_cast<ManifestBuffer *>(event->user_data);
  if (context == nullptr || event->event_id != HTTP_EVENT_ON_DATA ||
      event->data_len <= 0) {
    return ESP_OK;
  }
  if (context->error != nullptr) return ESP_FAIL;
  const size_t length = static_cast<size_t>(event->data_len);
  if (length > ManifestBuffer::kMaxBytes - context->length) {
    context->error = "manifest too large";
    return ESP_FAIL;
  }
  // Avoid string growth copying the catalog while TLS still occupies the heap.
  // Each allocation is small and fallible even when C++ exceptions are disabled.
  const char *data = static_cast<const char *>(event->data);
  for (size_t offset = 0U; offset < length;) {
    auto &chunk = context->chunks[context->length / ManifestBuffer::kChunkBytes];
    if (chunk == nullptr) {
      chunk.reset(new (std::nothrow) char[ManifestBuffer::kChunkBytes]);
      if (chunk == nullptr) {
        context->error = "insufficient memory for manifest";
        return ESP_FAIL;
      }
    }
    const size_t position = context->length % ManifestBuffer::kChunkBytes;
    const size_t count = std::min(length - offset, ManifestBuffer::kChunkBytes - position);
    std::memcpy(chunk.get() + position, data + offset, count);
    context->length += count;
    offset += count;
  }
  return ESP_OK;
}

HttpsOtaService::HttpsOtaService(const char *frontend, const char *chip, OtaReleaseChannel channel) {
  lock_ = xSemaphoreCreateMutex();
  worker_done_ = xSemaphoreCreateBinary();
  prepare_done_ = xSemaphoreCreateBinary();
  frontend_ = frontend != nullptr ? frontend : "";
  chip_ = chip != nullptr ? chip : "";
  if (channel == OtaReleaseChannel::PREVIEW) {
    default_channel_ = ESPECTRE_OTA_CHANNEL_PREVIEW;
  } else if (channel == OtaReleaseChannel::DEVELOP) {
    default_channel_ = ESPECTRE_OTA_CHANNEL_DEVELOP;
  } else {
    default_channel_ = ESPECTRE_OTA_CHANNEL_RELEASE;
  }
  status_.default_channel = default_channel_;
  status_.boot_id = esp_random();
  status_.channel = default_channel_;
  status_.manifest_url = espectre_ota_manifest_url(frontend_.c_str(), chip_.c_str(), default_channel_);
}

HttpsOtaService::~HttpsOtaService() { HttpsOtaService::shutdown(); }

void HttpsOtaService::shutdown() {
  shutdown_requested_.store(true, std::memory_order_release);
  if (prepare_done_ != nullptr) {
    xSemaphoreGive(prepare_done_);
  }

  bool worker_active = false;
  if (lock_ != nullptr) {
    xSemaphoreTake(lock_, portMAX_DELAY);
    worker_active = worker_active_;
    xSemaphoreGive(lock_);
  }
  if (worker_active && worker_done_ != nullptr) {
    // HTTP and OTA APIs are synchronous. Let their owner unwind normally so
    // client handles and TLS state are released before this service disappears.
    xSemaphoreTake(worker_done_, portMAX_DELAY);
  }

  if (lock_ != nullptr) {
    // A completion signal is posted while the worker still holds the mutex.
    // This barrier guarantees finish_worker_ has left the critical section
    // before the synchronization objects are destroyed.
    xSemaphoreTake(lock_, portMAX_DELAY);
    xSemaphoreGive(lock_);
    vSemaphoreDelete(lock_);
    lock_ = nullptr;
  }
  if (worker_done_ != nullptr) {
    vSemaphoreDelete(worker_done_);
    worker_done_ = nullptr;
  }
  if (prepare_done_ != nullptr) {
    vSemaphoreDelete(prepare_done_);
    prepare_done_ = nullptr;
  }
}

void HttpsOtaService::loop() {
  StatusCallback status_callback;
  PrepareForUpdateCallback prepare_callback;
  PrepareLocalCallback prepare_local;
  bool local = false;
  EspectreOtaStatus pending_status;
  bool deliver_status = false;
  bool prepare = false;

  if (lock_ == nullptr) {
    return;
  }
  xSemaphoreTake(lock_, portMAX_DELAY);
  prepare = prepare_callback_pending_;
  prepare_callback_pending_ = false;
  if (prepare) {
    local = prepare_local_;
    if (local) prepare_local = prepare_local_callback_;
    else prepare_callback = prepare_for_update_callback_;
  }
  const bool reboot = reboot_at_us_ != 0 && esp_timer_get_time() >= reboot_at_us_;
  if (reboot) reboot_at_us_ = 0;
  deliver_status = status_callback_pending_;
  status_callback_pending_ = false;
  if (deliver_status) {
    pending_status = pending_status_;
    status_callback = status_callback_;
  }
  xSemaphoreGive(lock_);

  if (prepare) {
    if (prepare_callback) prepare_callback();
    const bool accepted = !local || (prepare_local && prepare_local());
    xSemaphoreTake(lock_, portMAX_DELAY);
    prepare_accepted_ = accepted;
    xSemaphoreGive(prepare_done_);
    xSemaphoreGive(lock_);
  }
  if (deliver_status && status_callback) {
    status_callback(pending_status);
  }
  if (reboot) esp_restart();
}

bool HttpsOtaService::start_check(const std::string &current_version) {
  return start_check(current_version, std::string{});
}

bool HttpsOtaService::start_check(const std::string &current_version, const std::string &channel) {
  WorkerRequest request;
  request.action = WorkerAction::CHECK;
  request.current_version = current_version;
  request.channel = channel;
  return begin_request_(request);
}

bool HttpsOtaService::start_update(const std::string &current_version) {
  return start_update(current_version, std::string{});
}

bool HttpsOtaService::start_update(const std::string &current_version, const std::string &channel) {
  return start_update(current_version, channel, {}, {});
}

bool HttpsOtaService::start_update(const std::string &current_version, const std::string &channel,
                                    const std::string &expected_version, const std::string &install_action) {
  if (expected_version.empty() != install_action.empty() || (!expected_version.empty() && channel.empty())) {
    return false;
  }
  WorkerRequest request;
  request.action = WorkerAction::START_UPDATE;
  request.current_version = current_version;
  request.channel = channel;
  request.expected_version = expected_version;
  request.install_action = install_action;
  return begin_request_(request);
}

EspectreOtaStatus HttpsOtaService::status() const {
  if (!ensure_lock_()) {
    return status_;
  }
  xSemaphoreTake(lock_, portMAX_DELAY);
  const EspectreOtaStatus snapshot = status_;
  xSemaphoreGive(lock_);
  return snapshot;
}

void HttpsOtaService::set_status_callback(StatusCallback callback) {
  if (lock_ == nullptr) {
    return;
  }
  xSemaphoreTake(lock_, portMAX_DELAY);
  status_callback_ = std::move(callback);
  xSemaphoreGive(lock_);
}

void HttpsOtaService::set_prepare_for_update_callback(PrepareForUpdateCallback callback) {
  if (lock_ == nullptr) {
    return;
  }
  xSemaphoreTake(lock_, portMAX_DELAY);
  prepare_for_update_callback_ = std::move(callback);
  xSemaphoreGive(lock_);
}

void HttpsOtaService::set_prepare_local_callback(PrepareLocalCallback callback) {
#if ESPECTRE_HAS_LOCAL_OTA
  if (lock_ == nullptr || frontend_ != "native") return;
  xSemaphoreTake(lock_, portMAX_DELAY);
  prepare_local_callback_ = std::move(callback);
  status_.local_upload = static_cast<bool>(prepare_local_callback_);
  xSemaphoreGive(lock_);
#else
  (void)callback;
#endif
}

IOtaService::UploadResult HttpsOtaService::upload_image(
    size_t length, const std::string &sha256, const std::string &current_version,
    const ImageReader &read, std::string &error, const std::string &install_action) {
#if ESPECTRE_HAS_LOCAL_OTA
  if (!read || current_version.empty() || current_version == "unknown" || !status().local_upload) {
    error = "local upload unavailable";
    return UploadResult::REJECTED;
  }
  if (!reserve_worker_()) return UploadResult::BUSY;
  EspectreOtaStatus progress;
  progress.state = EspectreOtaState::DOWNLOADING;
  progress.busy = true;
  progress.current_version = current_version;
  progress.message = "receiving local image";
  update_status_(progress);

  UploadResult result = UploadResult::REJECTED;
  const auto prepare = [this, &result]() {
    if (request_prepare_for_update_(true)) return true;
    result = UploadResult::BUSY;
    return false;
  };
  if (install_local_ota_image(length, sha256, current_version, read, progress.target_version, error,
                              install_action, prepare)) {
    progress.state = EspectreOtaState::REBOOT_SCHEDULED;
    progress.message = "ota applied, rebooting";
    // Keep ownership through reboot. Return to HTTPD so it can acknowledge
    // the completed write before loop() restarts the device.
    update_status_(progress);
    xSemaphoreTake(lock_, portMAX_DELAY);
    reboot_at_us_ = esp_timer_get_time() + kPostSuccessDelayMs * 1000LL;
    xSemaphoreGive(lock_);
    result = UploadResult::ACCEPTED;
  }
  if (result != UploadResult::ACCEPTED) {
    set_error_status_(error, current_version, "", "", "", "");
  }
  finish_worker_();
  return result;
#else
  (void)length;
  (void)sha256;
  (void)current_version;
  (void)read;
  (void)install_action;
  error = "local upload requires signed OTA verification";
  return UploadResult::REJECTED;
#endif
}

void HttpsOtaService::worker_entry_(void *ctx) {
  std::unique_ptr<WorkerContext> context(static_cast<WorkerContext *>(ctx));
  if (context != nullptr && context->service != nullptr) {
    context->service->run_worker_(context->request);
    context->service->finish_worker_();
  }
  vTaskDelete(nullptr);
}

void HttpsOtaService::run_worker_(const WorkerRequest &request) {
  const std::string current_version = request.current_version.empty() ? "unknown" : request.current_version;
  const std::string channel = request.channel.empty() ? default_channel_ : request.channel;
  const std::string manifest_url = espectre_ota_manifest_url(frontend_.c_str(), chip_.c_str(), channel);
  ManifestInfo manifest;

  EspectreOtaStatus checking;
  checking.state = EspectreOtaState::CHECKING;
  checking.busy = true;
  checking.current_version = current_version;
  checking.channel = channel;
  checking.manifest_url = manifest_url;
  update_status_(checking);
  ESPECTRE_LOGI(TAG, "%s channel=%s url=%s", request.action == WorkerAction::CHECK ? "checking" : "updating",
           channel.c_str(), manifest_url.c_str());

  if (manifest_url.empty()) {
    set_error_status_("invalid ota channel", current_version, "", "", "", channel);
    return;
  }

  std::string error;
  bool manifest_loaded = false;
  {
    ManifestBuffer body;
    manifest_loaded = fetch_manifest_(manifest_url, &body, &error) &&
        parse_manifest_(body, channel, &manifest, &error);
  }
  if (!manifest_loaded) {
    set_error_status_(error.empty() ? "manifest fetch failed" : error, current_version, "", manifest_url, "",
                      channel);
    return;
  }

  const std::string &image_url = manifest.image_url;
  const std::string &target_version = manifest.version;
  const std::string action = ota_install_action(target_version, current_version);
  if (action.empty()) {
    set_error_status_("unrecognized or divergent firmware version", current_version, target_version,
                      manifest_url, image_url, channel);
    return;
  }
  // A snapshot can change after the operator reviews the offer. Never reuse
  // a confirmation for a different version or for a different operation.
  const bool confirmed = !request.expected_version.empty();
  if (confirmed && (request.expected_version != target_version || request.install_action != action)) {
    set_error_status_("OTA target or action changed, check again", current_version, target_version,
                      manifest_url, image_url, channel);
    return;
  }
  const bool available = action == "update" || action == "switch_channel";
  const bool allowed_without_confirmation = action == "update" ||
      (action == "switch_channel" && !request.channel.empty());
  if (request.action == WorkerAction::CHECK || (!confirmed && !allowed_without_confirmation)) {
    EspectreOtaStatus result;
    result.state = available ? EspectreOtaState::UPDATE_AVAILABLE : EspectreOtaState::UP_TO_DATE;
    result.current_version = current_version;
    result.target_version = target_version;
    result.channel = channel;
    result.manifest_url = manifest_url;
    result.image_url = image_url;
    result.install_action = action;
    result.update_available = available;
    if (action == "update") result.message = "update available";
    else if (action == "switch_channel") result.message = "channel switch available";
    else if (action == "downgrade") result.message = "downgrade requires confirmation";
    else result.message = "already up to date";
    update_status_(result);
    return;
  }
  if (image_url.empty()) {
    set_error_status_("missing image_url", current_version, target_version, manifest_url, image_url, channel);
    return;
  }

  if (!request_prepare_for_update_()) {
    if (!shutdown_requested_.load(std::memory_order_acquire)) {
      set_error_status_("frontend did not quiesce for ota", current_version, target_version,
                        manifest_url, image_url, channel);
    }
    return;
  }

  EspectreOtaStatus downloading;
  downloading.state = EspectreOtaState::DOWNLOADING;
  downloading.busy = true;
  downloading.current_version = current_version;
  downloading.target_version = target_version;
  downloading.channel = channel;
  downloading.manifest_url = manifest_url;
  downloading.image_url = image_url;
  downloading.update_available = available;
  downloading.message = "starting https ota";
  update_status_(downloading);
  ESPECTRE_LOGI(TAG, "downloading %s", image_url.c_str());

  esp_http_client_config_t http_config{};
  fill_https_client_config(&http_config, image_url.c_str());

  esp_https_ota_config_t ota_config{};
  ota_config.http_config = &http_config;

  // Rolling URLs can be replaced even between the catalog and image GETs.
  // Check the actual descriptor before writing, then let ESP-IDF verify and
  // select the signed image on finish.
  esp_https_ota_handle_t handle = nullptr;
  esp_err_t err = esp_https_ota_begin(&ota_config, &handle);
  if (err == ESP_OK) {
    esp_app_desc_t descriptor{};
    err = esp_https_ota_get_img_desc(handle, &descriptor);
    if (err == ESP_OK &&
        (!std::memchr(descriptor.version, 0, sizeof(descriptor.version)) ||
         target_version != descriptor.version ||
         (frontend_ == "native" && std::strncmp(descriptor.project_name, "espectre-native",
                                                sizeof(descriptor.project_name)) != 0))) {
      esp_https_ota_abort(handle);
      set_error_status_("OTA image does not match the catalog", current_version, target_version,
                        manifest_url, image_url, channel);
      return;
    }
    if (err == ESP_OK) {
      do {
        err = esp_https_ota_perform(handle);
      } while (err == ESP_ERR_HTTPS_OTA_IN_PROGRESS);
    }
    if (err == ESP_OK && esp_https_ota_is_complete_data_received(handle)) {
      err = esp_https_ota_finish(handle);
    } else {
      esp_https_ota_abort(handle);
      if (err == ESP_OK) err = ESP_FAIL;
    }
  }
  if (err != ESP_OK) {
    set_error_status_(esp_err_to_name(err), current_version, target_version, manifest_url, image_url, channel);
    return;
  }

  EspectreOtaStatus ready;
  ready.state = EspectreOtaState::REBOOT_SCHEDULED;
  ready.busy = false;
  ready.current_version = current_version;
  ready.target_version = target_version;
  ready.channel = channel;
  ready.manifest_url = manifest_url;
  ready.image_url = image_url;
  ready.update_available = false;
  ready.message = "ota applied, rebooting";
  ESPECTRE_LOGI(TAG, "ota applied, rebooting to %s", target_version.c_str());
  update_status_(ready);

  vTaskDelay(pdMS_TO_TICKS(kPostSuccessDelayMs));
  esp_restart();
}

bool HttpsOtaService::begin_request_(const WorkerRequest &request) {
  if (!request.channel.empty() && !espectre_ota_channel_accepted(request.channel)) {
    ESPECTRE_LOGW(TAG, "invalid ota channel: %s", request.channel.c_str());
    return false;
  }

  if (!reserve_worker_()) return false;

  auto *context = new (std::nothrow) WorkerContext{this, request};
  if (context == nullptr) {
    finish_worker_();
    return false;
  }

  if (xTaskCreate(&HttpsOtaService::worker_entry_,
                  "espectre_ota",
                  kWorkerStackSize,
                  context,
                  kWorkerPriority,
                  nullptr) != pdPASS) {
    delete context;
    finish_worker_();
    return false;
  }
  return true;
}

bool HttpsOtaService::reserve_worker_() {
  if (!ensure_lock_() || worker_done_ == nullptr || prepare_done_ == nullptr) return false;
  xSemaphoreTake(lock_, portMAX_DELAY);
  // A local failure must reach the loop so it can re-arm sensing before
  // another request replaces its pending status.
  const bool available = !shutdown_requested_.load(std::memory_order_acquire) &&
      !worker_active_ && !status_.busy && status_.state != EspectreOtaState::REBOOT_SCHEDULED &&
      !(status_callback_pending_ && status_.state == EspectreOtaState::ERROR && status_.channel.empty());
  if (available) {
    (void)xSemaphoreTake(worker_done_, 0);
    worker_active_ = true;
  }
  xSemaphoreGive(lock_);
  return available;
}

bool HttpsOtaService::ensure_lock_() const {
  return lock_ != nullptr;
}

void HttpsOtaService::finish_worker_() {
  if (lock_ != nullptr) {
    xSemaphoreTake(lock_, portMAX_DELAY);
    if (worker_done_ != nullptr) {
      xSemaphoreGive(worker_done_);
    }
    worker_active_ = false;
    xSemaphoreGive(lock_);
  } else if (worker_done_ != nullptr) {
    xSemaphoreGive(worker_done_);
  }
}

bool HttpsOtaService::request_prepare_for_update_(bool local) {
  if (lock_ == nullptr || prepare_done_ == nullptr) {
    return false;
  }
  (void)xSemaphoreTake(prepare_done_, 0);
  xSemaphoreTake(lock_, portMAX_DELAY);
  prepare_local_ = local;
  prepare_accepted_ = !local;
  prepare_callback_pending_ = true;
  xSemaphoreGive(lock_);

  // Direct shutdown joins HTTPD. If the frontend is already stopping,
  // cancel an unclaimed request instead of waiting for that same loop.
  const int64_t deadline = esp_timer_get_time() + 3000000LL;
  while (!shutdown_requested_.load(std::memory_order_acquire)) {
    if (xSemaphoreTake(prepare_done_, pdMS_TO_TICKS(100U)) == pdTRUE) {
      return prepare_accepted_ && !shutdown_requested_.load(std::memory_order_acquire);
    }
    if (local && esp_timer_get_time() >= deadline) {
      xSemaphoreTake(lock_, portMAX_DELAY);
      const bool cancelled = prepare_callback_pending_;
      prepare_callback_pending_ = false;
      xSemaphoreGive(lock_);
      if (cancelled) return false;
    }
  }
  return false;
}

void HttpsOtaService::update_status_(const EspectreOtaStatus &status) {
  EspectreOtaStatus normalized = status;
  normalized.default_channel = default_channel_;
  if (ensure_lock_()) {
    xSemaphoreTake(lock_, portMAX_DELAY);
    normalized.local_upload = status_.local_upload;
    normalized.boot_id = status_.boot_id;
    normalized.check_id = status_.check_id + (status.state == EspectreOtaState::CHECKING ? 1U : 0U);
    status_ = normalized;
    pending_status_ = normalized;
    status_callback_pending_ = true;
    xSemaphoreGive(lock_);
  } else {
    status_ = normalized;
  }
}

void HttpsOtaService::set_error_status_(const std::string &message,
                                        const std::string &current_version,
                                        const std::string &target_version,
                                        const std::string &manifest_url,
                                        const std::string &image_url,
                                        const std::string &channel) {
  EspectreOtaStatus status;
  status.state = EspectreOtaState::ERROR;
  status.busy = false;
  status.current_version = current_version;
  status.target_version = target_version;
  status.manifest_url = manifest_url;
  status.image_url = image_url;
  status.channel = channel;
  status.message = message;
  status.update_available = false;
  ESPECTRE_LOGE(TAG, "failed: %s channel=%s url=%s", message.c_str(), channel.c_str(),
           image_url.empty() ? manifest_url.c_str() : image_url.c_str());
  update_status_(status);
}

bool HttpsOtaService::fetch_manifest_(const std::string &url, ManifestBuffer *body, std::string *error) {
  if (body == nullptr) {
    return false;
  }
  *body = ManifestBuffer{};
  if (error != nullptr) error->clear();
  if (url.empty()) {
    if (error != nullptr) {
      *error = "empty url";
    }
    return false;
  }

  esp_http_client_config_t config{};
  fill_https_client_config(&config, url.c_str());
  config.event_handler = manifest_http_event_;
  config.user_data = body;

  esp_http_client_handle_t client = esp_http_client_init(&config);
  if (client == nullptr) {
    if (error != nullptr) {
      *error = "esp_http_client_init failed";
    }
    return false;
  }

  const esp_err_t err = esp_http_client_perform(client);
  const int status_code = esp_http_client_get_status_code(client);
  esp_http_client_cleanup(client);
  // ESP-IDF does not propagate ON_DATA errors from the callback.
  if (body->error != nullptr) {
    if (error != nullptr) *error = body->error;
    *body = ManifestBuffer{};
    return false;
  }
  if (err != ESP_OK) {
    if (error != nullptr && error->empty()) {
      *error = esp_err_to_name(err);
    }
    return false;
  }

  if (status_code < 200 || status_code >= 300) {
    if (error != nullptr) {
      *error = "manifest http status " + std::to_string(status_code);
    }
    return false;
  }

  return true;
}

bool HttpsOtaService::parse_manifest_(const ManifestBuffer &body, const std::string &channel,
                                     ManifestInfo *manifest, std::string *error) const {
  if (manifest == nullptr) return false;
  *manifest = {};
  const auto fail = [error](const char *message) {
    if (error != nullptr) *error = message;
    return false;
  };
  std::vector<JsonFieldView> fields;
  size_t offset = 0U;
  size_t length = body.size();
  const auto read_object = [&]() {
    return parse_json_object_views(body, offset, length, &fields, error);
  };
  const auto find = [](const std::vector<JsonFieldView> &values, const char *name) -> const JsonFieldView * {
    for (const auto &field : values) {
      if (field.name == name) return &field;
    }
    return nullptr;
  };
  const auto read_string = [&](const JsonFieldView *field, std::string *value) {
    return field != nullptr && field->type == JsonValueType::STRING &&
        parse_json_string_value(body, offset + field->begin, field->length, value, error);
  };
  if (!read_object()) return false;
  const auto *schema = find(fields, "schema_version");
  std::string published_channel;
  std::string target_version;
  if (schema == nullptr || schema->type != JsonValueType::NUMBER || schema->length != 1U ||
      body[schema->begin] != '1' || !read_string(find(fields, "channel"), &published_channel) ||
      published_channel != channel || !read_string(find(fields, "version"), &target_version) ||
      target_version.empty()) {
    return fail("invalid manifest metadata");
  }
  // Views refer to the received chunks; no contiguous catalog or subtree copies.
  const auto take_field = [&](const char *name, JsonValueType type) {
    const auto *field = find(fields, name);
    if (field == nullptr || field->type != type) return false;
    offset += field->begin;
    length = field->length;
    fields.clear();
    return true;
  };
  if (!take_field("frontends", JsonValueType::OBJECT) || !read_object() ||
      !take_field(frontend_.c_str(), JsonValueType::OBJECT) || !read_object() ||
      !take_field("artifacts", JsonValueType::ARRAY)) {
    return fail("missing frontend artifacts");
  }
  std::vector<std::vector<JsonFieldView>> artifacts;
  if (!parse_json_array_object_views(body, offset, length, &artifacts, error)) return false;
  std::string image_url;
  for (const auto &artifact : artifacts) {
    std::string chip;
    std::string build_type;
    if (!read_string(find(artifact, "chip"), &chip) || chip != chip_ ||
        !read_string(find(artifact, "build_type"), &build_type) || build_type != "ota") continue;
    std::string url;
    if (!read_string(find(artifact, "url"), &url) || url.compare(0, 8, "https://") != 0) {
      return fail("invalid ota image url");
    }
    if (!image_url.empty()) return fail("ambiguous ota image");
    image_url = std::move(url);
  }
  if (image_url.empty()) return fail("missing ota image for chip");
  manifest->version = std::move(target_version);
  manifest->image_url = std::move(image_url);
  return true;
}

}  // namespace espectre

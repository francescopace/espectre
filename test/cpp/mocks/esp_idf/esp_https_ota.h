/*
 * ESPectre - Mock esp_https_ota.h
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#pragma once

#include "esp_err.h"
#include "esp_http_client.h"
#include "esp_ota_ops.h"

#include <cstring>

struct esp_https_ota_config_t {
  const esp_http_client_config_t* http_config{nullptr};
};

inline esp_err_t g_esp_https_ota_result = ESP_OK;
inline int g_esp_https_ota_calls = 0;

constexpr esp_err_t ESP_ERR_HTTPS_OTA_IN_PROGRESS = 0x9001;
struct HttpsOtaMock {
  const char *version{"3.1.0"};
  const char *project{"espectre-native"};
  esp_err_t descriptor{ESP_OK}, perform{ESP_OK}, finish{ESP_OK};
  bool complete{true};
  int perform_calls{0}, abort_calls{0}, finish_calls{0};
};
inline HttpsOtaMock g_https_image;
using esp_https_ota_handle_t = HttpsOtaMock *;

inline esp_err_t esp_https_ota_begin(const esp_https_ota_config_t *, esp_https_ota_handle_t *handle) {
  g_esp_https_ota_calls++;
  if (g_esp_https_ota_result == ESP_OK) *handle = &g_https_image;
  return g_esp_https_ota_result;
}

inline esp_err_t esp_https_ota_get_img_desc(esp_https_ota_handle_t handle, esp_app_desc_t *out) {
  std::memcpy(out->version, handle->version, std::min(sizeof(out->version), std::strlen(handle->version)));
  std::memcpy(out->project_name, handle->project, std::min(sizeof(out->project_name), std::strlen(handle->project)));
  return handle->descriptor;
}

inline esp_err_t esp_https_ota_perform(esp_https_ota_handle_t handle) {
  return ++handle->perform_calls == 1 ? ESP_ERR_HTTPS_OTA_IN_PROGRESS : handle->perform;
}

inline bool esp_https_ota_is_complete_data_received(esp_https_ota_handle_t handle) { return handle->complete; }

inline esp_err_t esp_https_ota_finish(esp_https_ota_handle_t handle) {
  ++handle->finish_calls;
  return handle->finish;
}

inline esp_err_t esp_https_ota_abort(esp_https_ota_handle_t handle) {
  ++handle->abort_calls;
  return ESP_OK;
}

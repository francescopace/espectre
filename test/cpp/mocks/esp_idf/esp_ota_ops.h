/*
 * ESPectre - Host OTA partition and handle lifecycle
 *
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#pragma once

#include "esp_image_format.h"
#include <algorithm>
#include <cstddef>
#include <string>

constexpr uint32_t ESP_APP_DESC_MAGIC_WORD = 0xabcd5432;
constexpr size_t OTA_WITH_SEQUENTIAL_WRITES = 0xfffffffeU;
struct esp_app_desc_t {
  uint32_t magic_word, secure_version, reserved[2];
  char version[32], project_name[32];
  uint8_t remaining[176];
};
struct esp_partition_t { uint32_t address, size; };
using esp_ota_handle_t = uint32_t;

struct EspOtaMock {
  esp_partition_t running{0x20000, 0x10000}, slot{0x30000, 0x10000};
  bool missing_slot{false}, running_slot{false}, active{false};
  esp_err_t begin{ESP_OK}, write{ESP_OK}, end{ESP_OK}, verify{ESP_OK}, boot{ESP_OK};
  size_t begin_calls{0}, abort_calls{0}, end_calls{0}, boot_calls{0};
  size_t max_write{0};
  uint32_t image_len{0};
  std::string bytes;
};
inline EspOtaMock g_esp_ota;

inline const esp_partition_t *esp_ota_get_running_partition() { return &g_esp_ota.running; }
inline const esp_partition_t *esp_ota_get_next_update_partition(const esp_partition_t *) {
  if (g_esp_ota.missing_slot) return nullptr;
  return g_esp_ota.running_slot ? &g_esp_ota.running : &g_esp_ota.slot;
}

inline esp_err_t esp_ota_begin(const esp_partition_t *partition, size_t length, esp_ota_handle_t *handle) {
  auto &ota = g_esp_ota;
  ++ota.begin_calls;
  if (partition != &ota.slot || ota.active ||
      (length != OTA_WITH_SEQUENTIAL_WRITES && length > ota.slot.size)) return ESP_ERR_INVALID_ARG;
  if (ota.begin != ESP_OK) return ota.begin;
  ota.active = true;
  *handle = 1;
  ota.bytes.clear();
  return ESP_OK;
}

inline esp_err_t esp_ota_write(esp_ota_handle_t handle, const void *data, size_t size) {
  auto &ota = g_esp_ota;
  if (!ota.active || handle != 1 || size > ota.slot.size - ota.bytes.size()) return ESP_ERR_INVALID_ARG;
  if (ota.write != ESP_OK) return ota.write;
  ota.max_write = std::max(ota.max_write, size);
  ota.bytes.append(static_cast<const char *>(data), size);
  return ESP_OK;
}

inline esp_err_t esp_ota_abort(esp_ota_handle_t handle) {
  ++g_esp_ota.abort_calls;
  if (!g_esp_ota.active || handle != 1) return ESP_ERR_INVALID_ARG;
  g_esp_ota.active = false;
  return ESP_OK;
}

inline esp_err_t esp_ota_end(esp_ota_handle_t handle) {
  ++g_esp_ota.end_calls;
  if (!g_esp_ota.active || handle != 1) return ESP_ERR_INVALID_ARG;
  g_esp_ota.active = false;
  return g_esp_ota.end;
}

inline esp_err_t esp_image_verify(esp_image_load_mode_t mode, const esp_partition_pos_t *part,
                                  esp_image_metadata_t *metadata) {
  auto &ota = g_esp_ota;
  if (mode != ESP_IMAGE_VERIFY || part->offset != ota.slot.address || part->size != ota.bytes.size() ||
      ota.active || !ota.end_calls || ota.end != ESP_OK) return ESP_ERR_INVALID_ARG;
  metadata->image_len = ota.image_len ? ota.image_len : static_cast<uint32_t>(ota.bytes.size());
  return ota.verify;
}

inline esp_err_t esp_ota_set_boot_partition(const esp_partition_t *partition) {
  ++g_esp_ota.boot_calls;
  if (partition != &g_esp_ota.slot || g_esp_ota.active || !g_esp_ota.end_calls ||
      g_esp_ota.end != ESP_OK) return ESP_ERR_INVALID_ARG;
  return g_esp_ota.boot;
}

/*
 * ESPectre - Host image format and signed-length checks
 *
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#pragma once

#include "esp_err.h"

constexpr uint8_t ESP_IMAGE_HEADER_MAGIC = 0xe9;
constexpr uint8_t ESP_IMAGE_MAX_SEGMENTS = 16;
struct esp_image_header_t {
  uint8_t magic, segment_count;
  uint8_t reserved[10];
  uint16_t chip_id;
  uint8_t remaining[10];
};
struct esp_image_segment_header_t { uint32_t load_addr, data_len; };
struct esp_partition_pos_t { uint32_t offset, size; };
struct esp_image_metadata_t { uint32_t image_len; };
enum esp_image_load_mode_t { ESP_IMAGE_VERIFY };

inline esp_err_t esp_image_verify(esp_image_load_mode_t mode, const esp_partition_pos_t *part,
                                  esp_image_metadata_t *metadata);

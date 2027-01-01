/*
 * ESPectre - Local OTA image installation
 *
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#pragma once

#include "sdkconfig.h"

#if CONFIG_SECURE_SIGNED_ON_UPDATE_NO_SECURE_BOOT && CONFIG_SECURE_SIGNED_ON_UPDATE
#define ESPECTRE_HAS_LOCAL_OTA 1
#else
#define ESPECTRE_HAS_LOCAL_OTA 0
#endif

#if ESPECTRE_HAS_LOCAL_OTA
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <new>
#include <string>

#include "esp_idf_version.h"
#include "esp_image_format.h"
#include "esp_ota_ops.h"
#include "ota_version.h"
#if ESP_IDF_VERSION >= ESP_IDF_VERSION_VAL(6, 0, 0)
#include <psa/crypto.h>
#else
#include <mbedtls/sha256.h>
#endif

namespace espectre {
namespace ota_image_detail {

using Digest = std::array<uint8_t, 32>;

inline bool decode_sha256(const std::string &text, Digest &digest) {
  if (text.size() != digest.size() * 2U) return false;
  for (size_t i = 0; i < text.size(); ++i) {
    const char c = text[i];
    unsigned value;
    if (c >= '0' && c <= '9') value = c - '0';
    else if (c >= 'a' && c <= 'f') value = c - 'a' + 10U;
    else if (c >= 'A' && c <= 'F') value = c - 'A' + 10U;
    else return false;
    if (i % 2U == 0) digest[i / 2U] = static_cast<uint8_t>(value << 4U);
    else digest[i / 2U] |= static_cast<uint8_t>(value);
  }
  return true;
}

// Hash the actual upload, including padding and the signature. The ESP image
// digest covers a different byte range and cannot replace this check.
struct ImageHash {
#if ESP_IDF_VERSION >= ESP_IDF_VERSION_VAL(6, 0, 0)
  psa_hash_operation_t op = PSA_HASH_OPERATION_INIT;
  ~ImageHash() { psa_hash_abort(&op); }
  bool start() {
    return psa_crypto_init() == PSA_SUCCESS && psa_hash_setup(&op, PSA_ALG_SHA_256) == PSA_SUCCESS;
  }
  bool update(const uint8_t *data, size_t size) {
    return psa_hash_update(&op, data, size) == PSA_SUCCESS;
  }
  bool finish(Digest &digest) {
    size_t size = 0;
    return psa_hash_finish(&op, digest.data(), digest.size(), &size) == PSA_SUCCESS && size == digest.size();
  }
#else
  mbedtls_sha256_context ctx;
  ImageHash() { mbedtls_sha256_init(&ctx); }
  ~ImageHash() { mbedtls_sha256_free(&ctx); }
  bool start() { return mbedtls_sha256_starts(&ctx, 0) == 0; }
  bool update(const uint8_t *data, size_t size) { return mbedtls_sha256_update(&ctx, data, size) == 0; }
  bool finish(Digest &digest) { return mbedtls_sha256_finish(&ctx, digest.data()) == 0; }
#endif
};

struct AppPrefix {
  esp_image_header_t header;
  esp_image_segment_header_t first;
  esp_app_desc_t app;
};
static_assert(sizeof(AppPrefix) == sizeof(esp_image_header_t) + sizeof(esp_image_segment_header_t) +
              sizeof(esp_app_desc_t));

}  // namespace ota_image_detail

inline bool install_local_ota_image(size_t length, const std::string &sha256, const std::string &current_version,
                                    const std::function<int(char *, size_t)> &read,
                                    std::string &target_version, std::string &error,
                                    const std::string &install_action, const std::function<bool()> &prepare) {
  using namespace ota_image_detail;
  target_version.clear();
  error.clear();
  auto fail = [&](const char *why) { error = why; return false; };
  const esp_partition_t *slot = esp_ota_get_next_update_partition(nullptr);
  if (!slot || slot == esp_ota_get_running_partition()) return fail("no inactive OTA slot");
  if (length <= sizeof(AppPrefix) || length > slot->size) return fail("invalid OTA size");
  Digest expected{}, actual{};
  if (!decode_sha256(sha256, expected)) return fail("invalid SHA-256");
  constexpr size_t kChunk = 2048U;
  std::unique_ptr<uint8_t[]> buffer(new (std::nothrow) uint8_t[kChunk]);
  if (!buffer) return fail("no OTA buffer");
  auto receive = [&](size_t count) {
    size_t offset = 0;
    while (offset < count) {
      int n = read(reinterpret_cast<char *>(buffer.get() + offset), count - offset);
      if (n <= 0 || static_cast<size_t>(n) > count - offset) return false;
      offset += static_cast<size_t>(n);
    }
    return true;
  };
  AppPrefix prefix{};
  static_assert(sizeof(prefix) <= kChunk);
  if (!read || !receive(sizeof(prefix))) return fail("incomplete OTA header");
  std::memcpy(&prefix, buffer.get(), sizeof(prefix));
  if (prefix.header.magic != ESP_IMAGE_HEADER_MAGIC || prefix.header.chip_id != CONFIG_IDF_FIRMWARE_CHIP_ID ||
      prefix.header.segment_count == 0 || prefix.header.segment_count > ESP_IMAGE_MAX_SEGMENTS ||
      prefix.first.data_len < sizeof(prefix.app) || prefix.first.data_len > length - offsetof(AppPrefix, app) ||
      prefix.app.magic_word != ESP_APP_DESC_MAGIC_WORD ||
      std::strncmp(prefix.app.project_name, "espectre-native", sizeof(prefix.app.project_name)) != 0 ||
      !std::memchr(prefix.app.version, 0, sizeof(prefix.app.version))) return fail("invalid Native OTA image");
  const std::string version(prefix.app.version);
  const std::string action = ota_install_action(version, current_version);
  if (action.empty()) return fail("unrecognized or divergent firmware version");
  if (action == "downgrade" || action == "reinstall") {
    if (install_action != action) return fail("OTA version is not newer, confirmation required");
  } else if (!install_action.empty()) {
    return fail("unexpected OTA confirmation");
  }

  ImageHash hash;
  if (!hash.start()) return fail("SHA-256 unavailable");
  // Keep sensing active through header validation and version confirmation.
  if (!prepare || !prepare()) return fail("frontend unavailable for local upload");
  esp_ota_handle_t handle{};
  if (esp_ota_begin(slot, OTA_WITH_SEQUENTIAL_WRITES, &handle) != ESP_OK) return fail("OTA begin failed");
  auto abort = [&](const char *why) { esp_ota_abort(handle); return fail(why); };
  size_t count = sizeof(prefix);
  for (size_t remaining = length; remaining > 0;) {
    if (!hash.update(buffer.get(), count) || esp_ota_write(handle, buffer.get(), count) != ESP_OK)
      return abort("OTA write failed");
    remaining -= count;
    count = std::min(kChunk, remaining);
    if (!receive(count)) return abort("incomplete OTA image");
  }
  if (!hash.finish(actual) || actual != expected) return abort("OTA SHA-256 mismatch");

  // esp_ota_end verifies the signature and consumes the handle even on error.
  if (esp_ota_end(handle) != ESP_OK) return fail("OTA signature or image invalid");
  // Require the signed image to fill precisely the uploaded range, including
  // the V1 signature block or V2 signature sector. Reject any trailing bytes.
  const esp_partition_pos_t uploaded{slot->address, static_cast<uint32_t>(length)};
  esp_image_metadata_t metadata{};
  if (esp_image_verify(ESP_IMAGE_VERIFY, &uploaded, &metadata) != ESP_OK || metadata.image_len != length)
    return fail("OTA image length mismatch");
  if (esp_ota_set_boot_partition(slot) != ESP_OK) return fail("OTA boot selection failed");
  target_version = version;
  return true;
}

}  // namespace espectre
#endif  // ESPECTRE_HAS_LOCAL_OTA

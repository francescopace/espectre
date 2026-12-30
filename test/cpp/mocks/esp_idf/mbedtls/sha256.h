/*
 * ESPectre - Mock mbedtls/sha256.h
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#pragma once

#include <cstddef>
#include <vector>

#include <openssl/evp.h>

struct mbedtls_sha256_mock_state_t {
  int result{0};
  std::vector<unsigned char> input;
  size_t input_len{0U};
  int is224{-1};
  int call_count{0};
};

inline mbedtls_sha256_mock_state_t g_mbedtls_sha256_mock{};

inline int mbedtls_sha256(const unsigned char* input, size_t input_len,
                          unsigned char output[32], int is224) {
  g_mbedtls_sha256_mock.input.assign(input, input + input_len);
  g_mbedtls_sha256_mock.is224 = is224;
  g_mbedtls_sha256_mock.input_len = input_len;
  g_mbedtls_sha256_mock.call_count++;
  if (g_mbedtls_sha256_mock.result == 0 && output != nullptr) {
    unsigned int length = 0;
    return EVP_Digest(input, input_len, output, &length,
                      is224 ? EVP_sha224() : EVP_sha256(), nullptr) == 1 ? 0 : -1;
  }
  return g_mbedtls_sha256_mock.result;
}

struct mbedtls_sha256_context { std::vector<unsigned char> bytes; };
inline void mbedtls_sha256_init(mbedtls_sha256_context *ctx) { ctx->bytes.clear(); }
inline void mbedtls_sha256_free(mbedtls_sha256_context *ctx) { ctx->bytes.clear(); }
inline int mbedtls_sha256_starts(mbedtls_sha256_context *ctx, int is224) {
  ctx->bytes.clear();
  return is224 == 0 ? g_mbedtls_sha256_mock.result : -1;
}
inline int mbedtls_sha256_update(mbedtls_sha256_context *ctx, const unsigned char *data, size_t size) {
  ctx->bytes.insert(ctx->bytes.end(), data, data + size);
  return 0;
}
inline int mbedtls_sha256_finish(mbedtls_sha256_context *ctx, unsigned char output[32]) {
  return mbedtls_sha256(ctx->bytes.data(), ctx->bytes.size(), output, 0);
}

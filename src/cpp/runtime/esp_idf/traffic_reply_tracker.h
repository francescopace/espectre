/*
 * ESPectre - Managed IP traffic reply recognition
 *
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace espectre::detail {

// Owned by one traffic task. A reply is evidence of downlink traffic even
// when the Wi-Fi driver delivered no CSI. Keep no addresses or payloads.
class TrafficReplyTracker {
 public:
  // IDs advance on every attempt, including failures. Among the last 64
  // attempts, only successful sends can match, once and in any arrival order.
  void sent(uint16_t id, bool success) {
    latest_ = id;
    pending_ = (pending_ << 1U) | static_cast<uint64_t>(success);
  }

  // Changing the observation interval invalidates requests, but must not
  // discard framing on a TCP connection that remains open.
  void discard_requests() {
    pending_ = 0U;
    inspect_ = false;
  }

  // IP addresses are in network byte order. lwIP raw ICMP sockets include
  // the IPv4 header. The managed ping sends just the eight-byte echo header.
  bool echo_reply(const uint8_t *ip, size_t size, uint32_t source, uint32_t target,
                  uint16_t identifier) {
    if (source != target || size < 28U || (ip[0] >> 4U) != 4U || ip[9] != 1U ||
        std::memcmp(ip + 12U, &target, sizeof(target)) != 0) return false;
    const size_t header_size = (ip[0] & 15U) * 4U;
    if (header_size < 20U || header_size + 8U > size || be16_(ip + 2U) != header_size + 8U ||
        (be16_(ip + 6U) & 0x3FFFU) != 0U) return false;
    const uint8_t *echo = ip + header_size;
    return echo[0] == 0U && echo[1] == 0U && be16_(echo + 4U) == identifier &&
           consume_(be16_(echo + 6U));
  }

  bool dns_datagram(const uint8_t *data, size_t size, uint32_t source, uint32_t target,
                    uint16_t source_port) {
    return source == target && source_port == 53U && dns_reply_(data, size);
  }

  // Only called on the TCP stream connected to the configured resolver.
  // A read may split the length prefix or contain several DNS messages.
  // Save just the ID and flags and count a response at its last byte.
  uint32_t dns_stream(const uint8_t *data, size_t size) {
    uint32_t replies = 0U;
    while (size != 0U) {
      if (offset_ < 2U) {
        if (offset_ == 0U) inspect_ = pending_ != 0U;
        length_ = static_cast<uint16_t>((length_ << 8U) | *data++);
        ++offset_;
        --size;
      } else {
        // Skip the body in one step. With tracking off, read only the length.
        const size_t chunk = std::min<size_t>(size, length_ + 2U - offset_);
        if (inspect_ && offset_ < 5U) {
          std::memcpy(prefix_ + (offset_ - 2U), data, std::min<size_t>(chunk, 5U - offset_));
        }
        data += chunk;
        offset_ += chunk;
        size -= chunk;
      }
      if (offset_ == static_cast<uint32_t>(length_) + 2U) {
        if (inspect_ && dns_reply_(prefix_, length_)) ++replies;
        offset_ = 0U;
        length_ = 0U;
      }
    }
    return replies;
  }

 private:
  static uint16_t be16_(const uint8_t *p) {
    return static_cast<uint16_t>((uint16_t{p[0]} << 8U) | p[1]);
  }

  bool consume_(uint16_t id) {
    const uint16_t age = static_cast<uint16_t>(latest_ - id);
    if (age >= 64U) return false;
    const uint64_t bit = uint64_t{1} << age;
    if ((pending_ & bit) == 0U) return false;
    pending_ &= ~bit;
    return true;
  }

  bool dns_reply_(const uint8_t *header, size_t size) {
    return size >= 12U && (header[2] & 0x80U) != 0U && consume_(be16_(header));
  }

  uint64_t pending_{0U};
  uint16_t latest_{0U};
  uint16_t length_{0U};
  uint32_t offset_{0U};
  uint8_t prefix_[3]{};
  bool inspect_{false};
};

}  // namespace espectre::detail

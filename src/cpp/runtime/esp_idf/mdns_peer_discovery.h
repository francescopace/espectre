/*
 * ESPectre - Internal mDNS hooks for peer discovery
 *
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#pragma once

#include <array>
#include <cstdint>

namespace espectre::detail {

inline constexpr char kPeerService[] = "_espectre";
inline constexpr char kPeerProtocol[] = "_tcp";

// The mDNS task can pass instance labels to the current browse only. Zero
// disables parsing, and a packet spanning two searches keeps its old token.
uint32_t peer_browse_generation();
void observe_peer_ptr(uint32_t generation, const std::array<char, 64> &instance, uint32_t ttl);

// Owner task only. Drain searches that outlived their client. An owned
// responder frees its remaining active searches itself in mdns_free().
void drain_peer_queries(bool stopping_responder = false);

}  // namespace espectre::detail

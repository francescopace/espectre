/*
 * ESPectre - ESP-IDF Peer Discovery Service
 *
 * A bounded DNS-SD browse with asynchronous resolution of missing records.
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#pragma once

#include "runtime/peer_discovery.h"

/// @cond INTERNAL
// Only private members use mDNS handles; consumers need no mDNS headers.
typedef struct mdns_result_s mdns_result_t;
typedef struct mdns_search_once_s mdns_search_once_t;
/// @endcond

namespace espectre {

/**
 * IPeerDiscoveryService over the ESP-IDF mDNS component, searching for
 * `_espectre._tcp` services.
 *
 * Requires an initialized mDNS responder, such as MdnsDiscoveryService.
 * The mDNS receiver serves one peer search at a time across all instances.
 * After shutdown(), keep the responder running and call loop() while
 * active() to drain any queries that outlasted the shutdown wait.
 */
class EspIdfPeerDiscoveryService final : public IPeerDiscoveryService {
 public:
  ~EspIdfPeerDiscoveryService() override;

  void set_local_candidate(PeerDiscoveryCandidate candidate) override;
  void set_wifi_ready(bool ready) override;
  bool ready() const override;
  bool active() const override;
  bool start(Completion completion) override;
  void loop() override;
  void shutdown() override;

 private:
  struct Query {
    mdns_search_once_t *handle{nullptr};
    mdns_result_t *results{nullptr};
    bool finished{false};

    bool take(uint32_t wait_ms, mdns_result_t **out);
  };

  struct Lookup {
    size_t candidate{0U};
    uint16_t type{0U};
    Query query{};
  };

  void collect_(mdns_result_t *results);
  void resolve_();
  void finish_();

  Query search_{};
  uint32_t browse_generation_{0U};
  bool browse_truncated_{false};
  std::vector<PeerDiscoveryCandidate> candidates_;
  std::vector<Lookup> lookups_;
  Completion completion_{};
  PeerDiscoveryCandidate local_candidate_{};
  int64_t started_us_{0};
  int64_t deadline_us_{0};
  bool timed_out_{false};
  bool wifi_ready_{false};
};

}  // namespace espectre

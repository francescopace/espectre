/*
 * ESPectre - ESP-IDF Peer Discovery Service
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#include "peer_discovery_service_esp_idf.h"
#include "direct_wifi_snapshot_esp_idf.h"
#include "mdns_peer_discovery.h"
#include "runtime/pending_event.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <utility>

#include "core/espectre_log.h"
#include <esp_netif.h>
#include <esp_timer.h>
#include <mdns.h>

namespace espectre {

namespace {

[[maybe_unused]] const char *const TAG = "espectre.peers";
constexpr const char *kStaNetifKey = "WIFI_STA_DEF";
constexpr size_t kMaxRawResults = ESPECTRE_PEER_DISCOVERY_MAX_DEVICES * 2U;
// All incomplete instances share this budget, including A queries that depend on SRV.
constexpr uint32_t kResolveBudgetMs = 1200U;
constexpr uint32_t kLookupTimeoutMs = 500U;
constexpr size_t kConcurrentLookups = 4U;

bool equal_dns_text(const char *left, const char *right) {
  if (left == nullptr || right == nullptr) return false;
  const auto fold = [](unsigned char c) { return c >= 'A' && c <= 'Z' ? c + ('a' - 'A') : c; };
  while (*left != '\0' && *right != '\0') {
    if (fold(*left++) != fold(*right++)) return false;
  }
  return *left == *right;
}

std::string text(const char *value, size_t maximum) {
  if (value == nullptr) {
    return {};
  }
  const size_t length = strnlen(value, maximum + 1U);
  return length <= maximum ? std::string(value, length) : std::string{};
}

std::string txt_value(const mdns_result_t *result, const char *key, size_t maximum) {
  if (result == nullptr || result->txt == nullptr || key == nullptr) {
    return {};
  }
  for (size_t index = 0U; index < result->txt_count; ++index) {
    if (!equal_dns_text(result->txt[index].key, key)) {
      continue;
    }
    // A valueless first occurrence still masks later duplicates.
    if (result->txt[index].value == nullptr) return {};
    const size_t length = result->txt_value_len != nullptr
                              ? static_cast<size_t>(result->txt_value_len[index])
                              : strnlen(result->txt[index].value, maximum + 1U);
    if (length > maximum) {
      return {};
    }
    return std::string(result->txt[index].value, length);
  }
  return {};
}

void copy_txt(const mdns_result_t *result, PeerDiscoveryCandidate &candidate) {
  candidate.device_id = txt_value(result, "device_id", 16U);
  candidate.mac_address = txt_value(result, "mac_address", 17U);
  candidate.name = txt_value(result, "name", 63U);
  candidate.frontend = txt_value(result, "frontend", 16U);
  candidate.txt_version = txt_value(result, "txtvers", 8U);
  candidate.protocol_version = txt_value(result, "protovers", 8U);
  candidate.transport = txt_value(result, "transport", 8U);
  candidate.path = txt_value(result, "path", 64U);
  candidate.firmware = txt_value(result, "firmware", 48U);
  candidate.chip = txt_value(result, "chip", 16U);
  candidate.capabilities = txt_value(result, "capabilities", 128U);
}

void copy_ipv4(const mdns_result_t *result, PeerDiscoveryCandidate &candidate) {
  for (auto *address = result->addr; address != nullptr; address = address->next) {
    if (address->addr.type == ESP_IPADDR_TYPE_V4) {
      candidate.ipv4_addresses.push_back(address->addr.u_addr.ip4.addr);
    }
  }
}

// One receive hook serves the process. Allocate only during a browse, and
// transfer the buffer to the owner before doing any resolution or allocation.
struct InstanceLabel {
  std::array<char, 64> name{};
  bool withdrawn{false};
};
struct PtrBrowse {
  std::vector<InstanceLabel> labels;
  bool truncated{false};
};
detail::PendingEventLock browse_lock;
std::atomic<uint32_t> active_browse{0U};
// Odd tokens cannot wrap to the reserved inactive value of zero.
uint32_t next_browse{1U};
PtrBrowse ptr_browse;

// Only one scan can own the process-wide mDNS receiver. If a client is
// destroyed before its search finishes, retain at most one batch until
// the responder loop (or the next client) can reclaim it without waiting.
enum class ScanState { IDLE, RUNNING, RETIRED, DRAINING };
std::atomic<ScanState> scan_state{ScanState::IDLE};
struct RetiredQuery {
  mdns_search_once_t *handle{nullptr};
  bool finished{false};
};
std::array<RetiredQuery, kConcurrentLookups> retired_queries{};

uint32_t begin_browse() {
  ScanState expected = ScanState::IDLE;
  if (!scan_state.compare_exchange_strong(expected, ScanState::RUNNING)) return 0U;
  PtrBrowse next;
  next.labels.reserve(kMaxRawResults);
  std::lock_guard<detail::PendingEventLock> lock(browse_lock);
  const uint32_t generation = next_browse;
  next_browse += 2U;
  ptr_browse = std::move(next);
  active_browse = generation;
  return generation;
}

PtrBrowse end_browse(uint32_t &generation) {
  std::lock_guard<detail::PendingEventLock> lock(browse_lock);
  if (generation == 0U || generation != active_browse) return {};
  active_browse = 0U;
  generation = 0U;
  return std::move(ptr_browse);
}

uint32_t remaining_ms(int64_t deadline_us) {
  return static_cast<uint32_t>(std::max<int64_t>(0, deadline_us - esp_timer_get_time()) / 1000LL);
}

}  // namespace

uint32_t detail::peer_browse_generation() { return active_browse.load(); }

void detail::observe_peer_ptr(uint32_t generation, const std::array<char, 64> &instance, uint32_t ttl) {
  std::lock_guard<PendingEventLock> lock(browse_lock);
  if (generation == 0U || generation != active_browse) return;
  auto &labels = ptr_browse.labels;
  const auto found = std::find_if(labels.begin(), labels.end(), [&](const auto &label) {
    return equal_dns_text(label.name.data(), instance.data());
  });
  if (found != labels.end()) {
    found->withdrawn = ttl == 0U;
  } else if (labels.size() < kMaxRawResults) {
    labels.push_back({instance, ttl == 0U});
  } else {
    ptr_browse.truncated = true;
  }
}

void detail::drain_peer_queries(bool stopping_responder) {
  if (scan_state.load() != ScanState::RETIRED) return;
  ScanState expected = ScanState::RETIRED;
  if (!scan_state.compare_exchange_strong(expected, ScanState::DRAINING)) return;
  bool pending = false;
  for (auto &query : retired_queries) {
    if (query.handle == nullptr) continue;
    mdns_result_t *results = nullptr;
    if (!query.finished && mdns_query_async_get_results(query.handle, 0U, &results, nullptr)) {
      mdns_query_results_free(results);
      query.finished = true;
    }
    if ((query.finished && mdns_query_async_delete(query.handle) == ESP_OK) || stopping_responder) {
      query = {};
    } else {
      pending = true;
    }
  }
  scan_state = pending ? ScanState::RETIRED : ScanState::IDLE;
}

bool EspIdfPeerDiscoveryService::Query::take(uint32_t wait_ms, mdns_result_t **out) {
  // The result semaphore can be consumed only once. Keep both the handle
  // and its results across a failed delete, and retry only the delete.
  if (!finished) finished = mdns_query_async_get_results(handle, wait_ms, &results, nullptr);
  if (!finished || mdns_query_async_delete(handle) != ESP_OK) return false;
  *out = results;
  *this = {};
  return true;
}

EspIdfPeerDiscoveryService::~EspIdfPeerDiscoveryService() {
  shutdown();
  if (!active()) return;
  size_t count = 0U;
  const auto retire = [&count](const Query &query) {
    if (query.handle == nullptr) return;
    if (query.finished) mdns_query_results_free(query.results);
    retired_queries[count++] = {query.handle, query.finished};
  };
  // The initial search and the bounded lookup batch never overlap.
  retire(search_);
  for (const auto &lookup : lookups_) retire(lookup.query);
  scan_state = ScanState::RETIRED;
}

void EspIdfPeerDiscoveryService::set_local_candidate(PeerDiscoveryCandidate candidate) {
  local_candidate_ = std::move(candidate);
}

void EspIdfPeerDiscoveryService::set_wifi_ready(bool ready) {
  wifi_ready_ = ready;
  if (!ready) {
    completion_ = {};
    if (browse_generation_ != 0U) end_browse(browse_generation_);
  }
}

bool EspIdfPeerDiscoveryService::ready() const {
  return wifi_ready_ && !active() && scan_state.load() == ScanState::IDLE;
}

bool EspIdfPeerDiscoveryService::active() const { return search_.handle != nullptr || !lookups_.empty(); }

bool EspIdfPeerDiscoveryService::start(Completion completion) {
  detail::drain_peer_queries();
  if (!ready() || !completion) {
    return false;
  }
  browse_generation_ = begin_browse();
  if (browse_generation_ == 0U) return false;
  browse_truncated_ = false;
  search_.handle = mdns_query_async_new(nullptr, detail::kPeerService, detail::kPeerProtocol, MDNS_TYPE_PTR,
                                        ESPECTRE_PEER_DISCOVERY_TIMEOUT_MS, kMaxRawResults, nullptr);
  if (search_.handle == nullptr) {
    end_browse(browse_generation_);
    scan_state = ScanState::IDLE;
    ESPECTRE_LOGW(TAG, "Failed to start peer DNS-SD query");
    return false;
  }
  completion_ = std::move(completion);
  started_us_ = esp_timer_get_time();
  deadline_us_ = started_us_ + (ESPECTRE_PEER_DISCOVERY_TIMEOUT_MS + kResolveBudgetMs) * 1000LL;
  timed_out_ = false;
  return true;
}

void EspIdfPeerDiscoveryService::collect_(mdns_result_t *results) {
  const auto browse = end_browse(browse_generation_);
  browse_truncated_ = browse.truncated;
  candidates_.reserve(ESPECTRE_PEER_DISCOVERY_MAX_DEVICES);
  for (auto *result = results; result != nullptr; result = result->next) {
    if (!equal_dns_text(result->service_type, detail::kPeerService) ||
        !equal_dns_text(result->proto, detail::kPeerProtocol)) {
      continue;
    }
    if (std::any_of(browse.labels.begin(), browse.labels.end(), [&](const auto &label) {
          return label.withdrawn && equal_dns_text(label.name.data(), result->instance_name);
        })) continue;
    const size_t index = candidates_.size();
    auto &candidate = candidates_.emplace_back();
    candidate.instance = text(result->instance_name, 63U);
    candidate.hostname = text(result->hostname, 63U);
    candidate.port = result->port;
    copy_txt(result, candidate);
    copy_ipv4(result, candidate);

    // PTR answers can omit additional records. Never replace a present but
    // invalid TXT record or combine an address with a different SRV target.
    if (candidate.instance.empty()) continue;
    if (result->hostname == nullptr || result->hostname[0] == '\0') {
      candidate.ipv4_addresses.clear();
      lookups_.push_back({index, MDNS_TYPE_SRV});
    } else if (!candidate.hostname.empty() && candidate.port != 0U && candidate.ipv4_addresses.empty()) {
      lookups_.push_back({index, MDNS_TYPE_A});
    }
    if (result->txt_count == 0U) lookups_.push_back({index, MDNS_TYPE_TXT});
  }

  const auto default_instance = "ESPectre " + local_candidate_.device_id;
  for (const auto &label : browse.labels) {
    if (label.withdrawn || equal_dns_text(local_candidate_.instance.c_str(), label.name.data()) ||
        (!local_candidate_.device_id.empty() && equal_dns_text(default_instance.c_str(), label.name.data())) ||
        std::any_of(candidates_.begin(), candidates_.end(), [&](const auto &candidate) {
          return equal_dns_text(candidate.instance.c_str(), label.name.data());
        })) continue;
    if (candidates_.size() >= kMaxRawResults) {
      browse_truncated_ = true;
      break;
    }
    const size_t index = candidates_.size();
    candidates_.emplace_back().instance = label.name.data();
    lookups_.push_back({index, MDNS_TYPE_SRV});
    lookups_.push_back({index, MDNS_TYPE_TXT});
  }
}

void EspIdfPeerDiscoveryService::resolve_() {
  size_t running = 0U;
  for (auto &lookup : lookups_) {
    if (lookup.query.handle == nullptr) continue;
    mdns_result_t *result = nullptr;
    if (!lookup.query.take(0U, &result)) {
      ++running;
      continue;
    }
    if (!completion_) {
      mdns_query_results_free(result);
      continue;
    }
    auto &candidate = candidates_[lookup.candidate];
    // ESP-IDF returns standalone TXT records without the instance name.
    // The query handle binds them to the instance we asked for.
    bool need_address = false;
    if (result == nullptr) {
      timed_out_ = true;
    } else if (lookup.type == MDNS_TYPE_A) {
      if (equal_dns_text(result->hostname, candidate.hostname.c_str())) copy_ipv4(result, candidate);
    } else if (result->instance_name == nullptr ||
               equal_dns_text(result->instance_name, candidate.instance.c_str())) {
      if (lookup.type == MDNS_TYPE_TXT) {
        copy_txt(result, candidate);
      } else {
        candidate.hostname = text(result->hostname, 63U);
        candidate.port = result->port;
        copy_ipv4(result, candidate);
        need_address = !candidate.hostname.empty() && candidate.ipv4_addresses.empty();
      }
    }
    mdns_query_results_free(result);
    lookup.type = need_address ? MDNS_TYPE_A : 0U;
  }

  for (auto &lookup : lookups_) {
    if (!completion_ || running == kConcurrentLookups) break;
    if (lookup.query.handle != nullptr || lookup.type == 0U) continue;
    const uint32_t timeout = std::min(kLookupTimeoutMs, remaining_ms(deadline_us_));
    if (timeout == 0U) {
      timed_out_ = true;
      lookup.type = 0U;
      continue;
    }
    const auto &candidate = candidates_[lookup.candidate];
    const bool address = lookup.type == MDNS_TYPE_A;
    lookup.query.handle = mdns_query_async_new(address ? candidate.hostname.c_str() : candidate.instance.c_str(),
                                               address ? nullptr : detail::kPeerService,
                                               address ? nullptr : detail::kPeerProtocol,
                                               lookup.type, timeout, 1U, nullptr);
    if (lookup.query.handle != nullptr) {
      ++running;
    } else {
      lookup.type = 0U;
    }
  }
  if (running == 0U) lookups_.clear();
}

void EspIdfPeerDiscoveryService::loop() {
  if (!active()) {
    detail::drain_peer_queries();
    return;
  }
  if (search_.handle != nullptr) {
    mdns_result_t *results = nullptr;
    if (search_.take(0U, &results)) {
      if (completion_) collect_(results);
      mdns_query_results_free(results);
    }
  }
  if (!lookups_.empty()) resolve_();
  // The mDNS task can finish after the deadline. Deliver partial results once,
  // then keep polling late handles solely to release them safely.
  if (!active()) {
    scan_state = ScanState::IDLE;
    finish_();
  } else if (completion_ && remaining_ms(deadline_us_) == 0U) {
    timed_out_ = true;
    finish_();
  }
}

void EspIdfPeerDiscoveryService::shutdown() {
  set_wifi_ready(false);
  if (!active()) return;
  // ESP-IDF can delete a search only after completion. Share one wait budget
  // across all handles, allowing for the mDNS timer tick and action dispatch.
  const int64_t query_deadline = search_.handle != nullptr ? deadline_us_ - kResolveBudgetMs * 1000LL : deadline_us_;
  const auto drain = [query_deadline](Query &query) {
    if (query.handle == nullptr) return;
    mdns_result_t *results = nullptr;
    if (query.take(remaining_ms(query_deadline + 200000LL), &results)) mdns_query_results_free(results);
  };
  drain(search_);
  // Leave overdue handles owned and active for a subsequent loop or shutdown.
  for (auto &lookup : lookups_) drain(lookup.query);
  lookups_.erase(std::remove_if(lookups_.begin(), lookups_.end(), [](const Lookup &lookup) {
    return lookup.query.handle == nullptr;
  }), lookups_.end());
  candidates_.clear();
  if (!active()) scan_state = ScanState::IDLE;
}

void EspIdfPeerDiscoveryService::finish_() {
  if (browse_generation_ != 0U) end_browse(browse_generation_);
  auto candidates = std::move(candidates_);
  Completion completion = std::move(completion_);
  completion_ = {};
  if (!wifi_ready_ || !completion) return;
  const int64_t elapsed_us = std::max<int64_t>(0, esp_timer_get_time() - started_us_);
  const uint32_t elapsed_ms = static_cast<uint32_t>(elapsed_us / 1000LL);
  esp_netif_ip_info_t ip_info{};
  esp_netif_t *netif = esp_netif_get_handle_from_ifkey(kStaNetifKey);
  const bool have_ip = netif != nullptr && esp_netif_get_ip_info(netif, &ip_info) == ESP_OK;
  if (have_ip && !local_candidate_.device_id.empty()) {
    PeerDiscoveryCandidate local_candidate = local_candidate_;
    local_candidate.ipv4_addresses = {ip_info.ip.addr};
    local_candidate.mac_address = read_direct_station_mac_address();
    candidates.push_back(std::move(local_candidate));
  }
  auto snapshot = validate_peer_discovery_candidates(
      candidates, have_ip ? ip_info.ip.addr : 0U, have_ip ? ip_info.netmask.addr : 0U, elapsed_ms, timed_out_);
  snapshot.truncated |= browse_truncated_;
  completion(std::move(snapshot));
}

}  // namespace espectre

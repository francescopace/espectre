/*
 * ESPectre - Traffic Generator Service Implementation
 *
 * One task owns pacing, socket draining, and local send-error recovery.
 * Protocol backends encode and send one socket or raw Wi-Fi packet.
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#include "traffic_generator_service.h"

#include <algorithm>
#include <cerrno>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>

#ifdef ESP_PLATFORM
#include "lwip/tcp.h"
#else
#include <netinet/tcp.h>
#endif

#include "esp_netif.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "core/espectre_log.h"
#include "csi_frame_identity.h"
#include "runtime/mac_address_helpers.h"
#include "sdkconfig.h"
#include "lwip/inet.h"
#include "lwip/sockets.h"
#include "sta_socket_helpers.h"
#include "task_scheduling_config.h"
#include "wifi_tx_rate.h"
#if CONFIG_IDF_TARGET_ESP32C5
#include "traffic_reply_tracker.h"
#endif

namespace espectre {

namespace {

static const char *const TAG = "TrafficGen";

constexpr uint8_t DNS_QUERY_TEMPLATE[] = {
    0x00, 0x00, 0x01, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x01,
};
// Expedited Forwarding asks Wi-Fi/WMM queues to favor latency over aggregation.
// Gateways may ignore it, so failure to apply the socket option is non-fatal.
constexpr int SENSING_IP_TOS = 46 << 2;

struct __attribute__((packed)) IcmpEchoHeader {
  uint8_t type;
  uint8_t code;
  uint16_t checksum;
  uint16_t identifier;
  uint16_t sequence;
};

uint16_t internet_checksum(const void *data, size_t len) {
  const auto *bytes = static_cast<const uint8_t *>(data);
  uint32_t sum = 0U;
  while (len >= 2U) {
    sum += (static_cast<uint16_t>(bytes[0]) << 8U) | static_cast<uint16_t>(bytes[1]);
    bytes += 2;
    len -= 2U;
  }
  if (len == 1U) {
    sum += static_cast<uint16_t>(bytes[0]) << 8U;
  }
  while ((sum >> 16U) != 0U) {
    sum = (sum & 0xFFFFU) + (sum >> 16U);
  }
  return static_cast<uint16_t>(~sum);
}

class TrafficProtocol {
 public:
  // The DNS transaction ID or ICMP sequence number of the last attempt.
  uint16_t request_id{0U};
  virtual ~TrafficProtocol() = default;
  virtual const char *name() const = 0;
  virtual bool uses_socket() const { return true; }
  virtual int socket_type() const = 0;
  virtual int socket_protocol() const = 0;
  virtual uint16_t destination_port() const = 0;
  virtual bool connection_oriented() const { return false; }
  virtual ssize_t send_packet(int sock, const sockaddr_in &destination) = 0;
};

class DnsTcpTrafficProtocol final : public TrafficProtocol {
 public:
  const char *name() const override { return "dns_tcp"; }
  int socket_type() const override { return SOCK_STREAM; }
  int socket_protocol() const override { return IPPROTO_TCP; }
  uint16_t destination_port() const override { return 53U; }
  bool connection_oriented() const override { return true; }

  ssize_t send_packet(int sock, const sockaddr_in &destination) override {
    (void)destination;
    uint8_t frame[TRAFFIC_DNS_TCP_FRAME_SIZE];
    const size_t frame_len = build_dns_tcp_query_frame(++request_id, frame, sizeof(frame));
    const ssize_t sent = send(sock, frame, frame_len, MSG_DONTWAIT);
    if (sent >= 0 && static_cast<size_t>(sent) != frame_len) {
      errno = EIO;
      return -1;
    }
    return sent;
  }
};

class DnsUdpTrafficProtocol final : public TrafficProtocol {
 public:
  const char *name() const override { return "dns"; }
  int socket_type() const override { return SOCK_DGRAM; }
  int socket_protocol() const override { return IPPROTO_UDP; }
  uint16_t destination_port() const override { return 53U; }

  ssize_t send_packet(int sock, const sockaddr_in &destination) override {
    uint8_t query[TRAFFIC_DNS_QUERY_PAYLOAD_SIZE];
    const size_t query_len = build_dns_query_payload(++request_id, query, sizeof(query));
    return sendto(sock,
                  query,
                  query_len,
                  0,
                  reinterpret_cast<const sockaddr *>(&destination),
                  sizeof(destination));
  }
};

class IcmpTrafficProtocol final : public TrafficProtocol {
 public:
  explicit IcmpTrafficProtocol(uint16_t identifier) : identifier_(identifier) {}

  const char *name() const override { return "ping"; }
  int socket_type() const override { return SOCK_RAW; }
  int socket_protocol() const override { return IPPROTO_ICMP; }
  uint16_t destination_port() const override { return 0U; }

  ssize_t send_packet(int sock, const sockaddr_in &destination) override {
    IcmpEchoHeader packet{};
    packet.type = 8U;
    packet.identifier = htons(identifier_);
    packet.sequence = htons(++request_id);
    packet.checksum = htons(internet_checksum(&packet, sizeof(packet)));
    return sendto(sock,
                  &packet,
                  sizeof(packet),
                  0,
                  reinterpret_cast<const sockaddr *>(&destination),
                  sizeof(destination));
  }

 private:
  uint16_t identifier_{0U};
};

class WifiRawTrafficProtocol final : public TrafficProtocol {
 public:
  WifiRawTrafficProtocol(const uint8_t *frame, size_t length) : frame_(frame), length_(length) {}

  const char *name() const override { return RUNTIME_TRAFFIC_GENERATOR_MODE_WIFI_RAW_NAME; }
  bool uses_socket() const override { return false; }
  int socket_type() const override { return 0; }
  int socket_protocol() const override { return 0; }
  uint16_t destination_port() const override { return 0U; }

  ssize_t send_packet(int sock, const sockaddr_in &destination) override {
    (void)sock;
    (void)destination;
    // Arm before the send: the ACK callback can run before esp_wifi_80211_tx() returns.
    CsiAckCredit &ack_credit = csi_station_ack_credit();
    ack_credit.arm(static_cast<uint32_t>(esp_timer_get_time()));
    const esp_err_t err = esp_wifi_80211_tx(WIFI_IF_STA, frame_, length_, true);
    if (err == ESP_OK) return length_;
    ack_credit.clear();
    // Preserve the shared pacing and memory-pressure backoff policy.
    errno = err == ESP_ERR_NO_MEM ? ENOMEM : EIO;
    return -1;
  }

 private:
  const uint8_t *frame_;
  size_t length_;
};

TrafficProtocol &select_traffic_protocol(TrafficGeneratorMode mode,
                                         DnsTcpTrafficProtocol &dns_tcp,
                                         DnsUdpTrafficProtocol &dns_udp,
                                         IcmpTrafficProtocol &ping,
                                         WifiRawTrafficProtocol &wifi_raw) {
  switch (mode) {
    case TrafficGeneratorMode::PING:
      return ping;
    case TrafficGeneratorMode::DNS:
      return dns_udp;
    case TrafficGeneratorMode::DNS_TCP:
      return dns_tcp;
    case TrafficGeneratorMode::WIFI_RAW:
      return wifi_raw;
    default:
      return ping;
  }
}

const char *generator_traffic_mode_name(TrafficGeneratorMode mode) {
  switch (mode) {
    case TrafficGeneratorMode::PING:
      return "ping";
    case TrafficGeneratorMode::DNS:
      return "dns";
    case TrafficGeneratorMode::DNS_TCP:
      return "dns_tcp";
    case TrafficGeneratorMode::WIFI_RAW:
      return RUNTIME_TRAFFIC_GENERATOR_MODE_WIFI_RAW_NAME;
    default:
      return "ping";
  }
}

int create_protocol_socket(const TrafficProtocol &protocol) {
  const int sock = socket(AF_INET, protocol.socket_type(), protocol.socket_protocol());
  if (sock < 0) {
    ESPECTRE_LOGE(TAG, "Failed to create %s socket (errno=%d)", protocol.name(), errno);
    return -1;
  }

  if (!bind_socket_to_sta_interface(sock, TAG, protocol.name())) {
    ESPECTRE_LOGW(TAG, "Continuing without explicit %s socket binding", protocol.name());
  }
  const int sensing_tos = SENSING_IP_TOS;
  if (setsockopt(sock, IPPROTO_IP, IP_TOS, &sensing_tos,
                 sizeof(sensing_tos)) != 0) {
    ESPECTRE_LOGW(TAG, "Failed to mark %s traffic as low-latency (errno=%d)",
             protocol.name(), errno);
  }
  if (protocol.connection_oriented()) {
    const int enabled = 1;
    if (setsockopt(sock, IPPROTO_TCP, TCP_NODELAY, &enabled, sizeof(enabled)) != 0) {
      ESPECTRE_LOGW(TAG, "Failed to disable Nagle for %s traffic (errno=%d)",
               protocol.name(), errno);
    }
  }
  const int flags = fcntl(sock, F_GETFL, 0);
  if (flags < 0 || fcntl(sock, F_SETFL, flags | O_NONBLOCK) < 0) {
    ESPECTRE_LOGW(TAG, "Failed to set %s socket non-blocking (errno=%d)", protocol.name(), errno);
  }
  return sock;
}

enum class SocketDrainResult {
  READY,
  PEER_CLOSED,
  ERROR,
};

constexpr uint8_t MAX_DRAINED_PACKETS_PER_SEND = 16U;

template <typename Receive>
SocketDrainResult drain_socket(Receive receive) {
  uint8_t buffer[128];
  // The raw ICMP socket can receive replies as fast as the generator sends.
  // Bound each drain so a backlog cannot monopolize the single-core C3 (or a
  // frontend loop sharing the same core). Remaining replies are consumed on
  // the next paced iteration.
  for (uint8_t drained = 0U; drained < MAX_DRAINED_PACKETS_PER_SEND; ++drained) {
    const ssize_t received = receive(buffer, sizeof(buffer));
    if (received > 0) {
      continue;
    }
    if (received == 0) {
      return SocketDrainResult::PEER_CLOSED;
    }
    if (errno == EAGAIN || errno == EWOULDBLOCK) {
      return SocketDrainResult::READY;
    }
    return SocketDrainResult::ERROR;
  }
  return SocketDrainResult::READY;
}

enum class TcpConnectionState {
  DISCONNECTED,
  CONNECTING,
  CONNECTED,
};

TcpConnectionState start_tcp_connect(int sock, const sockaddr_in &destination) {
  if (connect(sock,
              reinterpret_cast<const sockaddr *>(&destination),
              sizeof(destination)) == 0 || errno == EISCONN) {
    return TcpConnectionState::CONNECTED;
  }
  if (errno == EINPROGRESS || errno == EALREADY) {
    return TcpConnectionState::CONNECTING;
  }
  return TcpConnectionState::DISCONNECTED;
}

TcpConnectionState poll_tcp_connect(int sock) {
  fd_set write_fds;
  fd_set error_fds;
  FD_ZERO(&write_fds);
  FD_ZERO(&error_fds);
  FD_SET(sock, &write_fds);
  FD_SET(sock, &error_fds);
  timeval timeout{};
  const int ready = select(sock + 1, nullptr, &write_fds, &error_fds, &timeout);
  if (ready == 0) {
    return TcpConnectionState::CONNECTING;
  }
  if (ready < 0) {
    return TcpConnectionState::DISCONNECTED;
  }

  int socket_error = 0;
  socklen_t error_len = sizeof(socket_error);
  if (getsockopt(sock, SOL_SOCKET, SO_ERROR, &socket_error, &error_len) != 0 ||
      socket_error != 0) {
    if (socket_error != 0) {
      errno = socket_error;
    }
    return TcpConnectionState::DISCONNECTED;
  }
  return TcpConnectionState::CONNECTED;
}

}  // namespace

// The CSI matcher lives outside the Micro-ESPectre traffic component. Keep this
// singleton with the generator, which is the component that always links it.
CsiAckCredit &csi_station_ack_credit() {
  static CsiAckCredit credit;
  return credit;
}

size_t build_dns_query_payload(uint16_t transaction_id,
                               uint8_t *buffer,
                               size_t buffer_len) {
  if (buffer == nullptr || buffer_len < TRAFFIC_DNS_QUERY_PAYLOAD_SIZE) {
    return 0U;
  }
  std::memcpy(buffer, DNS_QUERY_TEMPLATE, sizeof(DNS_QUERY_TEMPLATE));
  buffer[0] = static_cast<uint8_t>(transaction_id >> 8U);
  buffer[1] = static_cast<uint8_t>(transaction_id & 0xFFU);
  return TRAFFIC_DNS_QUERY_PAYLOAD_SIZE;
}

size_t build_dns_tcp_query_frame(uint16_t transaction_id,
                                 uint8_t *buffer,
                                 size_t buffer_len) {
  if (buffer == nullptr || buffer_len < TRAFFIC_DNS_TCP_FRAME_SIZE) {
    return 0U;
  }
  buffer[0] = 0U;
  buffer[1] = static_cast<uint8_t>(TRAFFIC_DNS_QUERY_PAYLOAD_SIZE);
  (void)build_dns_query_payload(transaction_id,
                                buffer + 2U,
                                buffer_len - 2U);
  return TRAFFIC_DNS_TCP_FRAME_SIZE;
}

size_t build_null_data_frame(const uint8_t *bssid, const uint8_t *station_mac,
                             uint8_t *buffer, size_t buffer_len, bool direct_peer) {
  const size_t length = direct_peer ? TRAFFIC_NULL_DATA_PEER_FRAME_SIZE : TRAFFIC_NULL_DATA_FRAME_SIZE;
  if (bssid == nullptr || station_mac == nullptr || buffer == nullptr ||
      buffer_len < length || is_zero_mac_address(bssid) ||
      is_zero_mac_address(station_mac) || std::memcmp(bssid, station_mac, 6U) == 0 || ((bssid[0] | station_mac[0]) & 0x01U) != 0U) return 0U;
  std::memset(buffer, 0, length);
  buffer[0] = 0x48U;  // Non-QoS Null Data, protocol version zero.
  buffer[1] = direct_peer ? 0x00U : 0x01U;  // AP traffic uses ToDS; peer traffic stays direct.
  std::memcpy(buffer + 4U, bssid, 6U);
  std::memcpy(buffer + 10U, station_mac, 6U);
  if (direct_peer) std::memset(buffer + 16U, 0xFF, 6U);
  else std::memcpy(buffer + 16U, bssid, 6U);
  // ESP-IDF supplies the sequence number and FCS.
  return length;
}

bool traffic_target_mac_is_station(const std::string &target) {
  uint8_t destination[6]{};
  uint8_t station[6]{};
  return target != "auto" && parse_unicast_mac_address(target, destination) &&
         esp_wifi_get_mac(WIFI_IF_STA, station) == ESP_OK &&
         std::memcmp(destination, station, sizeof(station)) == 0;
}

TrafficGeneratorService::~TrafficGeneratorService() {
  // The worker dereferences this object until it exits, so wait for it however
  // long its socket call takes. Owners that restart sensing keep the generator
  // alive across restarts and never reach this wait on their loop.
  stop();
  while (!reap_stopped_task_()) {
    vTaskDelay(pdMS_TO_TICKS(100));
  }
}

#if CONFIG_IDF_TARGET_ESP32C5
bool TrafficGeneratorService::track_csi_traffic_replies(bool enabled) {
  // The owner is the only writer. Changing the epoch invalidates outstanding
  // requests even if tracking is disabled and re-enabled between two sends.
  const uint32_t epoch = reply_tracking_epoch_.load(std::memory_order_relaxed);
  if (((epoch & 1U) != 0U) != enabled) {
    reply_tracking_epoch_.store(epoch + 1U, std::memory_order_relaxed);
  }
  return true;
}

uint32_t TrafficGeneratorService::csi_traffic_reply_count() const {
  return reply_count_.load(std::memory_order_relaxed);
}
#endif

void TrafficGeneratorService::apply_init_() {
  target_addr_ = 0U;
  mode_ = staged_mode_;
  target_mac_ = staged_target_mac_;
  icmp_identifier_ = static_cast<uint16_t>(reinterpret_cast<uintptr_t>(this));
  target_pps_ = staged_target_pps_;
  current_rate_pps_.store(staged_target_pps_, std::memory_order_relaxed);
  resume();
  reset_runtime_state_();
  init_pending_ = false;

  ESPECTRE_LOGD(TAG,
           "Traffic generator initialized (target=%" PRIu32 " CSI pps, mode=%s)",
           target_pps_,
           generator_traffic_mode_name(mode_));
}

bool TrafficGeneratorService::set_target_mac(const std::string &target) {
  uint8_t mac[6]{};
  if (target != "auto" && !parse_unicast_mac_address(target, mac)) return false;
  staged_target_mac_ = target;
  init_pending_ = true;
  return true;
}

void TrafficGeneratorService::init(uint32_t target_pps, TrafficGeneratorMode mode) {
  // A worker that is still exiting keeps the mode, rate, and identifier it
  // copied at start. start() and loop() apply this once that worker is gone.
  staged_target_pps_ = target_pps;
  staged_mode_ = mode;
  init_pending_ = true;
  if (is_quiescent() && !restart_pending_) {
    apply_init_();
  }
}

bool TrafficGeneratorService::start(uint32_t target_addr) {
  if (is_running()) {
    return true;
  }
  const uint32_t pps = init_pending_ ? staged_target_pps_ : target_pps_;
  const TrafficGeneratorMode mode = init_pending_ ? staged_mode_ : mode_;
  if (pps == 0U || (mode != TrafficGeneratorMode::WIFI_RAW && target_addr == 0U)) {
    ESPECTRE_LOGE(TAG, "Traffic rate or target IP is unavailable");
    return false;
  }
  if (!complete_stop_()) {
    // The exiting worker still owns the socket and the raw frame, so the new
    // one launches from loop() once it is gone.
    restart_pending_ = true;
    restart_target_addr_ = target_addr;
    ESPECTRE_LOGD(TAG, "Traffic generator start deferred until the previous task exits");
    return true;
  }
  if (init_pending_) {
    apply_init_();
  }
  return launch_(target_addr);
}

bool TrafficGeneratorService::launch_(uint32_t target_addr) {
  target_addr_ = target_addr;

  if (mode_ == TrafficGeneratorMode::WIFI_RAW) {
    // The old worker has exited. Only a validated connection can release
    // the start gate, including for a launch deferred across stop() or init().
    const auto defer_if_disconnected = [&]() {
      if (!(pause_flags_.load() & RAW_START_BLOCKED)) return false;
      restart_pending_ = true;
      restart_target_addr_ = target_addr;
      return true;
    };
    if (defer_if_disconnected()) return true;
    pause_flags_.fetch_and(~RAW_LINK_LOST);
    wifi_ap_record_t ap{};
    uint8_t station_mac[6]{};
    uint8_t peer_mac[6]{};
    if (esp_wifi_sta_get_ap_info(&ap) != ESP_OK ||
        esp_wifi_get_mac(WIFI_IF_STA, station_mac) != ESP_OK) {
      if (defer_if_disconnected()) return true;
      ESPECTRE_LOGE(TAG, "Associated AP or station MAC is unavailable");
      return false;
    }
    const bool explicit_target = target_mac_ != "auto";
    if (explicit_target && (!parse_unicast_mac_address(target_mac_, peer_mac) ||
                            std::memcmp(peer_mac, station_mac, sizeof(station_mac)) == 0)) {
      ESPECTRE_LOGE(TAG, "Raw destination %s is invalid or this device's own MAC", target_mac_.c_str());
      return false;
    }
    const bool direct_peer = explicit_target && std::memcmp(peer_mac, ap.bssid, sizeof(peer_mac)) != 0;
    null_data_frame_length_ = build_null_data_frame(direct_peer ? peer_mac : ap.bssid, station_mac,
                                                    null_data_frame_, sizeof(null_data_frame_), direct_peer);
    if (null_data_frame_length_ == 0U) {
      ESPECTRE_LOGE(TAG, "Cannot build raw Null Data for the associated AP");
      return false;
    }
    if (defer_if_disconnected()) return true;
    const esp_err_t rate_err = apply_raw_tx_rate(ap, direct_peer);
    if (defer_if_disconnected()) return true;
    if (rate_err != ESP_OK) return false;
    const uint8_t *destination = null_data_frame_ + 4U;
    ESPECTRE_LOGI(TAG, "Raw destination %02x:%02x:%02x:%02x:%02x:%02x (%s)",
                  destination[0], destination[1], destination[2], destination[3],
                  destination[4], destination[5], direct_peer ? (ap.primary > 14U ? "direct VHT20 MCS0" : "direct HT20 MCS0") : "AP OFDM");
  }

  DnsTcpTrafficProtocol dns_tcp_protocol;
  DnsUdpTrafficProtocol dns_udp_protocol;
  IcmpTrafficProtocol icmp_protocol(icmp_identifier_);
  WifiRawTrafficProtocol wifi_raw_protocol(null_data_frame_, null_data_frame_length_);
  const TrafficProtocol &protocol =
      select_traffic_protocol(mode_, dns_tcp_protocol, dns_udp_protocol, icmp_protocol, wifi_raw_protocol);
  if (protocol.uses_socket()) {
    const int created_sock = create_protocol_socket(protocol);
    if (created_sock < 0) return false;
    sock_.store(created_sock, std::memory_order_release);
  }

  current_rate_pps_.store(target_pps_, std::memory_order_relaxed);
  reset_runtime_state_();
  running_.store(true, std::memory_order_release);
  task_exited_.store(false, std::memory_order_release);
  TaskHandle_t created = nullptr;
  const BaseType_t result = xTaskCreate(traffic_task_, "traffic_gen", 3072, this,
                                        task_scheduling::kTrafficPriority, &created);
  if (result != pdPASS) {
    running_.store(false, std::memory_order_relaxed);
    task_exited_.store(true, std::memory_order_release);
    const int sock = sock_.exchange(-1, std::memory_order_acq_rel);
    if (sock >= 0) close(sock);
    ESPECTRE_LOGE(TAG, "Failed to create traffic generator task (result=%d)", static_cast<int>(result));
    return false;
  }
  task_handle_ = created;

  char target[16];
  const esp_ip4_addr_t target_ip{target_addr_};
  std::snprintf(target, sizeof(target), IPSTR, IP2STR(&target_ip));
  ESPECTRE_LOGI(TAG,
           "Traffic generator started (mode=%s, target=%" PRIu32 " CSI pps, send=%" PRIu32
           " pps, target_ip=%s, priority=%u)",
           generator_traffic_mode_name(mode_),
           target_pps_,
           current_rate_pps(),
           target,
           static_cast<unsigned>(task_scheduling::kTrafficPriority));
  return true;
}

void TrafficGeneratorService::loop() {
  if (!complete_stop_()) {
    return;
  }
  if (init_pending_ && !running_.load(std::memory_order_relaxed)) {
    apply_init_();
  }
  if (restart_pending_) {
    if (hold_restart_) {
      return;
    }
    restart_pending_ = false;
    if (!launch_(restart_target_addr_)) {
      start_failed_ = true;
    }
    return;
  }
  if (!is_running() || is_paused()) {
    return;
  }

  const int64_t now = esp_timer_get_time();
  if (last_health_check_us_ != 0 && now - last_health_check_us_ < HEALTH_CHECK_INTERVAL_US) {
    return;
  }
  last_health_check_us_ = now;
  const uint32_t successes = send_success_count();
  if (successes != previous_send_success_count_) {
    previous_send_success_count_ = successes;
    last_send_progress_us_ = now;
  } else if (last_send_progress_us_ != 0 && now - last_send_progress_us_ >= SEND_STALL_TIMEOUT_US) {
    ESPECTRE_LOGW(TAG, "Traffic generator has not sent a packet for %.1f s",
             static_cast<double>(now - last_send_progress_us_) / 1000000.0);
    last_send_progress_us_ = now;
  }
}

void TrafficGeneratorService::pause() {
  pause_flags_.fetch_or(PAUSE_REQUESTED, std::memory_order_relaxed);
}

void TrafficGeneratorService::resume() {
  pause_flags_.fetch_and(~PAUSE_REQUESTED, std::memory_order_relaxed);
}

void TrafficGeneratorService::on_raw_link_state_changed(RawLinkState state) {
  // Only the owner and worker can read mode_. Socket workers ignore both bits.
  if (state == RawLinkState::READY) {
    pause_flags_.fetch_and(~RAW_START_BLOCKED);
  } else {
    pause_flags_.fetch_or(RAW_LINK_LOST | RAW_START_BLOCKED);
  }
}

void TrafficGeneratorService::stop() {
  restart_pending_ = false;
  if (!running_.load(std::memory_order_relaxed)) {
    return;
  }
  // The worker may be inside a socket call that waits on the lwIP core lock.
  // Signal it and let loop() reap it instead of blocking the owner task.
  running_.store(false, std::memory_order_release);
  stop_pending_ = true;
  stop_started_us_ = esp_timer_get_time();
  stop_stall_logged_ = false;
  stop_fault_reported_ = false;
  // Only the owner deletes the worker, so this handle is still valid even if
  // the worker has already parked itself.
  if (task_handle_ != nullptr) {
    xTaskNotifyGive(task_handle_);
  }
  (void)complete_stop_();
}

bool TrafficGeneratorService::complete_stop_() {
  if (reap_stopped_task_()) {
    return true;
  }
  // Deleting a task inside lwIP would leak the core lock or a semaphore the
  // stack still signals. A stalled Wi-Fi TX path releases the call on its own,
  // so log the stall and keep waiting; report a fault only when a deadlock is
  // the plausible explanation.
  const int64_t stopping_us = esp_timer_get_time() - stop_started_us_;
  if (!stop_stall_logged_ && stopping_us >= STOP_STALL_LOG_US) {
    stop_stall_logged_ = true;
    ESPECTRE_LOGE(TAG, "Traffic generator task did not exit within 2 s; waiting for its socket call");
  }
  if (!stop_fault_reported_ && stopping_us >= STOP_FAULT_US) {
    stop_fault_reported_ = true;
    stop_timed_out_ = true;
    ESPECTRE_LOGE(TAG, "Traffic generator task is still inside a socket call after 30 s");
  }
  return false;
}

bool TrafficGeneratorService::reap_stopped_task_() {
  if (!stop_pending_) {
    return true;
  }
  if (!task_exited_.load(std::memory_order_acquire)) {
    return false;
  }
  // The flag is published before vTaskSuspend returns. On a second core the
  // worker can still be inside that call, so wait until the scheduler has
  // parked it. A deferred start runs only after this delete.
  if (task_handle_ != nullptr) {
    if (eTaskGetState(task_handle_) != eSuspended) {
      return false;
    }
    vTaskDelete(task_handle_);
    task_handle_ = nullptr;
  }
  stop_pending_ = false;
  // The timeout means this stop is still inside the socket call. Once the
  // worker has exited, an unread flag must not fault a later session.
  stop_timed_out_ = false;
  ESPECTRE_LOGI(TAG, "Traffic generator stopped");
  return true;
}

void TrafficGeneratorService::wait_for_stop_(TickType_t ticks) {
  if (ticks > 0) {
    (void)ulTaskNotifyTake(pdTRUE, ticks);
  }
}

void TrafficGeneratorService::traffic_task_(void *arg) {
  auto *generator = static_cast<TrafficGeneratorService *>(arg);
  if (generator == nullptr) {
    vTaskDelete(nullptr);
    return;
  }

  DnsTcpTrafficProtocol dns_tcp_protocol;
  DnsUdpTrafficProtocol dns_udp_protocol;
  IcmpTrafficProtocol icmp_protocol(generator->icmp_identifier_);
  WifiRawTrafficProtocol wifi_raw_protocol(generator->null_data_frame_, generator->null_data_frame_length_);
  TrafficProtocol *protocol =
      &select_traffic_protocol(generator->mode_, dns_tcp_protocol, dns_udp_protocol, icmp_protocol, wifi_raw_protocol);
  sockaddr_in destination{};
  destination.sin_family = AF_INET;
  destination.sin_port = htons(protocol->destination_port());
  destination.sin_addr.s_addr = generator->target_addr_;

  SendErrorState error_state;
  uint32_t consecutive_errors = 0U;
  int64_t next_send_deadline_us = 0;
  int64_t last_send_delay_report_us = -1;
  TcpConnectionState connection_state = protocol->connection_oriented()
                                            ? TcpConnectionState::DISCONNECTED
                                            : TcpConnectionState::CONNECTED;
  int64_t next_connect_attempt_us = 0;
  constexpr int64_t tcp_reconnect_delay_us = 1000000LL;

#if CONFIG_IDF_TARGET_ESP32C5
  // Continue the sequence across restarts so delayed ICMP replies cannot
  // match the first requests from a new worker on the same station.
  protocol->request_id = generator->last_request_id_;
  detail::TrafficReplyTracker replies;
  uint32_t tracking_epoch = 0U;
#endif
  const auto recreate_socket = [&]() {
#if CONFIG_IDF_TARGET_ESP32C5
    replies = {};  // A new connection starts at a DNS frame boundary.
#endif
    const int previous = generator->sock_.exchange(-1, std::memory_order_acq_rel);
    if (previous >= 0) {
      close(previous);
    }
    const int created = create_protocol_socket(*protocol);
    generator->sock_.store(created, std::memory_order_release);
    connection_state = protocol->connection_oriented()
                           ? TcpConnectionState::DISCONNECTED
                           : TcpConnectionState::CONNECTED;
    next_connect_attempt_us = esp_timer_get_time() + tcp_reconnect_delay_us;
    next_send_deadline_us = 0;
    return created >= 0;
  };

  const bool raw = generator->mode_ == TrafficGeneratorMode::WIFI_RAW;
  const auto wait_if_paused = [&]() {
    if (!generator->is_paused()) return false;
    next_send_deadline_us = 0;
    generator->wait_for_stop_(pdMS_TO_TICKS(50));
    return true;
  };
  while (generator->running_.load(std::memory_order_relaxed)) {
    if (!raw && wait_if_paused()) continue;

    const int sock = generator->sock_.load(std::memory_order_acquire);
    if (protocol->connection_oriented() && connection_state != TcpConnectionState::CONNECTED) {
      const int64_t now_us = esp_timer_get_time();
      if (sock < 0) {
        if (now_us >= next_connect_attempt_us) {
          (void)recreate_socket();
        }
      } else if (connection_state == TcpConnectionState::DISCONNECTED &&
                 now_us >= next_connect_attempt_us) {
        connection_state = start_tcp_connect(sock, destination);
        if (connection_state == TcpConnectionState::DISCONNECTED) {
          (void)recreate_socket();
        }
      } else if (connection_state == TcpConnectionState::CONNECTING) {
        connection_state = poll_tcp_connect(sock);
        if (connection_state == TcpConnectionState::DISCONNECTED) {
          (void)recreate_socket();
        } else if (connection_state == TcpConnectionState::CONNECTED) {
          ESPECTRE_LOGI(TAG, "%s TCP connection established", protocol->name());
          next_send_deadline_us = 0;
        }
      }
      if (connection_state != TcpConnectionState::CONNECTED) {
        generator->wait_for_stop_(pdMS_TO_TICKS(10));
        continue;
      }
    }

    const auto report_send_delay = [&](int64_t blocked_us, int64_t late_us) {
      if (!should_report_traffic_send_delay(esp_timer_get_time(), last_send_delay_report_us, blocked_us,
                                            late_us, SEND_DELAY_REPORT_US, SEND_DELAY_REPORT_INTERVAL_US)) {
        return;
      }
      ESPECTRE_LOGW(TAG, "%s send stalled: socket calls took %lld ms, started %lld ms late",
                    protocol->name(), static_cast<long long>(std::max<int64_t>(blocked_us, 0) / 1000),
                    static_cast<long long>(std::max<int64_t>(late_us, 0) / 1000));
    };
    const int64_t send_path_started_us = esp_timer_get_time();
#if CONFIG_IDF_TARGET_ESP32C5
    const uint32_t epoch = generator->reply_tracking_epoch_.load(std::memory_order_relaxed);
    if (epoch != tracking_epoch) {
      replies.discard_requests();
      tracking_epoch = epoch;
    }
    const bool tracking = (epoch & 1U) != 0U;
#endif
    const auto receive = [&](uint8_t *buffer, size_t capacity) -> ssize_t {
#if CONFIG_IDF_TARGET_ESP32C5
      const bool tcp = protocol->connection_oriented();
      // The TCP stream must remain synchronized across tracking pauses.
      if (tcp || tracking) {
        sockaddr_in peer{};
        socklen_t len = sizeof(peer);
        const ssize_t n = tcp ? recv(sock, buffer, capacity, MSG_DONTWAIT)
                              : recvfrom(sock, buffer, capacity, MSG_DONTWAIT,
                                         reinterpret_cast<sockaddr *>(&peer), &len);
        if (n <= 0) return n;
        uint32_t count = 0U;
        if (tcp) {
          count = replies.dns_stream(buffer, n);
        } else if (peer.sin_family == AF_INET) {
          const uint32_t source = peer.sin_addr.s_addr;
          count = generator->mode_ == TrafficGeneratorMode::PING
                      ? replies.echo_reply(buffer, n, source, generator->target_addr_, generator->icmp_identifier_)
                      : replies.dns_datagram(buffer, n, source, generator->target_addr_, ntohs(peer.sin_port));
        }
        if (count && generator->reply_tracking_epoch_.load(std::memory_order_relaxed) == epoch) {
          generator->reply_count_.fetch_add(count, std::memory_order_relaxed);
        }
        return n;
      }
#endif
      return recv(sock, buffer, capacity, MSG_DONTWAIT);
    };
    const SocketDrainResult drain_result = protocol->uses_socket()
                                              ? drain_socket(receive) : SocketDrainResult::READY;
    if (protocol->connection_oriented() && drain_result != SocketDrainResult::READY) {
      report_send_delay(esp_timer_get_time() - send_path_started_us, 0);
      ESPECTRE_LOGW(TAG, "%s TCP connection closed while draining responses", protocol->name());
      (void)recreate_socket();
      continue;
    }
    const int64_t send_started_us = esp_timer_get_time();
    // Raw traffic needs no socket work. Check its gate once, just before TX.
    if (raw && wait_if_paused()) continue;
    const ssize_t sent = protocol->send_packet(sock, destination);
#if CONFIG_IDF_TARGET_ESP32C5
    if (tracking) replies.sent(protocol->request_id, sent > 0);
#endif
    const int64_t send_path_us = esp_timer_get_time() - send_path_started_us;
    const int64_t late_us = next_send_deadline_us != 0 ? send_path_started_us - next_send_deadline_us : 0;
    report_send_delay(send_path_us, late_us);
    if (sent <= 0) {
      generator->send_error_count_.fetch_add(1U, std::memory_order_relaxed);
      consecutive_errors++;
      const int current_errno = errno;
      const int64_t now_us = esp_timer_get_time();
      const bool should_log = now_us - error_state.last_log_time > SendErrorState::LOG_INTERVAL_US;
      const bool needs_backoff = handle_send_error(error_state, sent, current_errno, now_us);
      if (should_log) {
        ESPECTRE_LOGW(TAG,
                 "%s send failed (errno=%d, consecutive=%" PRIu32 ")",
                 protocol->name(),
                 current_errno,
                 consecutive_errors);
      }
      const bool transient_error = current_errno == EAGAIN || current_errno == EWOULDBLOCK ||
                                   current_errno == ENOMEM;
      if (protocol->uses_socket() && ((protocol->connection_oriented() && !transient_error) ||
          consecutive_errors >= CONSECUTIVE_ERROR_REOPEN_THRESHOLD)) {
        (void)recreate_socket();
        consecutive_errors = 0U;
        if (generator->sock_.load(std::memory_order_acquire) < 0) {
          generator->wait_for_stop_(pdMS_TO_TICKS(100));
        }
        continue;
      }
      if (needs_backoff) {
        generator->wait_for_stop_(pdMS_TO_TICKS(5));
      }
    } else {
      generator->send_success_count_.fetch_add(1U, std::memory_order_relaxed);
      consecutive_errors = 0U;
    }

    const uint32_t rate_pps =
        std::max<uint32_t>(generator->current_rate_pps_.load(std::memory_order_relaxed), 1U);
    const int64_t interval_us = 1000000LL / static_cast<int64_t>(rate_pps);
    // Keep the nominal phase across ordinary scheduler jitter, but reset it
    // whenever recovery would place the next send less than half a period
    // away. This preserves the average cadence without catch-up bursts.
    next_send_deadline_us = next_traffic_send_deadline_us(
        next_send_deadline_us, send_started_us, interval_us);
    const int64_t now_us = esp_timer_get_time();
    const int64_t sleep_us = next_send_deadline_us - now_us;
    if (sleep_us > 0) {
      const TickType_t ticks = pdMS_TO_TICKS((sleep_us + 999LL) / 1000LL);
      generator->wait_for_stop_(ticks);
    }
  }

  const int sock = generator->sock_.exchange(-1, std::memory_order_acq_rel);
#if CONFIG_IDF_TARGET_ESP32C5
  generator->last_request_id_ = protocol->request_id;
#endif
  if (sock >= 0) {
    close(sock);
  }
  generator->task_exited_.store(true, std::memory_order_release);
  // Stay suspended so the owner's handle remains valid. loop() deletes this
  // task only after eTaskGetState reports eSuspended.
  vTaskSuspend(nullptr);
}

void TrafficGeneratorService::reset_runtime_state_() {
#if CONFIG_IDF_TARGET_ESP32C5
  reply_count_.store(0U, std::memory_order_relaxed);
#endif
  send_success_count_.store(0U, std::memory_order_relaxed);
  send_error_count_.store(0U, std::memory_order_relaxed);
  previous_send_success_count_ = 0U;
  last_send_progress_us_ = esp_timer_get_time();
  last_health_check_us_ = 0;
}

}  // namespace espectre

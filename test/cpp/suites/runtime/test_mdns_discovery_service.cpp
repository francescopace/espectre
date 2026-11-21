/*
 * ESPectre - Shared mDNS Discovery Service Tests
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#include "test_harness.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "esp_netif.h"
#include "esp_random.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "direct_wifi_snapshot_esp_idf.h"
#include "freertos/semphr.h"
#include "frontend/esphome/components/espectre_direct/direct_discovery.h"
#include "direct_http_protocol.h"
#include "espectre_protocol.h"
#include "mdns.h"
#include "mdns_private.h"
#include "mdns_discovery_service.h"
#include "mdns_bootstrap_responder.h"
#include "peer_discovery.h"
#include "peer_discovery_service_esp_idf.h"

using namespace espectre;

namespace {

extern "C" void __wrap_mdns_priv_receive_action(mdns_action_t *action,
                                                 mdns_action_subtype_t type);

MdnsDiscoveryServiceConfig direct_config() {
  return {
      "espectre-0123456789abcdef",
      "Kitchen sensor",
      "_espectre",
      "_tcp",
      80U,
      {{"device_id", "0123456789abcdef"},
       {"transport", ESPECTRE_DIRECT_HTTP_TRANSPORT},
       {"path", ESPECTRE_DIRECT_HTTP_BASE_ENDPOINT},
       {"protovers", "1.0"}},
  };
}

void reset_mocks() {
  mdns_mock_reset();
  esp_wifi_mock_reset();
  esp_netif_mock_reset();
  esp_random_mock::value = 0U;
  g_freertos_fail_next_take = false;
}

uint32_t ipv4(uint8_t first, uint8_t second, uint8_t third, uint8_t fourth);

void test_esphome_direct_advertises_custom_ports_without_answering_browser_bootstrap() {
  reset_mocks();
  constexpr uint16_t default_port = ::espectre::ESPECTRE_DIRECT_HTTP_PORT;
  for (const uint16_t port : {default_port, uint16_t{62800}}) {
    ::espectre::MdnsDiscoveryService service;
    ::espectre::MdnsBootstrapResponder bootstrap;
    TEST_ASSERT_TRUE(esphome::espectre_direct::setup_browser_bootstrap(bootstrap, port));
    TEST_ASSERT_TRUE(esphome::espectre_direct::publish_direct_service(
        service, port, 0x0123456789abcdefULL, {{"device_id", "0123456789abcdef"}}));
    TEST_ASSERT_TRUE(service.service_enabled());
    TEST_ASSERT_EQUAL_STRING("_espectre", g_mdns_mock.service_type);
    TEST_ASSERT_EQUAL_STRING("_tcp", g_mdns_mock.service_proto);
    TEST_ASSERT_EQUAL(port, g_mdns_mock.service_port);
    (void) bootstrap.update(0x2a01a8c0U);
    TEST_ASSERT_EQUAL(port == default_port, bootstrap.active());
    bootstrap.shutdown();
    service.shutdown();
  }
}

void test_registers_identity_service_and_txt() {
  reset_mocks();
  MdnsDiscoveryService service;
  TEST_ASSERT_TRUE(service.setup(direct_config()));
  TEST_ASSERT_EQUAL_STRING("espectre-0123456789abcdef", g_mdns_mock.hostname);
  TEST_ASSERT_EQUAL_STRING("Kitchen sensor", g_mdns_mock.instance_name);
  TEST_ASSERT_EQUAL_STRING("_espectre", g_mdns_mock.service_type);
  TEST_ASSERT_EQUAL_STRING("_tcp", g_mdns_mock.service_proto);
  TEST_ASSERT_EQUAL(80U, g_mdns_mock.service_port);
  TEST_ASSERT_EQUAL(4U, g_mdns_mock.txt_count);
  TEST_ASSERT_EQUAL_STRING("device_id", g_mdns_mock.txt_keys[0]);
  TEST_ASSERT_EQUAL_STRING("0123456789abcdef", g_mdns_mock.txt_values[0]);
  TEST_ASSERT_EQUAL_STRING("transport", g_mdns_mock.txt_keys[1]);
  TEST_ASSERT_EQUAL_STRING("http", g_mdns_mock.txt_values[1]);
  TEST_ASSERT_EQUAL_STRING("path", g_mdns_mock.txt_keys[2]);
  TEST_ASSERT_EQUAL_STRING(ESPECTRE_DIRECT_HTTP_BASE_ENDPOINT, g_mdns_mock.txt_values[2]);
  service.shutdown();
  TEST_ASSERT_EQUAL_INT(1, g_mdns_mock.service_remove_call_count);
  TEST_ASSERT_EQUAL_INT(1, g_mdns_mock.free_call_count);
}

void test_follows_wifi_lifecycle_and_updates_txt_atomically() {
  reset_mocks();
  MdnsDiscoveryService service;
  TEST_ASSERT_TRUE(service.setup(direct_config()));
  service.on_wifi_connected();
  TEST_ASSERT_TRUE(service.service_enabled());
  TEST_ASSERT_EQUAL_INT(MDNS_EVENT_ENABLE_IP4, g_mdns_mock.last_netif_action);
  service.on_wifi_connected();
  TEST_ASSERT_EQUAL_INT(MDNS_EVENT_ANNOUNCE_IP4, g_mdns_mock.last_netif_action);
  TEST_ASSERT_TRUE(service.update_txt({{"name", "Office"}, {"mac_address", ""}, {"protocol", "1"}}));
  TEST_ASSERT_EQUAL(2U, g_mdns_mock.txt_count);
  TEST_ASSERT_EQUAL_STRING("name", g_mdns_mock.txt_keys[0]);
  TEST_ASSERT_EQUAL_STRING("Office", g_mdns_mock.txt_values[0]);
  TEST_ASSERT_TRUE(service.update_txt({{"name", "Office"}, {"mac_address", "02:ab:cd:ef:12:34"}}));
  TEST_ASSERT_EQUAL(2U, g_mdns_mock.txt_count);
  TEST_ASSERT_EQUAL_STRING("mac_address", g_mdns_mock.txt_keys[1]);
  service.on_wifi_disconnected();
  TEST_ASSERT_FALSE(service.service_enabled());
  TEST_ASSERT_EQUAL_INT(MDNS_EVENT_DISABLE_IP4, g_mdns_mock.last_netif_action);
}

void test_does_not_free_mdns_owned_by_another_component() {
  reset_mocks();
  g_mdns_mock.init_result = ESP_ERR_INVALID_STATE;
  MdnsDiscoveryService service;
  TEST_ASSERT_TRUE(service.setup(direct_config()));
  service.shutdown();
  TEST_ASSERT_EQUAL_INT(0, g_mdns_mock.free_call_count);
}

void test_attaches_without_mutating_existing_responder_identity() {
  reset_mocks();
  MdnsDiscoveryServiceConfig config = direct_config();
  config.hostname.clear();
  config.responder_mode = MdnsResponderMode::USE_EXISTING_RESPONDER;
  MdnsDiscoveryService service;
  TEST_ASSERT_TRUE(service.setup(config));
  TEST_ASSERT_EQUAL_INT(1, g_mdns_mock.init_call_count);
  TEST_ASSERT_EQUAL_INT(0, g_mdns_mock.hostname_set_call_count);
  TEST_ASSERT_EQUAL_INT(0, g_mdns_mock.instance_name_set_call_count);
  TEST_ASSERT_TRUE(service.service_enabled());
  service.on_wifi_connected();
  TEST_ASSERT_EQUAL_INT(1, g_mdns_mock.netif_action_call_count);
  TEST_ASSERT_EQUAL_INT(MDNS_EVENT_ANNOUNCE_IP4, g_mdns_mock.last_netif_action);
  service.on_wifi_disconnected();
  TEST_ASSERT_EQUAL_INT(1, g_mdns_mock.netif_action_call_count);
  service.shutdown();
  TEST_ASSERT_EQUAL_INT(0, g_mdns_mock.free_call_count);
}

void test_initializes_missing_shared_responder_with_fallback_hostname() {
  reset_mocks();
  MdnsDiscoveryServiceConfig config = direct_config();
  config.responder_mode = MdnsResponderMode::USE_EXISTING_RESPONDER;
  MdnsDiscoveryService service;
  TEST_ASSERT_TRUE(service.setup(config));
  TEST_ASSERT_EQUAL_INT(1, g_mdns_mock.init_call_count);
  TEST_ASSERT_EQUAL_INT(1, g_mdns_mock.hostname_set_call_count);
  TEST_ASSERT_EQUAL_STRING("espectre-0123456789abcdef", g_mdns_mock.hostname);
  TEST_ASSERT_EQUAL_INT(0, g_mdns_mock.instance_name_set_call_count);
  service.shutdown();
  TEST_ASSERT_EQUAL_INT(0, g_mdns_mock.free_call_count);
}

constexpr char BOOTSTRAP_HOST[] =
    "espectre-devices-0123456789abcdef01234567";
constexpr uint16_t DNS_TYPE_NSEC = 47U;

uint16_t packet_u16(const uint8_t *data) {
  return static_cast<uint16_t>((static_cast<uint16_t>(data[0]) << 8U) | data[1]);
}

uint32_t packet_u32(const uint8_t *data) {
  return (static_cast<uint32_t>(data[0]) << 24U) |
         (static_cast<uint32_t>(data[1]) << 16U) |
         (static_cast<uint32_t>(data[2]) << 8U) |
         static_cast<uint32_t>(data[3]);
}

void append_dns_name(std::vector<uint8_t> *packet, const char *host) {
  const size_t host_length = std::strlen(host);
  packet->push_back(static_cast<uint8_t>(host_length));
  packet->insert(packet->end(), host, host + host_length);
  packet->push_back(5U);
  packet->insert(packet->end(), {'l', 'o', 'c', 'a', 'l', 0U});
}

std::vector<uint8_t> bootstrap_query(const char *host = BOOTSTRAP_HOST,
                                     uint16_t type = MDNS_TYPE_A,
                                     uint16_t clas = 1U,
                                     uint16_t id = 0U,
                                     uint16_t flags = 0U) {
  std::vector<uint8_t> packet(12U, 0U);
  packet[0] = static_cast<uint8_t>(id >> 8U);
  packet[1] = static_cast<uint8_t>(id);
  packet[2] = static_cast<uint8_t>(flags >> 8U);
  packet[3] = static_cast<uint8_t>(flags);
  packet[5] = 1U;
  append_dns_name(&packet, host);
  packet.push_back(static_cast<uint8_t>(type >> 8U));
  packet.push_back(static_cast<uint8_t>(type));
  packet.push_back(static_cast<uint8_t>(clas >> 8U));
  packet.push_back(static_cast<uint8_t>(clas));
  return packet;
}

std::vector<uint8_t> chrome_bootstrap_query() {
  std::vector<uint8_t> packet =
      bootstrap_query(BOOTSTRAP_HOST, MDNS_TYPE_A, 0x8001U);
  packet[5] = 2U;
  packet.insert(packet.end(), {0xc0U, 0x0cU, 0x00U, MDNS_TYPE_AAAA, 0x80U, 0x01U});
  return packet;
}

size_t skip_dns_name(const uint8_t *packet, size_t length, size_t offset) {
  while (offset < length && packet[offset] != 0U) {
    const size_t label_length = packet[offset++];
    if (label_length > 63U || offset + label_length > length) return length;
    offset += label_length;
  }
  return offset < length ? offset + 1U : length;
}

std::string dns_name_at(const uint8_t *packet, size_t length, size_t offset) {
  std::string name;
  while (offset < length && packet[offset] != 0U) {
    const size_t label_length = packet[offset++];
    if (label_length > 63U || offset + label_length > length) return {};
    if (!name.empty()) name.push_back('.');
    name.append(reinterpret_cast<const char *>(packet + offset), label_length);
    offset += label_length;
  }
  return name;
}

size_t answer_offset(const uint8_t *packet, size_t length) {
  size_t offset = 12U;
  if (packet_u16(packet + 4U) != 0U) {
    offset = skip_dns_name(packet, length, offset);
    offset += 4U;
  }
  return offset;
}

void assert_bootstrap_nsec(const uint8_t *packet,
                           size_t length,
                           size_t offset,
                           const char *expected_host) {
  const std::string expected_owner = std::string(expected_host) + ".local";
  const std::string actual_owner = dns_name_at(packet, length, offset);
  TEST_ASSERT_EQUAL_STRING(expected_owner.c_str(), actual_owner.c_str());
  const size_t fields = skip_dns_name(packet, length, offset);
  TEST_ASSERT_TRUE(fields + 10U <= length);
  TEST_ASSERT_EQUAL(DNS_TYPE_NSEC, packet_u16(packet + fields));
  TEST_ASSERT_EQUAL(1U, packet_u16(packet + fields + 2U));
  TEST_ASSERT_EQUAL(MdnsBootstrapResponder::RESPONSE_TTL_SECONDS,
                    packet_u32(packet + fields + 4U));
  const size_t rdata_length = packet_u16(packet + fields + 8U);
  const size_t rdata = fields + 10U;
  TEST_ASSERT_TRUE(rdata + rdata_length <= length);
  const std::string next_domain = dns_name_at(packet, length, rdata);
  TEST_ASSERT_EQUAL_STRING(expected_owner.c_str(), next_domain.c_str());
  const size_t bitmap = skip_dns_name(packet, length, rdata);
  TEST_ASSERT_EQUAL(rdata + rdata_length, bitmap + 3U);
  TEST_ASSERT_EQUAL(0U, packet[bitmap]);
  TEST_ASSERT_EQUAL(1U, packet[bitmap + 1U]);
  TEST_ASSERT_EQUAL(0x40U, packet[bitmap + 2U]);
}

void assert_bootstrap_answer(const char *expected_host,
                             uint32_t expected_address,
                             bool legacy_unicast,
                             uint16_t expected_id) {
  const uint8_t *packet = g_mdns_mock.last_write_packet;
  const size_t length = g_mdns_mock.last_write_len;
  TEST_ASSERT_TRUE(length > 12U);
  TEST_ASSERT_EQUAL(expected_id, packet_u16(packet));
  TEST_ASSERT_EQUAL(0x8400U, packet_u16(packet + 2U));
  TEST_ASSERT_EQUAL(legacy_unicast ? 1U : 0U, packet_u16(packet + 4U));
  TEST_ASSERT_EQUAL(1U, packet_u16(packet + 6U));
  TEST_ASSERT_EQUAL(1U, packet_u16(packet + 10U));
  const size_t offset = answer_offset(packet, length);
  const std::string expected_owner = std::string(expected_host) + ".local";
  const std::string actual_owner = dns_name_at(packet, length, offset);
  TEST_ASSERT_EQUAL_STRING(expected_owner.c_str(), actual_owner.c_str());
  const size_t fields = skip_dns_name(packet, length, offset);
  TEST_ASSERT_TRUE(fields + 14U <= length);
  TEST_ASSERT_EQUAL(MDNS_TYPE_A, packet_u16(packet + fields));
  TEST_ASSERT_EQUAL(1U, packet_u16(packet + fields + 2U));
  TEST_ASSERT_EQUAL(MdnsBootstrapResponder::RESPONSE_TTL_SECONDS,
                    packet_u32(packet + fields + 4U));
  TEST_ASSERT_EQUAL(4U, packet_u16(packet + fields + 8U));
  uint32_t address = 0U;
  std::memcpy(&address, packet + fields + 10U, sizeof(address));
  TEST_ASSERT_EQUAL(expected_address, address);
  assert_bootstrap_nsec(packet, length, fields + 14U, expected_host);
}

void assert_bootstrap_negative_aaaa(const char *expected_host) {
  const uint8_t *packet = g_mdns_mock.last_write_packet;
  const size_t length = g_mdns_mock.last_write_len;
  TEST_ASSERT_TRUE(length > 12U);
  TEST_ASSERT_EQUAL(0U, packet_u16(packet));
  TEST_ASSERT_EQUAL(0x8400U, packet_u16(packet + 2U));
  TEST_ASSERT_EQUAL(0U, packet_u16(packet + 4U));
  TEST_ASSERT_EQUAL(1U, packet_u16(packet + 6U));
  TEST_ASSERT_EQUAL(0U, packet_u16(packet + 10U));
  assert_bootstrap_nsec(packet, length, answer_offset(packet, length), expected_host);
}

void test_bootstrap_answers_multicast_a_after_bounded_delay() {
  reset_mocks();
  esp_timer_mock::reset(100000, 0);
  MdnsBootstrapResponder responder;
  TEST_ASSERT_TRUE(responder.setup());
  const uint32_t address = ipv4(192U, 168U, 1U, 42U);
  TEST_ASSERT_TRUE(responder.update(address));
  const std::vector<uint8_t> query = bootstrap_query();
  responder.ingest_query(query.data(), query.size(), 1U, ipv4(192U, 168U, 1U, 9U), 5353U);
  responder.loop();
  TEST_ASSERT_EQUAL(0, g_mdns_mock.real_write_call_count);
  esp_timer_mock::advance(19999);
  responder.loop();
  TEST_ASSERT_EQUAL(0, g_mdns_mock.real_write_call_count);
  esp_timer_mock::advance(1);
  responder.loop();
  TEST_ASSERT_EQUAL(1, g_mdns_mock.real_write_call_count);
  TEST_ASSERT_EQUAL(1U, g_mdns_mock.last_write_interface);
  TEST_ASSERT_EQUAL(MDNS_IP_PROTOCOL_V4, g_mdns_mock.last_write_protocol);
  TEST_ASSERT_EQUAL(ipv4(224U, 0U, 0U, 251U),
                    g_mdns_mock.last_write_destination_ipv4);
  TEST_ASSERT_EQUAL(5353U, g_mdns_mock.last_write_destination_port);
  assert_bootstrap_answer(BOOTSTRAP_HOST, address, false, 0U);
}

void test_bootstrap_handles_qu_and_legacy_unicast() {
  reset_mocks();
  esp_timer_mock::reset(100000, 0);
  MdnsBootstrapResponder responder;
  TEST_ASSERT_TRUE(responder.setup());
  const uint32_t address = ipv4(10U, 0U, 0U, 7U);
  const uint32_t source = ipv4(10U, 0U, 0U, 2U);
  constexpr char uppercase_host[] =
      "ESPECTRE-DEVICES-ABCDEF0123456789ABCDEF01";
  TEST_ASSERT_TRUE(responder.update(address));

  std::vector<uint8_t> query = bootstrap_query(uppercase_host, MDNS_TYPE_A, 0x8001U, 0x4567U);
  responder.ingest_query(query.data(), query.size(), 0U, source, 5353U);
  TEST_ASSERT_EQUAL(1, g_mdns_mock.real_write_call_count);
  TEST_ASSERT_EQUAL(source, g_mdns_mock.last_write_destination_ipv4);
  TEST_ASSERT_EQUAL(5353U, g_mdns_mock.last_write_destination_port);
  assert_bootstrap_answer(uppercase_host, address, false, 0U);

  query = bootstrap_query(BOOTSTRAP_HOST, MDNS_TYPE_A, 1U, 0x1234U);
  responder.ingest_query(query.data(), query.size(), 0U, source, 9999U);
  TEST_ASSERT_EQUAL(2, g_mdns_mock.real_write_call_count);
  TEST_ASSERT_EQUAL(source, g_mdns_mock.last_write_destination_ipv4);
  TEST_ASSERT_EQUAL(9999U, g_mdns_mock.last_write_destination_port);
  assert_bootstrap_answer(BOOTSTRAP_HOST, address, true, 0x1234U);
}

void test_bootstrap_answers_chrome_a_with_compressed_aaaa_question() {
  reset_mocks();
  esp_timer_mock::reset(100000, 0);
  MdnsBootstrapResponder responder;
  TEST_ASSERT_TRUE(responder.setup());
  const uint32_t address = ipv4(192U, 168U, 1U, 42U);
  const uint32_t source = ipv4(192U, 168U, 1U, 22U);
  TEST_ASSERT_TRUE(responder.update(address));

  const std::vector<uint8_t> query = chrome_bootstrap_query();
  responder.ingest_query(query.data(), query.size(), 0U, source, 5353U);

  TEST_ASSERT_EQUAL(1, g_mdns_mock.real_write_call_count);
  TEST_ASSERT_EQUAL(source, g_mdns_mock.last_write_destination_ipv4);
  TEST_ASSERT_EQUAL(5353U, g_mdns_mock.last_write_destination_port);
  assert_bootstrap_answer(BOOTSTRAP_HOST, address, false, 0U);
}

void test_bootstrap_negates_aaaa_without_advertising_ipv6() {
  reset_mocks();
  esp_timer_mock::reset(100000, 0);
  MdnsBootstrapResponder responder;
  TEST_ASSERT_TRUE(responder.setup());
  const uint32_t source = ipv4(192U, 168U, 1U, 22U);
  TEST_ASSERT_TRUE(responder.update(ipv4(192U, 168U, 1U, 42U)));

  const std::vector<uint8_t> query =
      bootstrap_query(BOOTSTRAP_HOST, MDNS_TYPE_AAAA, 0x8001U);
  responder.ingest_query(query.data(), query.size(), 0U, source, 5353U);

  TEST_ASSERT_EQUAL(1, g_mdns_mock.real_write_call_count);
  TEST_ASSERT_EQUAL(source, g_mdns_mock.last_write_destination_ipv4);
  TEST_ASSERT_EQUAL(5353U, g_mdns_mock.last_write_destination_port);
  assert_bootstrap_negative_aaaa(BOOTSTRAP_HOST);
}

void test_bootstrap_rejects_static_invalid_and_unsupported_queries() {
  reset_mocks();
  esp_timer_mock::reset(100000, 0);
  MdnsBootstrapResponder responder;
  TEST_ASSERT_TRUE(responder.setup());
  TEST_ASSERT_TRUE(responder.update(ipv4(192U, 168U, 1U, 42U)));
  const char *invalid_hosts[] = {
      "espectre-devices",
      "espectre-devices-0123456789abcdef0123456",
      "espectre-devices-0123456789abcdef012345678",
      "espectre-devices-0123456789abcdef0123456g",
  };
  for (const char *host : invalid_hosts) {
    const std::vector<uint8_t> query = bootstrap_query(host);
    responder.ingest_query(query.data(), query.size(), 0U, 1U, 5353U);
  }
  std::vector<uint8_t> query = bootstrap_query(BOOTSTRAP_HOST, MDNS_TYPE_A, 3U);
  responder.ingest_query(query.data(), query.size(), 0U, 1U, 5353U);
  query = bootstrap_query(BOOTSTRAP_HOST, MDNS_TYPE_A, 1U, 0U, 0x8000U);
  responder.ingest_query(query.data(), query.size(), 0U, 1U, 5353U);
  query = bootstrap_query(BOOTSTRAP_HOST, MDNS_TYPE_A, 1U, 0U, 0x0003U);
  responder.ingest_query(query.data(), query.size(), 0U, 1U, 5353U);
  query = bootstrap_query();
  query[12] = 0xc0U;
  query[13] = 0x0cU;
  responder.ingest_query(query.data(), query.size(), 0U, 1U, 5353U);
  query = bootstrap_query();
  query.pop_back();
  responder.ingest_query(query.data(), query.size(), 0U, 1U, 5353U);
  esp_timer_mock::advance(100000);
  responder.loop();
  TEST_ASSERT_EQUAL(0, g_mdns_mock.real_write_call_count);
}

void test_bootstrap_requires_ipv4_and_cancels_pending_responses() {
  reset_mocks();
  esp_timer_mock::reset(100000, 0);
  MdnsBootstrapResponder responder;
  TEST_ASSERT_TRUE(responder.setup());
  const std::vector<uint8_t> query = bootstrap_query();
  responder.ingest_query(query.data(), query.size(), 0U, 1U, 5353U);
  TEST_ASSERT_TRUE(responder.update(ipv4(192U, 168U, 1U, 42U)));
  responder.ingest_query(query.data(), query.size(), 0U, 1U, 5353U);
  TEST_ASSERT_TRUE(responder.update(ipv4(192U, 168U, 1U, 43U)));
  esp_timer_mock::advance(100000);
  responder.loop();
  TEST_ASSERT_EQUAL(0, g_mdns_mock.real_write_call_count);
  responder.ingest_query(query.data(), query.size(), 0U, 1U, 5353U);
  responder.shutdown();
  esp_timer_mock::advance(100000);
  responder.loop();
  TEST_ASSERT_EQUAL(0, g_mdns_mock.real_write_call_count);
}

void append_u16(std::vector<uint8_t> *packet, uint16_t value) {
  packet->push_back(static_cast<uint8_t>(value >> 8U));
  packet->push_back(static_cast<uint8_t>(value));
}

void add_known_answer(std::vector<uint8_t> *packet, const char *host, uint32_t address,
                      uint32_t ttl, uint16_t type = MDNS_TYPE_A, uint16_t clas = 1U,
                      bool compressed = true) {
  ++(*packet)[7];
  if (compressed) packet->insert(packet->end(), {0xc0U, 0x0cU});
  else append_dns_name(packet, host);
  append_u16(packet, type);
  append_u16(packet, clas);
  append_u16(packet, static_cast<uint16_t>(ttl >> 16U));
  append_u16(packet, static_cast<uint16_t>(ttl));
  if (type == DNS_TYPE_NSEC) {
    append_u16(packet, 5U);
    packet->insert(packet->end(), {0xc0U, 0x0cU, 0U, 1U, 0x40U});
  } else {
    append_u16(packet, 4U);
    const auto *bytes = reinterpret_cast<const uint8_t *>(&address);
    packet->insert(packet->end(), bytes, bytes + 4U);
  }
}

std::string nonce_host(size_t index) {
  char host[64]{};
  std::snprintf(host, sizeof(host), "espectre-devices-%024zx", index);
  return host;
}

void test_bootstrap_bounds_pending_pool_and_global_rate() {
  reset_mocks();
  esp_timer_mock::reset(100000, 0);
  MdnsBootstrapResponder responder;
  TEST_ASSERT_TRUE(responder.setup());
  TEST_ASSERT_TRUE(responder.update(ipv4(192U, 168U, 1U, 42U)));
  for (size_t index = 0U; index < 5U; ++index) {
    const auto query = bootstrap_query(nonce_host(index).c_str());
    responder.ingest_query(query.data(), query.size(), 0U, 1U, 5353U);
  }
  esp_timer_mock::advance(20000);
  responder.loop();
  TEST_ASSERT_EQUAL(4, g_mdns_mock.real_write_call_count);
  for (size_t index = 5U; index < 9U; ++index) {
    const auto query = bootstrap_query(nonce_host(index).c_str());
    responder.ingest_query(query.data(), query.size(), 0U, 1U, 5353U);
  }
  esp_timer_mock::advance(20000);
  responder.loop();
  TEST_ASSERT_EQUAL(8, g_mdns_mock.real_write_call_count);
  const auto query = bootstrap_query(nonce_host(9U).c_str());
  responder.ingest_query(query.data(), query.size(), 0U, 1U, 5353U);
  esp_timer_mock::advance(979999);
  responder.loop();
  TEST_ASSERT_EQUAL(8, g_mdns_mock.real_write_call_count);
  esp_timer_mock::advance(1);
  responder.loop();
  TEST_ASSERT_EQUAL(9, g_mdns_mock.real_write_call_count);
}

void test_bootstrap_compression_any_and_multiple_questions() {
  reset_mocks();
  esp_timer_mock::reset(100000, 0);
  MdnsBootstrapResponder responder;
  TEST_ASSERT_TRUE(responder.setup());
  TEST_ASSERT_TRUE(responder.update(42U));
  // The only matching question uses compression; the first has an unrelated type.
  auto query = bootstrap_query(BOOTSTRAP_HOST, 16U, 1U);
  query[5] = 2U;
  query.insert(query.end(), {0xc0U, 0x0cU, 0U, 1U, 0x80U, 1U});
  responder.ingest_query(query.data(), query.size(), 0U, 1U, 5353U);
  TEST_ASSERT_EQUAL(1, g_mdns_mock.real_write_call_count);
  assert_bootstrap_answer(BOOTSTRAP_HOST, 42U, false, 0U);
  // ANY is accepted for both fields, and a legacy question is echoed exactly.
  query = bootstrap_query(BOOTSTRAP_HOST, 255U, 255U, 0x1234U);
  responder.ingest_query(query.data(), query.size(), 0U, 1U, 9999U);
  TEST_ASSERT_EQUAL(2, g_mdns_mock.real_write_call_count);
  TEST_ASSERT_EQUAL(0x1234U, packet_u16(g_mdns_mock.last_write_packet));
  TEST_ASSERT_EQUAL(2U, packet_u16(g_mdns_mock.last_write_packet + 6U));
  size_t fields = skip_dns_name(g_mdns_mock.last_write_packet, g_mdns_mock.last_write_len, 12U);
  TEST_ASSERT_EQUAL(255U, packet_u16(g_mdns_mock.last_write_packet + fields));
  TEST_ASSERT_EQUAL(255U, packet_u16(g_mdns_mock.last_write_packet + fields + 2U));
  // Distinct names in a single query all receive answers within the four slots.
  query = bootstrap_query(nonce_host(1U).c_str());
  query[5] = 3U;
  for (size_t index = 2U; index <= 3U; ++index) {
    append_dns_name(&query, nonce_host(index).c_str());
    query.insert(query.end(), {0U, 1U, 0U, 1U});
  }
  responder.ingest_query(query.data(), query.size(), 0U, 1U, 5353U);
  esp_timer_mock::advance(20000);
  responder.loop();
  TEST_ASSERT_EQUAL(5, g_mdns_mock.real_write_call_count);
}

void test_bootstrap_rejects_malformed_compression_and_record_tails() {
  reset_mocks();
  esp_timer_mock::reset(100000, 0);
  MdnsBootstrapResponder responder;
  TEST_ASSERT_TRUE(responder.setup());
  TEST_ASSERT_TRUE(responder.update(42U));
  std::vector<std::vector<uint8_t>> queries;
  for (uint16_t flags : {0x0001U, 0x000fU, 0x0800U, 0x7800U}) {
    queries.push_back(bootstrap_query(BOOTSTRAP_HOST, 1U, 0x8001U, 0U, flags));
  }
  for (const auto &name : std::vector<std::vector<uint8_t>>{
           {0xc0U, 0x0cU}, {0xffU, 0xffU}, {0xc0U}, {0x40U, 0U},
           {1U, 'a', 0xc0U, 0x0cU}, {0xc0U, 0U}}) {
    auto query = std::vector<uint8_t>(12U, 0U);
    query[5] = 1U;
    query.insert(query.end(), name.begin(), name.end());
    query.insert(query.end(), {0U, 1U, 0x80U, 1U});
    queries.push_back(query);
  }
  auto query = bootstrap_query(BOOTSTRAP_HOST, 1U, 0x8001U);
  add_known_answer(&query, BOOTSTRAP_HOST, 42U, 10U);
  query.pop_back();
  queries.push_back(query);
  query = bootstrap_query(BOOTSTRAP_HOST, 1U, 0x8001U);
  add_known_answer(&query, BOOTSTRAP_HOST, 42U, 10U, DNS_TYPE_NSEC);
  query[query.size() - 5U] = 0xffU;
  queries.push_back(query);
  // An overlong expanded name and a huge count with no records are bounded.
  query.assign(12U, 0U);
  query[5] = 1U;
  for (size_t index = 0U; index < 4U; ++index) {
    query.push_back(63U);
    query.insert(query.end(), 63U, 'a');
  }
  query.insert(query.end(), {0U, 0U, 1U, 0x80U, 1U});
  queries.push_back(query);
  query = bootstrap_query(BOOTSTRAP_HOST, 1U, 0x8001U);
  query[6] = query[7] = 255U;
  queries.push_back(query);
  for (const auto &invalid : queries) responder.ingest_query(invalid.data(), invalid.size(), 0U, 1U, 5353U);
  esp_timer_mock::advance(500000);
  responder.loop();
  TEST_ASSERT_EQUAL(0, g_mdns_mock.real_write_call_count);
}

void test_bootstrap_known_answers_match_content_class_name_and_ttl() {
  for (uint32_t ttl : {4U, 5U, 6U}) {
    for (uint16_t type : {static_cast<uint16_t>(MDNS_TYPE_A), DNS_TYPE_NSEC}) {
      reset_mocks();
      esp_timer_mock::reset(100000, 0);
      MdnsBootstrapResponder responder;
      TEST_ASSERT_TRUE(responder.setup());
      TEST_ASSERT_TRUE(responder.update(42U));
      auto query = bootstrap_query(BOOTSTRAP_HOST, type == MDNS_TYPE_A ? MDNS_TYPE_A : MDNS_TYPE_AAAA, 0x8001U);
      add_known_answer(&query, BOOTSTRAP_HOST, 42U, ttl, type);
      responder.ingest_query(query.data(), query.size(), 0U, 1U, 5353U);
      TEST_ASSERT_EQUAL(ttl < 5U ? 1 : 0, g_mdns_mock.real_write_call_count);
    }
  }
  for (size_t mismatch = 0U; mismatch < 5U; ++mismatch) {
    reset_mocks();
    esp_timer_mock::reset(100000, 0);
    MdnsBootstrapResponder responder;
    TEST_ASSERT_TRUE(responder.setup());
    TEST_ASSERT_TRUE(responder.update(42U));
    auto query = bootstrap_query(BOOTSTRAP_HOST, MDNS_TYPE_A, 0x8001U);
    add_known_answer(&query, mismatch == 0U ? nonce_host(1U).c_str() : BOOTSTRAP_HOST,
                     mismatch == 1U ? 43U : 42U, 10U,
                     mismatch == 2U ? 16U : MDNS_TYPE_A, mismatch == 3U ? 3U : 1U, false);
    // An identical RR in the additional section is not a Known Answer.
    if (mismatch == 4U) { query[7] = 0U; query[11] = 1U; }
    responder.ingest_query(query.data(), query.size(), 0U, 1U, 5353U);
    TEST_ASSERT_EQUAL(1, g_mdns_mock.real_write_call_count);
  }
}

void test_bootstrap_tc_continuations_and_independent_requesters() {
  for (bool contended : {false, true}) {
    for (bool same_source : {false, true}) {
      reset_mocks();
      esp_timer_mock::reset(100000, 0);
      MdnsBootstrapResponder responder;
      TEST_ASSERT_TRUE(responder.setup());
      TEST_ASSERT_TRUE(responder.update(42U));
      auto query = bootstrap_query(BOOTSTRAP_HOST, MDNS_TYPE_A, 1U, 0U, 0x0200U);
      responder.ingest_query(query.data(), query.size(), 0U, 1U, 5353U);
      esp_timer_mock::advance(100000);
      query.assign(12U, 0U);
      add_known_answer(&query, BOOTSTRAP_HOST, 42U, 5U, MDNS_TYPE_A, 1U, false);
      g_freertos_fail_next_take = contended;
      responder.ingest_query(query.data(), query.size(), 0U, same_source ? 1U : 2U, 5353U);
      esp_timer_mock::advance(299999);
      responder.loop();
      TEST_ASSERT_EQUAL(0, g_mdns_mock.real_write_call_count);
      esp_timer_mock::advance(1);
      responder.loop();
      TEST_ASSERT_EQUAL(same_source ? 0 : 1, g_mdns_mock.real_write_call_count);
    }
  }
  reset_mocks();
  esp_timer_mock::reset(100000, 0);
  MdnsBootstrapResponder responder;
  TEST_ASSERT_TRUE(responder.setup());
  TEST_ASSERT_TRUE(responder.update(42U));
  auto query = bootstrap_query(BOOTSTRAP_HOST, MDNS_TYPE_A, 1U, 0U, 0x0200U);
  responder.ingest_query(query.data(), query.size(), 0U, 1U, 5353U);
  auto fresh = bootstrap_query();
  responder.ingest_query(fresh.data(), fresh.size(), 0U, 2U, 5353U);
  query.assign(12U, 0U);
  add_known_answer(&query, BOOTSTRAP_HOST, 42U, 10U, MDNS_TYPE_A, 1U, false);
  responder.ingest_query(query.data(), query.size(), 0U, 1U, 5353U);
  esp_timer_mock::advance(20000);
  responder.loop();
  TEST_ASSERT_EQUAL(1, g_mdns_mock.real_write_call_count);
}

void test_bootstrap_deferred_continuations_preserve_ttl_and_delay() {
  for (uint32_t ttl : {4U, 5U, 6U}) {
    reset_mocks();
    esp_timer_mock::reset(100000, 0);
    MdnsBootstrapResponder responder;
    TEST_ASSERT_TRUE(responder.setup());
    TEST_ASSERT_TRUE(responder.update(42U));
    auto query = bootstrap_query(BOOTSTRAP_HOST, MDNS_TYPE_A, 1U, 0U, 0x0200U);
    responder.ingest_query(query.data(), query.size(), 0U, 1U, 5353U);
    esp_timer_mock::advance(100000);
    query.assign(12U, 0U);
    query[2] = 2U;
    add_known_answer(&query, BOOTSTRAP_HOST, 42U, ttl, MDNS_TYPE_A, 1U, false);
    g_freertos_fail_next_take = true;
    responder.ingest_query(query.data(), query.size(), 0U, 1U, 5353U);
    responder.loop();
    esp_timer_mock::advance(399999);
    responder.loop();
    TEST_ASSERT_EQUAL(0, g_mdns_mock.real_write_call_count);
    esp_timer_mock::advance(1);
    responder.loop();
    TEST_ASSERT_EQUAL(ttl < 5U ? 1 : 0, g_mdns_mock.real_write_call_count);
  }
}

void test_bootstrap_deferred_continuations_do_not_survive_invalidation() {
  for (bool reconnect : {false, true}) {
    reset_mocks();
    esp_timer_mock::reset(100000, 0);
    MdnsBootstrapResponder responder;
    TEST_ASSERT_TRUE(responder.setup());
    TEST_ASSERT_TRUE(responder.update(42U));
    auto query = bootstrap_query(BOOTSTRAP_HOST, MDNS_TYPE_A, 1U, 0U, 0x0200U);
    responder.ingest_query(query.data(), query.size(), 0U, 1U, 5353U);
    std::vector<uint8_t> continuation(12U, 0U);
    add_known_answer(&continuation, BOOTSTRAP_HOST, 42U, 5U, MDNS_TYPE_A, 1U, false);
    g_freertos_fail_next_take = true;
    responder.ingest_query(continuation.data(), continuation.size(), 0U, 1U, 5353U);
    if (reconnect) {
      responder.shutdown();
      TEST_ASSERT_TRUE(responder.setup());
    } else {
      TEST_ASSERT_TRUE(responder.update(84U));
    }
    TEST_ASSERT_TRUE(responder.update(42U));
    responder.ingest_query(query.data(), query.size(), 0U, 1U, 5353U);
    esp_timer_mock::advance(400000);
    responder.loop();
    TEST_ASSERT_EQUAL(1, g_mdns_mock.real_write_call_count);
  }
}

void test_bootstrap_deferred_continuations_recover_after_saturation() {
  reset_mocks();
  esp_timer_mock::reset(100000, 0);
  MdnsBootstrapResponder responder;
  TEST_ASSERT_TRUE(responder.setup());
  TEST_ASSERT_TRUE(responder.update(42U));
  auto query = bootstrap_query(BOOTSTRAP_HOST, MDNS_TYPE_A, 1U, 0U, 0x0200U);
  responder.ingest_query(query.data(), query.size(), 0U, 1U, 5353U);
  std::vector<uint8_t> continuation(12U, 0U);
  continuation[2] = 2U;
  for (size_t index = 0U; index < 16U; ++index) {
    g_freertos_fail_next_take = true;
    responder.ingest_query(continuation.data(), continuation.size(), 0U, 2U, 5353U);
  }
  esp_timer_mock::advance(400000);
  responder.loop();
  TEST_ASSERT_EQUAL(1, g_mdns_mock.real_write_call_count);

  const std::string host = nonce_host(1U);
  query = bootstrap_query(host.c_str(), MDNS_TYPE_A, 1U, 0U, 0x0200U);
  responder.ingest_query(query.data(), query.size(), 0U, 1U, 5353U);
  continuation.assign(12U, 0U);
  add_known_answer(&continuation, host.c_str(), 42U, 5U, MDNS_TYPE_A, 1U, false);
  g_freertos_fail_next_take = true;
  responder.ingest_query(continuation.data(), continuation.size(), 0U, 1U, 5353U);
  esp_timer_mock::advance(400000);
  responder.loop();
  TEST_ASSERT_EQUAL(1, g_mdns_mock.real_write_call_count);
}

void test_bootstrap_deferred_known_answers_coalesce_and_reject_malformed_tails() {
  reset_mocks();
  esp_timer_mock::reset(100000, 0);
  MdnsBootstrapResponder responder;
  TEST_ASSERT_TRUE(responder.setup());
  TEST_ASSERT_TRUE(responder.update(42U));
  std::vector<uint8_t> continuation(12U, 0U);
  for (size_t index = 0U; index < 4U; ++index) {
    const std::string host = nonce_host(index);
    const auto query = bootstrap_query(host.c_str(), MDNS_TYPE_A, 1U, 0U, 0x0200U);
    responder.ingest_query(query.data(), query.size(), 0U, 1U, 5353U);
    for (size_t duplicate = 0U; duplicate < 10U; ++duplicate) {
      add_known_answer(&continuation, host.c_str(), 42U, 5U, MDNS_TYPE_A, 1U, false);
    }
  }
  g_freertos_fail_next_take = true;
  responder.ingest_query(continuation.data(), continuation.size(), 0U, 1U, 5353U);
  esp_timer_mock::advance(400000);
  responder.loop();
  TEST_ASSERT_EQUAL(0, g_mdns_mock.real_write_call_count);

  const std::string host = nonce_host(4U);
  const auto query = bootstrap_query(host.c_str(), MDNS_TYPE_A, 1U, 0U, 0x0200U);
  responder.ingest_query(query.data(), query.size(), 0U, 1U, 5353U);
  continuation.assign(12U, 0U);
  add_known_answer(&continuation, host.c_str(), 42U, 5U, MDNS_TYPE_A, 1U, false);
  continuation.push_back(0xffU);
  g_freertos_fail_next_take = true;
  responder.ingest_query(continuation.data(), continuation.size(), 0U, 1U, 5353U);
  g_freertos_fail_next_take = false;
  esp_timer_mock::advance(400000);
  responder.loop();
  TEST_ASSERT_EQUAL(1, g_mdns_mock.real_write_call_count);
}

void test_bootstrap_random_delay_and_tc_extension_are_bounded() {
  for (bool truncated : {false, true}) {
    reset_mocks();
    esp_random_mock::value = UINT32_MAX;
    esp_timer_mock::reset(100000, 0);
    MdnsBootstrapResponder responder;
    TEST_ASSERT_TRUE(responder.setup());
    TEST_ASSERT_TRUE(responder.update(42U));
    auto query = bootstrap_query(BOOTSTRAP_HOST, MDNS_TYPE_A, 1U, 0U, truncated ? 0x0200U : 0U);
    responder.ingest_query(query.data(), query.size(), 0U, 1U, 5353U);
    if (truncated) {
      esp_timer_mock::advance(100000);
      query.assign(12U, 0U);
      query[2] = 2U;
      responder.ingest_query(query.data(), query.size(), 0U, 1U, 5353U);
    }
    esp_timer_mock::advance(truncated ? 499999 : 119999);
    responder.loop();
    TEST_ASSERT_EQUAL(0, g_mdns_mock.real_write_call_count);
    esp_timer_mock::advance(1);
    responder.loop();
    TEST_ASSERT_EQUAL(1, g_mdns_mock.real_write_call_count);
  }
}

void test_bootstrap_coalesces_multicast_and_tracks_each_record_and_interface() {
  reset_mocks();
  esp_timer_mock::reset(100000, 0);
  MdnsBootstrapResponder responder;
  TEST_ASSERT_TRUE(responder.setup());
  TEST_ASSERT_TRUE(responder.update(42U));
  const auto query = bootstrap_query();
  for (uint32_t source : {1U, 2U, 1U, 2U}) responder.ingest_query(query.data(), query.size(), 0U, source, 5353U);
  esp_timer_mock::advance(20000);
  responder.loop();
  TEST_ASSERT_EQUAL(1, g_mdns_mock.real_write_call_count);
  responder.ingest_query(query.data(), query.size(), 0U, 1U, 5353U);
  responder.ingest_query(query.data(), query.size(), 1U, 1U, 5353U);
  esp_timer_mock::advance(20000);
  responder.loop();
  TEST_ASSERT_EQUAL(2, g_mdns_mock.real_write_call_count);
  TEST_ASSERT_EQUAL(1U, g_mdns_mock.last_write_interface);
  esp_timer_mock::advance(979999);
  responder.loop();
  TEST_ASSERT_EQUAL(2, g_mdns_mock.real_write_call_count);
  esp_timer_mock::advance(1);
  responder.loop();
  TEST_ASSERT_EQUAL(3, g_mdns_mock.real_write_call_count);
  TEST_ASSERT_EQUAL(0U, g_mdns_mock.last_write_interface);
  // A previous NSEC does not delay the A record, nor get retransmitted with it.
  responder.update(43U);
  auto aaaa = bootstrap_query(BOOTSTRAP_HOST, MDNS_TYPE_AAAA);
  responder.ingest_query(aaaa.data(), aaaa.size(), 0U, 1U, 5353U);
  esp_timer_mock::advance(20000);
  responder.loop();
  responder.ingest_query(query.data(), query.size(), 0U, 1U, 5353U);
  esp_timer_mock::advance(20000);
  responder.loop();
  TEST_ASSERT_EQUAL(5, g_mdns_mock.real_write_call_count);
  TEST_ASSERT_EQUAL(0U, packet_u16(g_mdns_mock.last_write_packet + 10U));
}

void test_bootstrap_failed_sends_do_not_consume_history_and_reconnect_resets_it() {
  reset_mocks();
  esp_timer_mock::reset(100000, 0);
  MdnsBootstrapResponder responder;
  TEST_ASSERT_TRUE(responder.setup());
  TEST_ASSERT_TRUE(responder.update(42U));
  auto query = bootstrap_query();
  g_mdns_mock.fail_write = true;
  responder.ingest_query(query.data(), query.size(), 0U, 1U, 5353U);
  esp_timer_mock::advance(20000);
  responder.loop();
  TEST_ASSERT_EQUAL(1, g_mdns_mock.real_write_call_count);
  responder.loop();
  TEST_ASSERT_EQUAL(1, g_mdns_mock.real_write_call_count);
  esp_timer_mock::advance(20000);
  g_mdns_mock.fail_write = false;
  responder.loop();
  TEST_ASSERT_EQUAL(2, g_mdns_mock.real_write_call_count);
  responder.update(0U);
  responder.update(42U);
  responder.ingest_query(query.data(), query.size(), 0U, 1U, 5353U);
  esp_timer_mock::advance(20000);
  responder.loop();
  TEST_ASSERT_EQUAL(3, g_mdns_mock.real_write_call_count);
  // Failed unicast sends also leave all eight successful-send budget slots free.
  responder.update(43U);
  query = bootstrap_query(BOOTSTRAP_HOST, MDNS_TYPE_A, 0x8001U);
  g_mdns_mock.fail_write = true;
  responder.ingest_query(query.data(), query.size(), 0U, 1U, 5353U);
  g_mdns_mock.fail_write = false;
  esp_timer_mock::advance(20000);
  responder.loop();
  for (size_t index = 0U; index < 7U; ++index) responder.ingest_query(query.data(), query.size(), 0U, 1U, 5353U);
  TEST_ASSERT_EQUAL(12, g_mdns_mock.real_write_call_count);
  responder.ingest_query(query.data(), query.size(), 0U, 1U, 5353U);
  TEST_ASSERT_EQUAL(12, g_mdns_mock.real_write_call_count);
}

void test_bootstrap_multicast_does_not_cancel_legacy_and_tc_cannot_hold_slots_forever() {
  reset_mocks();
  esp_timer_mock::reset(100000, 0);
  MdnsBootstrapResponder responder;
  TEST_ASSERT_TRUE(responder.setup());
  TEST_ASSERT_TRUE(responder.update(42U));
  auto legacy = bootstrap_query(BOOTSTRAP_HOST, MDNS_TYPE_A, 1U, 0x1234U, 0x0200U);
  responder.ingest_query(legacy.data(), legacy.size(), 0U, 1U, 9999U);
  const auto multicast = bootstrap_query();
  responder.ingest_query(multicast.data(), multicast.size(), 0U, 2U, 5353U);
  esp_timer_mock::advance(20000);
  responder.loop();
  TEST_ASSERT_EQUAL(1, g_mdns_mock.real_write_call_count);
  esp_timer_mock::advance(380000);
  responder.loop();
  TEST_ASSERT_EQUAL(2, g_mdns_mock.real_write_call_count);
  assert_bootstrap_answer(BOOTSTRAP_HOST, 42U, true, 0x1234U);
  TEST_ASSERT_EQUAL(9999U, g_mdns_mock.last_write_destination_port);
  responder.update(43U);
  for (size_t index = 0U; index < 4U; ++index) {
    const auto query = bootstrap_query(nonce_host(index).c_str(), MDNS_TYPE_A, 1U, 0U, 0x0200U);
    responder.ingest_query(query.data(), query.size(), 0U, 1U, 5353U);
  }
  std::vector<uint8_t> continuation(12U, 0U);
  continuation[2] = 2U;
  for (size_t iteration = 0U; iteration < 10U; ++iteration) {
    esp_timer_mock::advance(300000);
    responder.ingest_query(continuation.data(), continuation.size(), 0U, 1U, 5353U);
  }
  TEST_ASSERT_EQUAL(2, g_mdns_mock.real_write_call_count);
  responder.ingest_query(multicast.data(), multicast.size(), 0U, 2U, 5353U);
  esp_timer_mock::advance(20000);
  responder.loop();
  TEST_ASSERT_EQUAL(3, g_mdns_mock.real_write_call_count);
}

void test_bootstrap_wrapper_always_forwards_to_espressif() {
  reset_mocks();
  esp_timer_mock::reset(100000, 0);
  MdnsBootstrapResponder responder;
  TEST_ASSERT_TRUE(responder.setup());
  TEST_ASSERT_TRUE(responder.update(ipv4(192U, 168U, 1U, 42U)));
  std::vector<uint8_t> query = bootstrap_query();
  mdns_rx_packet_t rx{};
  rx.tcpip_if = 1U;
  rx.ip_protocol = MDNS_IP_PROTOCOL_V4;
  rx.src.type = ESP_IPADDR_TYPE_V4;
  rx.src.u_addr.ip4.addr = ipv4(192U, 168U, 1U, 9U);
  rx.src_port = 5353U;
  rx.mock_data = query.data();
  rx.mock_length = query.size();
  mdns_action_t action{};
  action.type = ACTION_RX_HANDLE;
  action.data.rx_handle.packet = &rx;

  __wrap_mdns_priv_receive_action(&action, ACTION_RUN);
  TEST_ASSERT_EQUAL(1, g_mdns_mock.receive_real_call_count);
  query = bootstrap_query("espectre-devices");
  rx.mock_data = query.data();
  rx.mock_length = query.size();
  __wrap_mdns_priv_receive_action(&action, ACTION_RUN);
  TEST_ASSERT_EQUAL(2, g_mdns_mock.receive_real_call_count);
  __wrap_mdns_priv_receive_action(&action, ACTION_CLEANUP);
  TEST_ASSERT_EQUAL(3, g_mdns_mock.receive_real_call_count);
  rx.ip_protocol = MDNS_IP_PROTOCOL_V6;
  __wrap_mdns_priv_receive_action(&action, ACTION_RUN);
  TEST_ASSERT_EQUAL(4, g_mdns_mock.receive_real_call_count);
}

PeerDiscoveryCandidate peer(const char *device_id,
                            const char *hostname,
                            uint32_t address) {
  PeerDiscoveryCandidate candidate;
  candidate.instance = std::string("ESPectre ") + device_id;
  candidate.hostname = hostname;
  candidate.device_id = device_id;
  candidate.name = "Kitchen sensor";
  candidate.frontend = "native";
  candidate.txt_version = ESPECTRE_DNS_SD_TXT_SCHEMA_VERSION;
  candidate.protocol_version = ESPECTRE_PROTOCOL_VERSION;
  candidate.transport = ESPECTRE_DIRECT_HTTP_TRANSPORT;
  candidate.path = ESPECTRE_DIRECT_HTTP_BASE_ENDPOINT;
  candidate.firmware = "3.0.0-rc1";
  candidate.chip = "esp32c3";
  candidate.capabilities = "sensing,motion,devices,csi";
  candidate.port = 80U;
  candidate.ipv4_addresses = {address};
  return candidate;
}

uint32_t ipv4(uint8_t first, uint8_t second, uint8_t third, uint8_t fourth) {
  return static_cast<uint32_t>(first) | (static_cast<uint32_t>(second) << 8U) |
         (static_cast<uint32_t>(third) << 16U) | (static_cast<uint32_t>(fourth) << 24U);
}

struct PeerMdnsFixture {
  mdns_txt_item_t txt[11] = {
      {"device_id", "2222222222222222"},
      {"name", "Office sensor"},
      {"frontend", "native"},
      {"txtvers", "1"},
      {"protovers", "1.0"},
      {"transport", "http"},
      {"path", "/espectre/v1"},
      {"firmware", "3.0.0-rc1"},
      {"chip", "esp32c3"},
      {"capabilities", "sensing,motion,devices"},
      {"mac_address", "02:AA:BB:CC:DD:EE"},
  };
  mdns_ip_addr_t address{};
  mdns_result_t result{};

  PeerMdnsFixture() {
    address.addr.type = ESP_IPADDR_TYPE_V4;
    address.addr.u_addr.ip4.addr = ipv4(192U, 168U, 1U, 42U);
    result.instance_name = const_cast<char *>("ESPectre 2222222222222222");
    result.service_type = const_cast<char *>("_espectre");
    result.proto = const_cast<char *>("_tcp");
    result.hostname = const_cast<char *>("espectre-2222222222222222");
    result.port = 80U;
    result.txt = txt;
    result.txt_count = sizeof(txt) / sizeof(txt[0]);
    result.addr = &address;
  }
};

void test_txtvers_is_passed_last_for_espressif_wire_order() {
  reset_mocks();
  MdnsDiscoveryService service;
  auto config = direct_config();
  config.txt_records.insert(config.txt_records.begin() + 1U, {"txtvers", "1"});
  TEST_ASSERT_TRUE(service.setup(config));
  TEST_ASSERT_EQUAL_STRING("txtvers", g_mdns_mock.txt_keys[4]);
  TEST_ASSERT_EQUAL_STRING("1", g_mdns_mock.txt_values[4]);
  std::reverse(config.txt_records.begin(), config.txt_records.end());
  TEST_ASSERT_TRUE(service.update_txt(config.txt_records));
  TEST_ASSERT_EQUAL_STRING("txtvers", g_mdns_mock.txt_keys[4]);
}

void test_peer_txt_case_duplicates_and_release_announcements() {
  for (const char *firmware : {"3.0.0-rc1", "3.0.0-rc2"}) {
    for (size_t variant = 0U; variant < 4U; ++variant) {
      reset_mocks();
      PeerMdnsFixture fixture;
      fixture.txt[7].value = firmware;
      std::vector<std::string> keys;
      keys.reserve(std::size(fixture.txt));
      for (auto &item : fixture.txt) {
        keys.emplace_back(item.key);
        if (variant != 0U) {
          for (size_t index = 0U; index < keys.back().size(); ++index) {
            if (variant == 1U || index % 2U == 0U) keys.back()[index] = std::toupper(keys.back()[index]);
          }
        }
        item.key = keys.back().c_str();
      }
      std::vector<mdns_txt_item_t> txt(std::begin(fixture.txt), std::end(fixture.txt));
      txt.push_back({"DEVICE_ID", "ffffffffffffffff"});
      txt.push_back({"unknown", nullptr});
      if (variant == 3U) txt.insert(txt.begin(), {"DEVICE_ID", nullptr});
      fixture.result.txt = txt.data();
      fixture.result.txt_count = txt.size();
      fixture.result.service_type = const_cast<char *>("_ESpectre");
      fixture.result.proto = const_cast<char *>("_TCP");
      fixture.result.hostname = const_cast<char *>("ESpectre-2222222222222222");
      fixture.result.port = ESPECTRE_DIRECT_HTTP_PORT;
      g_mdns_mock.async_results = &fixture.result;
      g_mdns_mock.async_get_results_finished = true;
      EspIdfPeerDiscoveryService service;
      service.set_wifi_ready(true);
      PeerDiscoverySnapshot delivered;
      TEST_ASSERT_TRUE(service.start([&](PeerDiscoverySnapshot result) { delivered = std::move(result); }));
      service.loop();
      TEST_ASSERT_EQUAL(variant == 3U ? 0U : 1U, delivered.devices.size());
      if (variant != 3U) {
        TEST_ASSERT_EQUAL_STRING("2222222222222222", delivered.devices[0].device_id.c_str());
        TEST_ASSERT_EQUAL_STRING("Office sensor", delivered.devices[0].name.c_str());
        TEST_ASSERT_EQUAL_STRING("ESpectre-2222222222222222", delivered.devices[0].hostname.c_str());
        TEST_ASSERT_EQUAL_STRING(firmware, delivered.devices[0].firmware.c_str());
        TEST_ASSERT_EQUAL_STRING("02:aa:bb:cc:dd:ee", delivered.devices[0].mac_address.c_str());
      }
    }
  }
  const uint32_t station = ipv4(192U, 168U, 1U, 100U);
  auto first = peer("1111111111111111", "ESPectre-One", ipv4(192U, 168U, 1U, 42U));
  auto second = first;
  second.hostname = "espectre-one";
  second.ipv4_addresses = {ipv4(192U, 168U, 1U, 43U)};
  const auto result = validate_peer_discovery_candidates({first, second}, station, ipv4(255U, 255U, 255U, 0U), 1U, false);
  TEST_ASSERT_EQUAL(1U, result.devices.size());
  TEST_ASSERT_EQUAL(2U, result.devices[0].ipv4_addresses.size());
  TEST_ASSERT_EQUAL_STRING("ESPectre-One", result.devices[0].hostname.c_str());
}

void test_peer_results_are_bounded_validated_sorted_and_serializable() {
  const uint32_t station = ipv4(192U, 168U, 1U, 100U);
  const uint32_t netmask = ipv4(255U, 255U, 255U, 0U);
  PeerDiscoveryCandidate second = peer("2222222222222222", "espectre-2", station + (2U << 24U));
  second.mac_address = "02:AA:BB:CC:DD:EE";
  PeerDiscoveryCandidate micro = peer(
      "3333333333333333", "espectre-3333333333333333", station + (3U << 24U));
  micro.frontend = "micro";
  micro.capabilities = "monitor";
  PeerDiscoveryCandidate first = peer("1111111111111111", "espectre-1", station + (1U << 24U));
  first.ipv4_addresses.push_back(8U | (8U << 8U) | (8U << 16U) | (8U << 24U));
  PeerDiscoveryCandidate malformed = peer("not-an-identity", "bad", station + (3U << 24U));
  PeerDiscoveryCandidate conflict = first;
  conflict.hostname = "conflicting-host";

  const PeerDiscoverySnapshot snapshot = validate_peer_discovery_candidates(
      {second, malformed, first, conflict, micro}, station, netmask, 3000U, false);
  TEST_ASSERT_EQUAL(2U, snapshot.devices.size());
  TEST_ASSERT_EQUAL_STRING("2222222222222222", snapshot.devices[0].device_id.c_str());
  TEST_ASSERT_TRUE(snapshot.rejected_results >= 2U);
  const std::string payload = peer_discovery_snapshot_json(snapshot);
  TEST_ASSERT_TRUE(payload.size() <= ESPECTRE_PEER_DISCOVERY_MAX_RESULT_SIZE);
  TEST_ASSERT_TRUE(payload.find("\"schema_version\":2") != std::string::npos);
  TEST_ASSERT_TRUE(payload.find("\"dns_sd_schema_version\":1") != std::string::npos);
  TEST_ASSERT_TRUE(payload.find("\"protocol_version\":\"1.0\"") != std::string::npos);
  TEST_ASSERT_TRUE(payload.find("192.168.1.102") != std::string::npos);
  TEST_ASSERT_TRUE(payload.find("8.8.8.8") == std::string::npos);
  TEST_ASSERT_TRUE(payload.find("devices") != std::string::npos);
  TEST_ASSERT_TRUE(payload.find("\"frontend\":\"micro\"") != std::string::npos);
  TEST_ASSERT_TRUE(payload.find("\"mac_address\":\"02:aa:bb:cc:dd:ee\"") != std::string::npos);
  TEST_ASSERT_TRUE(snapshot.devices[1].mac_address.empty());
}

void test_discovery_station_mac_is_optional_normalized_and_conflict_checked() {
  esp_wifi_mock_reset();
  const uint8_t mac[] = {0x02, 0xab, 0xcd, 0xef, 0x12, 0x34};
  std::memcpy(g_esp_wifi_mock.mac, mac, sizeof(mac));
  TEST_ASSERT_EQUAL_STRING("02:ab:cd:ef:12:34", read_direct_station_mac_address().c_str());
  g_esp_wifi_mock.get_mac_result = ESP_FAIL;
  TEST_ASSERT_TRUE(read_direct_station_mac_address().empty());
  g_esp_wifi_mock.get_mac_result = ESP_OK;
  g_esp_wifi_mock.mac[0] = 0x03;
  TEST_ASSERT_TRUE(read_direct_station_mac_address().empty());
  std::memset(g_esp_wifi_mock.mac, 0, sizeof(mac));
  TEST_ASSERT_TRUE(read_direct_station_mac_address().empty());
  esp_wifi_mock_reset();

  const uint32_t station = ipv4(192U, 168U, 1U, 100U);
  const uint32_t mask = ipv4(255U, 255U, 255U, 0U);
  auto legacy = peer("1111111111111111", "espectre-one", station);
  for (const char *invalid : {"", "bad", "00:00:00:00:00:00", "ff:ff:ff:ff:ff:ff", "03:ab:cd:ef:12:34"}) {
    auto candidate = legacy;
    candidate.mac_address = invalid;
    const auto snapshot = validate_peer_discovery_candidates({candidate}, station, mask, 1U, false);
    TEST_ASSERT_EQUAL(1U, snapshot.devices.size());
    TEST_ASSERT_TRUE(snapshot.devices[0].mac_address.empty());
    TEST_ASSERT_TRUE(peer_discovery_snapshot_json(snapshot).find("mac_address") == std::string::npos);
  }
  auto advertised = legacy;
  advertised.mac_address = "02:AB:CD:EF:12:34";
  auto merged = validate_peer_discovery_candidates({legacy, advertised}, station, mask, 1U, false);
  TEST_ASSERT_EQUAL(1U, merged.devices.size());
  TEST_ASSERT_EQUAL_STRING("02:ab:cd:ef:12:34", merged.devices[0].mac_address.c_str());
  advertised.mac_address = "02:ab:cd:ef:12:34";
  TEST_ASSERT_EQUAL(1U, validate_peer_discovery_candidates({merged.devices[0], advertised}, station, mask, 1U, false).devices.size());
  advertised.mac_address = "02:ab:cd:ef:12:35";
  const auto conflict = validate_peer_discovery_candidates({merged.devices[0], advertised}, station, mask, 1U, false);
  TEST_ASSERT_TRUE(conflict.devices.empty());
  TEST_ASSERT_EQUAL(1U, conflict.rejected_results);
}

void test_peer_results_reject_every_malformed_and_nonlocal_boundary() {
  const uint32_t station = ipv4(192U, 168U, 1U, 100U);
  const uint32_t netmask = ipv4(255U, 255U, 255U, 0U);
  const PeerDiscoveryCandidate valid = peer("1111111111111111", "espectre-valid", ipv4(192U, 168U, 1U, 42U));
  std::vector<PeerDiscoveryCandidate> candidates{valid};
  auto reject = [&candidates, &valid](auto mutate) {
    PeerDiscoveryCandidate candidate = valid;
    mutate(candidate);
    candidates.push_back(std::move(candidate));
  };
  reject([](auto &candidate) { candidate.instance.assign(64U, 'x'); });
  reject([](auto &candidate) { candidate.hostname = "bad.host"; });
  reject([](auto &candidate) { candidate.device_id = "ABCDEF0123456789"; });
  reject([](auto &candidate) { candidate.name = "bad\nname"; });
  reject([](auto &candidate) { candidate.name = "Caffè\n"; });
  reject([](auto &candidate) { candidate.instance = std::string(62U, 'x') + "è"; });
  reject([](auto &candidate) { candidate.name = "bad\xc3"; });
  reject([](auto &candidate) { candidate.name = "bad\xc3!"; });
  reject([](auto &candidate) { candidate.instance = "bad\x80"; });
  reject([](auto &candidate) { candidate.name = "bad\xc2\x85"; });  // C1 control
  reject([](auto &candidate) { candidate.name = "bad\xe0\x80\x80"; });  // Overlong NUL
  reject([](auto &candidate) { candidate.instance = "bad\xed\xa0\x80"; });  // Surrogate
  reject([](auto &candidate) { candidate.name = "bad\xf4\x90\x80\x80"; });  // Above U+10FFFF
  reject([](auto &candidate) { candidate.frontend = "unknown"; });
  reject([](auto &candidate) { candidate.txt_version = "2"; });
  reject([](auto &candidate) { candidate.protocol_version = "2"; });
  reject([](auto &candidate) { candidate.transport = "websocket"; });
  reject([](auto &candidate) { candidate.path = "/espectre/v1/ws"; });
  reject([](auto &candidate) { candidate.firmware.assign(49U, 'x'); });
  reject([](auto &candidate) { candidate.chip = "esp32.c3"; });
  reject([](auto &candidate) { candidate.capabilities = "monitor,monitor"; });
  reject([](auto &candidate) { candidate.port = 0U; });
  reject([](auto &candidate) { candidate.ipv4_addresses = {ipv4(192U, 168U, 2U, 42U)}; });
  reject([](auto &candidate) { candidate.ipv4_addresses = {ipv4(127U, 0U, 0U, 1U)}; });
  reject([](auto &candidate) { candidate.ipv4_addresses = {ipv4(224U, 0U, 0U, 1U)}; });
  reject([](auto &candidate) { candidate.ipv4_addresses = {ipv4(192U, 168U, 1U, 0U)}; });
  reject([](auto &candidate) { candidate.ipv4_addresses = {ipv4(192U, 168U, 1U, 255U)}; });

  const PeerDiscoverySnapshot snapshot =
      validate_peer_discovery_candidates(candidates, station, netmask, 1U, false);
  TEST_ASSERT_EQUAL(1U, snapshot.devices.size());
  TEST_ASSERT_EQUAL(candidates.size() - 1U, snapshot.rejected_results);
}

void test_peer_results_use_ascii_defaults_for_utf8_labels() {
  const uint32_t station = ipv4(192U, 168U, 1U, 100U);
  auto self = peer("1111111111abcdef", "espectre-self", station);
  self.name = "Caffè";
  self.instance = self.name + " " + self.device_id;
  auto remote = peer("2222222222222222", "espectre-office", ipv4(192U, 168U, 1U, 42U));
  remote.name = "書房";
  remote.instance = "Office sensor";
  auto other = peer("3333333333333333", "espectre-desk", ipv4(192U, 168U, 1U, 43U));
  other.name = "Desk";
  other.instance = "Desk 👻";

  const auto snapshot = validate_peer_discovery_candidates(
      {self, remote, other}, station, ipv4(255U, 255U, 255U, 0U), 3000U, false);
  TEST_ASSERT_EQUAL(0U, snapshot.rejected_results);
  TEST_ASSERT_EQUAL(3U, snapshot.devices.size());
  TEST_ASSERT_EQUAL_STRING("ESPectre C3 abcdef", snapshot.devices[0].name.c_str());
  TEST_ASSERT_EQUAL_STRING("ESPectre 1111111111abcdef", snapshot.devices[0].instance.c_str());
  TEST_ASSERT_EQUAL_STRING("ESPectre C3 222222", snapshot.devices[1].name.c_str());
  TEST_ASSERT_EQUAL_STRING("Office sensor", snapshot.devices[1].instance.c_str());
  TEST_ASSERT_EQUAL_STRING("Desk", snapshot.devices[2].name.c_str());
  TEST_ASSERT_EQUAL_STRING("ESPectre 3333333333333333", snapshot.devices[2].instance.c_str());
  const auto payload = peer_discovery_snapshot_json(snapshot);
  TEST_ASSERT_TRUE(std::all_of(payload.begin(), payload.end(), [](unsigned char ch) {
    return ch >= 0x20U && ch <= 0x7eU;
  }));
}

void test_peer_serialization_counts_separator_at_exact_byte_limit() {
  for (const bool already_truncated : {false, true}) {
    PeerDiscoverySnapshot snapshot;
    snapshot.truncated = already_truncated;
    for (size_t i = 0; i < ESPECTRE_PEER_DISCOVERY_MAX_DEVICES; ++i) {
      const auto id = format_espectre_device_id(i + 1U);
      auto candidate = peer(id.c_str(), "espectre-peer", ipv4(192, 168, 1, 10U + i));
      candidate.mac_address = "02:ab:cd:ef:12:34";
      snapshot.devices.push_back(std::move(candidate));
    }

    // Pad valid names up to the exact response budget, including the final comma and closing brackets.
    const size_t initial_size = peer_discovery_snapshot_json(snapshot).size();
    TEST_ASSERT_TRUE(initial_size < ESPECTRE_PEER_DISCOVERY_MAX_RESULT_SIZE);
    size_t room = ESPECTRE_PEER_DISCOVERY_MAX_RESULT_SIZE - initial_size;
    for (auto &candidate : snapshot.devices) {
      const size_t padding = std::min(room, 63U - candidate.name.size());
      candidate.name.append(padding, 'X');
      room -= padding;
    }
    auto &last = snapshot.devices.back();
    const auto exact = peer_discovery_snapshot_json(snapshot);
    TEST_ASSERT_EQUAL(ESPECTRE_PEER_DISCOVERY_MAX_RESULT_SIZE, exact.size());
    TEST_ASSERT_TRUE(exact.find(last.device_id) != std::string::npos);
    TEST_ASSERT_TRUE(last.name.size() < 63U);
    last.name += "X";
    const auto overflow = peer_discovery_snapshot_json(snapshot);
    TEST_ASSERT_TRUE(overflow.size() <= ESPECTRE_PEER_DISCOVERY_MAX_RESULT_SIZE);
    TEST_ASSERT_TRUE(overflow.find(last.device_id) == std::string::npos);
    TEST_ASSERT_TRUE(overflow.find(R"("truncated":true)") != std::string::npos);
  }
}

void test_peer_results_enforce_address_device_and_serialized_size_limits() {
  const uint32_t station = ipv4(192U, 168U, 1U, 100U);
  const uint32_t netmask = ipv4(255U, 255U, 255U, 0U);
  std::vector<PeerDiscoveryCandidate> candidates;
  for (size_t index = 0U; index < ESPECTRE_PEER_DISCOVERY_MAX_DEVICES + 2U; ++index) {
    char identity[17]{};
    std::snprintf(identity, sizeof(identity), "%016zx", index + 1U);
    PeerDiscoveryCandidate candidate = peer(identity, "espectre-peer", ipv4(192U, 168U, 1U, 10U + index));
    candidate.instance.assign(63U, 'I');
    candidate.mac_address = "02:ab:cd:ef:12:34";
    candidate.hostname = std::string(62U, 'h') + std::to_string(index % 10U);
    candidate.name.assign(63U, 'N');
    candidate.firmware.assign(48U, 'F');
    candidate.chip.assign(16U, 'c');
    candidate.capabilities =
        "aaaaaaaaaa,bbbbbbbbbb,cccccccccc,dddddddddd,eeeeeeeeee,ffffffffff,gggggggggg,hhhhhhhhhh";
    candidate.ipv4_addresses = {
        ipv4(192U, 168U, 1U, 10U + index),
        ipv4(192U, 168U, 1U, 30U + index),
        ipv4(192U, 168U, 1U, 50U + index),
    };
    candidates.push_back(std::move(candidate));
  }

  const PeerDiscoverySnapshot snapshot =
      validate_peer_discovery_candidates(candidates, station, netmask, 3000U, true);
  TEST_ASSERT_EQUAL(ESPECTRE_PEER_DISCOVERY_MAX_DEVICES, snapshot.devices.size());
  TEST_ASSERT_EQUAL(ESPECTRE_PEER_DISCOVERY_MAX_ADDRESSES,
                    snapshot.devices.front().ipv4_addresses.size());
  TEST_ASSERT_TRUE(snapshot.truncated);
  const std::string payload = peer_discovery_snapshot_json(snapshot);
  TEST_ASSERT_TRUE(payload.size() <= ESPECTRE_PEER_DISCOVERY_MAX_RESULT_SIZE);
  TEST_ASSERT_TRUE(payload.find("\"status\":\"timeout\"") != std::string::npos);
  TEST_ASSERT_TRUE(payload.find("\"truncated\":true") != std::string::npos);
}

void test_peer_query_uses_fixed_bounds_and_frees_results_exactly_once() {
  reset_mocks();
  esp_timer_mock::reset(0, 1000);
  PeerMdnsFixture fixture;
  g_mdns_mock.async_results = &fixture.result;
  EspIdfPeerDiscoveryService service;
  service.set_local_candidate(peer("1111111111111111", "espectre-local", ipv4(192U, 168U, 1U, 100U)));
  service.set_wifi_ready(true);
  size_t completion_count = 0U;
  PeerDiscoverySnapshot delivered;
  TEST_ASSERT_TRUE(service.start([&](PeerDiscoverySnapshot snapshot) {
    completion_count += 1U;
    delivered = std::move(snapshot);
  }));
  TEST_ASSERT_EQUAL(ESPECTRE_PEER_DISCOVERY_TIMEOUT_MS, g_mdns_mock.last_query_timeout_ms);
  TEST_ASSERT_EQUAL(ESPECTRE_PEER_DISCOVERY_MAX_DEVICES * 2U, g_mdns_mock.last_query_max_results);
  TEST_ASSERT_EQUAL_STRING("_espectre", g_mdns_mock.service_type);
  TEST_ASSERT_EQUAL_STRING("_tcp", g_mdns_mock.service_proto);

  service.loop();
  TEST_ASSERT_EQUAL(0U, completion_count);
  TEST_ASSERT_EQUAL(0, g_mdns_mock.query_results_free_call_count);
  g_mdns_mock.async_get_results_finished = true;
  service.loop();
  TEST_ASSERT_EQUAL(1U, completion_count);
  TEST_ASSERT_EQUAL(2U, delivered.devices.size());
  TEST_ASSERT_EQUAL_STRING(read_direct_station_mac_address().c_str(), delivered.devices[0].mac_address.c_str());
  TEST_ASSERT_EQUAL(1, g_mdns_mock.query_results_free_call_count);
  TEST_ASSERT_EQUAL(1, g_mdns_mock.async_delete_call_count);
  TEST_ASSERT_TRUE(&fixture.result == g_mdns_mock.last_freed_results);
  service.loop();
  TEST_ASSERT_EQUAL(1, g_mdns_mock.query_results_free_call_count);
  TEST_ASSERT_EQUAL(1, g_mdns_mock.async_delete_call_count);
}

std::vector<uint8_t> peer_ptr_response(const std::string &instance, uint8_t ttl = 120U) {
  std::vector<uint8_t> packet{0, 0, 0x84, 0, 0, 0, 0, 1, 0, 0, 0, 0};
  packet.insert(packet.end(), {9, '_', 'E', 's', 'p', 'e', 'c', 't', 'r', 'e'});
  append_dns_name(&packet, "_tcp");
  packet.insert(packet.end(), {0, MDNS_TYPE_PTR, 0, 1, 0, 0, 0, ttl, 0,
                               static_cast<uint8_t>(instance.size() + 3U),
                               static_cast<uint8_t>(instance.size())});
  packet.insert(packet.end(), instance.begin(), instance.end());
  packet.insert(packet.end(), {0xc0, 0x0c});  // Compressed _espectre._tcp.local.
  return packet;
}

void receive_mdns(const std::vector<uint8_t> &packet) {
  mdns_rx_packet_t rx{};
  rx.ip_protocol = MDNS_IP_PROTOCOL_V4;
  rx.src_port = 5353U;
  rx.mock_data = packet.data();
  rx.mock_length = packet.size();
  mdns_action_t action{};
  action.type = ACTION_RX_HANDLE;
  action.data.rx_handle.packet = &rx;
  const int forwarded = g_mdns_mock.receive_real_call_count;
  __wrap_mdns_priv_receive_action(&action, ACTION_RUN);
  TEST_ASSERT_EQUAL(forwarded + 1, g_mdns_mock.receive_real_call_count);
}

void test_peer_query_recovers_filtered_ptr_from_wire_only_during_matching_browse() {
  reset_mocks();
  esp_timer_mock::reset(0, 0);
  MdnsDiscoveryService responder;
  TEST_ASSERT_TRUE(responder.setup(direct_config()));
  responder.on_wifi_connected();
  PeerMdnsFixture peer;
  const auto packet = peer_ptr_response(peer.result.instance_name);
  EspIdfPeerDiscoveryService service;
  service.set_wifi_ready(true);
  g_mdns_mock.async_get_results_finished = true;
  size_t completions = 0U;
  PeerDiscoverySnapshot delivered;
  auto capture = [&](PeerDiscoverySnapshot snapshot) {
    ++completions;
    delivered = std::move(snapshot);
  };
  receive_mdns(peer_ptr_response("Previous scan"));
  TEST_ASSERT_TRUE(service.start(capture));
  // The locally advertised service causes Espressif to filter the PTR.
  // No result at all is returned by the one-shot query.
  receive_mdns(packet);
  receive_mdns(peer_ptr_response("espectre 2222222222222222"));
  receive_mdns(peer_ptr_response("Withdrawn"));
  receive_mdns(peer_ptr_response("Withdrawn", 0U));
  auto invalid = peer_ptr_response("Foreign service");
  invalid[14] = 'x';
  receive_mdns(invalid);
  invalid = peer_ptr_response("Known answer");
  invalid[2] = 0;
  receive_mdns(invalid);
  invalid = peer_ptr_response("Malformed tail");
  invalid.push_back(1);
  receive_mdns(invalid);
  invalid = peer_ptr_response("Bad pointer");
  invalid.back() = 0;
  receive_mdns(invalid);
  service.loop();
  TEST_ASSERT_EQUAL(3, g_mdns_mock.async_new_call_count);
  TEST_ASSERT_EQUAL_STRING(peer.result.instance_name, g_mdns_mock.last_query_name);
  TEST_ASSERT_EQUAL(0U, completions);
  g_mdns_mock.async_results = &peer.result;
  service.loop();
  TEST_ASSERT_EQUAL(1U, completions);
  TEST_ASSERT_EQUAL(1U, delivered.devices.size());
  TEST_ASSERT_EQUAL(0U, delivered.rejected_results);
  TEST_ASSERT_EQUAL_STRING("2222222222222222", delivered.devices.front().device_id.c_str());

  // A full result takes precedence over a duplicate wire hint.
  TEST_ASSERT_TRUE(service.start(capture));
  receive_mdns(packet);
  service.loop();
  TEST_ASSERT_EQUAL(2U, completions);
  TEST_ASSERT_EQUAL(4, g_mdns_mock.async_new_call_count);
  TEST_ASSERT_EQUAL(1U, delivered.devices.size());
  // The latest announcement also applies to previously complete records.
  for (const bool reannounced : {false, true}) {
    TEST_ASSERT_TRUE(service.start(capture));
    receive_mdns(peer_ptr_response(peer.result.instance_name, 0U));
    if (reannounced) receive_mdns(packet);
    service.loop();
    TEST_ASSERT_EQUAL(reannounced ? 1U : 0U, delivered.devices.size());
  }
  g_mdns_mock.async_results = nullptr;
  TEST_ASSERT_TRUE(service.start(capture));
  receive_mdns(packet);
  service.shutdown();
  service.set_wifi_ready(true);
  TEST_ASSERT_TRUE(service.start(capture));
  service.loop();
  TEST_ASSERT_EQUAL(5U, completions);
  TEST_ASSERT_TRUE(delivered.devices.empty());
  TEST_ASSERT_EQUAL(8, g_mdns_mock.async_new_call_count);
  responder.shutdown();
}

void test_peer_wire_browse_excludes_self_and_has_a_single_owner() {
  reset_mocks();
  EspIdfPeerDiscoveryService first, second;
  auto self = peer("1111111111111111", "office", ipv4(192, 168, 1, 100));
  const auto advertised = peer_ptr_response(self.instance);
  self.instance = "My office " + self.device_id;
  first.set_local_candidate(self);
  first.set_wifi_ready(true);
  second.set_wifi_ready(true);
  g_mdns_mock.async_get_results_finished = true;
  PeerDiscoverySnapshot delivered;
  TEST_ASSERT_TRUE(first.start([&](PeerDiscoverySnapshot snapshot) { delivered = std::move(snapshot); }));
  TEST_ASSERT_FALSE(second.ready());
  TEST_ASSERT_FALSE(second.start([](PeerDiscoverySnapshot) {}));
  second.shutdown();
  TEST_ASSERT_FALSE(second.ready());
  receive_mdns(advertised);
  receive_mdns(peer_ptr_response(self.instance));
  first.loop();
  TEST_ASSERT_EQUAL(1, g_mdns_mock.async_new_call_count);
  TEST_ASSERT_EQUAL(1U, delivered.devices.size());
  TEST_ASSERT_EQUAL(0U, delivered.rejected_results);
  second.set_wifi_ready(true);
  TEST_ASSERT_TRUE(second.start([](PeerDiscoverySnapshot) {}));
  second.loop();
  TEST_ASSERT_TRUE(second.ready());
}

void test_peer_wire_browse_caps_distinct_names_and_reports_truncation() {
  reset_mocks();
  esp_timer_mock::reset(0, 0);
  EspIdfPeerDiscoveryService service;
  service.set_wifi_ready(true);
  g_mdns_mock.async_get_results_finished = true;
  PeerDiscoverySnapshot delivered;
  TEST_ASSERT_TRUE(service.start([&](PeerDiscoverySnapshot snapshot) { delivered = std::move(snapshot); }));
  const size_t limit = g_mdns_mock.last_query_max_results;
  for (size_t i = 0U; i <= limit; ++i) {
    receive_mdns(peer_ptr_response("sensor-" + std::to_string(i)));
  }
  esp_timer_mock::advance(4200000);
  service.loop();
  TEST_ASSERT_EQUAL(1, g_mdns_mock.async_new_call_count);
  TEST_ASSERT_TRUE(delivered.timed_out);
  TEST_ASSERT_TRUE(delivered.truncated);
  TEST_ASSERT_EQUAL(limit, delivered.rejected_results);
}

void test_peer_query_resolves_ptr_only_instance_and_chains_address_lookup() {
  reset_mocks();
  esp_timer_mock::reset(0, 0);
  PeerMdnsFixture browse;
  browse.result.hostname = nullptr;
  browse.result.port = 0;
  browse.result.txt = nullptr;
  browse.result.txt_count = 0;
  browse.result.addr = nullptr;
  g_mdns_mock.async_results = &browse.result;
  g_mdns_mock.async_get_results_finished = true;
  g_mdns_mock.lookup_result = [](const char *name, uint16_t type) -> mdns_result_t * {
    static PeerMdnsFixture source;
    static mdns_result_t srv{}, txt{}, address{};
    if (type == MDNS_TYPE_A && std::strcmp(name, source.result.hostname) == 0) {
      address.hostname = source.result.hostname;
      address.addr = source.result.addr;
      return &address;
    }
    if (std::strcmp(name, source.result.instance_name) != 0) return nullptr;
    if (type == MDNS_TYPE_SRV) {
      srv.instance_name = source.result.instance_name;
      srv.hostname = source.result.hostname;
      srv.port = source.result.port;
      return &srv;
    }
    if (type == MDNS_TYPE_TXT) {
      // The standalone ESP-IDF TXT result contains only the TXT items.
      txt.txt = source.result.txt;
      txt.txt_count = source.result.txt_count;
      return &txt;
    }
    return nullptr;
  };
  EspIdfPeerDiscoveryService service;
  service.set_wifi_ready(true);
  PeerDiscoverySnapshot delivered;
  size_t completions = 0;
  TEST_ASSERT_TRUE(service.start([&](PeerDiscoverySnapshot snapshot) {
    delivered = std::move(snapshot);
    ++completions;
  }));
  esp_timer_mock::advance(3000000);
  service.loop();
  TEST_ASSERT_TRUE(service.active());
  TEST_ASSERT_FALSE(service.start([](PeerDiscoverySnapshot) {}));
  TEST_ASSERT_EQUAL(3, g_mdns_mock.async_new_call_count);
  g_mdns_mock.async_get_results_finished = false;
  service.loop();
  TEST_ASSERT_EQUAL(0U, g_mdns_mock.last_get_results_timeout_ms);
  TEST_ASSERT_EQUAL(0U, completions);
  g_mdns_mock.async_get_results_finished = true;
  service.loop();
  TEST_ASSERT_EQUAL(MDNS_TYPE_A, g_mdns_mock.last_query_type);
  TEST_ASSERT_EQUAL_STRING("espectre-2222222222222222", g_mdns_mock.last_query_name);
  service.loop();
  TEST_ASSERT_EQUAL(1U, completions);
  TEST_ASSERT_TRUE(service.ready());
  TEST_ASSERT_FALSE(delivered.timed_out);
  TEST_ASSERT_EQUAL(1U, delivered.devices.size());
  TEST_ASSERT_EQUAL_STRING("2222222222222222", delivered.devices[0].device_id.c_str());
  TEST_ASSERT_EQUAL_STRING("Office sensor", delivered.devices[0].name.c_str());
  TEST_ASSERT_EQUAL(80, delivered.devices[0].port);
  TEST_ASSERT_EQUAL(ipv4(192, 168, 1, 42), delivered.devices[0].ipv4_addresses.at(0));
  TEST_ASSERT_EQUAL(4, g_mdns_mock.query_results_free_call_count);
  TEST_ASSERT_EQUAL(4, g_mdns_mock.async_delete_call_count);
}

void test_peer_query_recovers_only_missing_records_and_revalidates_addresses() {
  for (const auto type : {MDNS_TYPE_A, MDNS_TYPE_SRV, MDNS_TYPE_TXT}) {
    reset_mocks();
    PeerMdnsFixture browse, answer;
    if (type == MDNS_TYPE_A) {
      browse.result.addr = nullptr;
    } else if (type == MDNS_TYPE_SRV) {
      browse.result.hostname = nullptr;
      browse.result.port = 0;
      browse.result.addr = nullptr;
    } else {
      browse.result.txt = nullptr;
      browse.result.txt_count = 0;
    }
    EspIdfPeerDiscoveryService service;
    service.set_wifi_ready(true);
    PeerDiscoverySnapshot delivered;
    g_mdns_mock.async_get_results_finished = true;
    for (bool on_link : {true, false}) {
      answer.address.addr.u_addr.ip4.addr = ipv4(192, 168, on_link ? 1 : 2, 42);
      g_mdns_mock.async_results = &browse.result;
      TEST_ASSERT_TRUE(service.start([&](PeerDiscoverySnapshot snapshot) { delivered = std::move(snapshot); }));
      service.loop();
      TEST_ASSERT_EQUAL(type, g_mdns_mock.last_query_type);
      TEST_ASSERT_EQUAL_STRING(type == MDNS_TYPE_A ? browse.result.hostname : browse.result.instance_name,
                               g_mdns_mock.last_query_name);
      g_mdns_mock.async_results = &answer.result;
      service.loop();
      TEST_ASSERT_FALSE(service.active());
      TEST_ASSERT_FALSE(delivered.timed_out);
      // TXT resolution must not replace the address from the original response.
      TEST_ASSERT_EQUAL(on_link || type == MDNS_TYPE_TXT ? 1U : 0U, delivered.devices.size());
    }
    TEST_ASSERT_EQUAL(4, g_mdns_mock.async_new_call_count);
    TEST_ASSERT_EQUAL(4, g_mdns_mock.async_delete_call_count);
  }
}

void test_peer_query_keeps_complete_results_on_resolution_failure_and_cleans_up() {
  for (const auto failure : {"timeout", "budget", "allocation", "shutdown", "disconnect"}) {
    reset_mocks();
    esp_timer_mock::reset(0, 0);
    PeerMdnsFixture complete, incomplete;
    incomplete.result.instance_name = const_cast<char *>("Other sensor");
    incomplete.result.hostname = const_cast<char *>("other");
    incomplete.txt[0].value = "3333333333333333";
    incomplete.result.addr = nullptr;
    complete.result.next = &incomplete.result;
    g_mdns_mock.async_get_results_finished = true;
    g_mdns_mock.async_results = &complete.result;
    EspIdfPeerDiscoveryService service;
    service.set_wifi_ready(true);
    PeerDiscoverySnapshot delivered;
    size_t completions = 0;
    TEST_ASSERT_TRUE(service.start([&](PeerDiscoverySnapshot snapshot) {
      delivered = std::move(snapshot);
      ++completions;
    }));
    const std::string mode(failure);
    if (mode == "allocation") g_mdns_mock.async_new_succeeds = false;
    esp_timer_mock::advance(mode == "budget" ? 4500000 : 3000000);
    service.loop();
    g_mdns_mock.async_results = nullptr;
    if (mode == "shutdown") service.shutdown();
    if (mode == "disconnect") service.set_wifi_ready(false);
    service.loop();
    TEST_ASSERT_FALSE(service.active());
    TEST_ASSERT_EQUAL(mode == "budget" || mode == "allocation" ? 1 : 2, g_mdns_mock.async_delete_call_count);
    TEST_ASSERT_EQUAL(g_mdns_mock.async_delete_call_count, g_mdns_mock.query_results_free_call_count);
    if (mode == "shutdown" || mode == "disconnect") {
      TEST_ASSERT_EQUAL(0U, completions);
    } else {
      TEST_ASSERT_EQUAL(1U, completions);
      TEST_ASSERT_EQUAL(1U, delivered.devices.size());
      TEST_ASSERT_EQUAL_STRING("2222222222222222", delivered.devices[0].device_id.c_str());
      TEST_ASSERT_EQUAL(1U, delivered.rejected_results);
      TEST_ASSERT_EQUAL(mode != "allocation", delivered.timed_out);
    }
  }
}

void test_peer_query_limits_concurrent_lookups_and_drains_late_answers_after_delivery() {
  reset_mocks();
  esp_timer_mock::reset(0, 0);
  PeerMdnsFixture complete;
  PeerMdnsFixture incomplete[6];
  char hosts[6][24]{};
  char ids[6][17]{};
  mdns_result_t *last = &complete.result;
  for (size_t index = 0U; index < std::size(incomplete); ++index) {
    auto &entry = incomplete[index];
    std::snprintf(hosts[index], sizeof(hosts[index]), "sensor-%u", static_cast<unsigned>(index));
    std::snprintf(ids[index], sizeof(ids[index]), "%016x", static_cast<unsigned>(index + 1U));
    entry.result.hostname = hosts[index];
    entry.result.instance_name = hosts[index];
    entry.txt[0].value = ids[index];
    entry.result.addr = nullptr;
    last->next = &entry.result;
    last = last->next;
  }
  g_mdns_mock.async_results = &complete.result;
  g_mdns_mock.async_get_results_finished = true;
  EspIdfPeerDiscoveryService service;
  service.set_wifi_ready(true);
  size_t completions = 0U;
  PeerDiscoverySnapshot delivered;
  TEST_ASSERT_TRUE(service.start([&](PeerDiscoverySnapshot snapshot) {
    ++completions;
    delivered = std::move(snapshot);
  }));
  esp_timer_mock::advance(3000000);
  service.loop();
  TEST_ASSERT_EQUAL(5, g_mdns_mock.async_new_call_count);  // One PTR and four active A queries.
  g_mdns_mock.async_get_results_finished = false;
  esp_timer_mock::advance(1200000);
  service.loop();
  TEST_ASSERT_EQUAL(1U, completions);
  TEST_ASSERT_TRUE(delivered.timed_out);
  TEST_ASSERT_EQUAL(1U, delivered.devices.size());
  TEST_ASSERT_EQUAL(6U, delivered.rejected_results);
  TEST_ASSERT_EQUAL(0U, g_mdns_mock.last_get_results_timeout_ms);
  TEST_ASSERT_TRUE(service.active());
  g_mdns_mock.async_get_results_finished = true;
  service.loop();
  TEST_ASSERT_TRUE(service.ready());
  TEST_ASSERT_EQUAL(1U, completions);
  TEST_ASSERT_EQUAL(5, g_mdns_mock.async_new_call_count);
  TEST_ASSERT_EQUAL(5, g_mdns_mock.async_delete_call_count);
  TEST_ASSERT_EQUAL(5, g_mdns_mock.query_results_free_call_count);
}

void test_peer_query_rejects_allocation_failure_without_leaking_state() {
  reset_mocks();
  EspIdfPeerDiscoveryService service;
  service.set_wifi_ready(true);
  g_mdns_mock.async_new_succeeds = false;
  TEST_ASSERT_FALSE(service.start([](PeerDiscoverySnapshot) {}));
  TEST_ASSERT_FALSE(service.active());
  TEST_ASSERT_EQUAL(0, g_mdns_mock.async_delete_call_count);
  TEST_ASSERT_EQUAL(0, g_mdns_mock.query_results_free_call_count);

  g_mdns_mock.async_new_succeeds = true;
  TEST_ASSERT_TRUE(service.start([](PeerDiscoverySnapshot) {}));
  service.shutdown();
  TEST_ASSERT_FALSE(service.active());
  TEST_ASSERT_EQUAL(1, g_mdns_mock.async_delete_call_count);
  TEST_ASSERT_EQUAL(1, g_mdns_mock.query_results_free_call_count);
}

void test_peer_query_suppresses_delivery_after_wifi_loss() {
  reset_mocks();
  PeerMdnsFixture fixture;
  g_mdns_mock.async_results = &fixture.result;
  EspIdfPeerDiscoveryService service;
  service.set_wifi_ready(true);
  size_t completion_count = 0U;
  TEST_ASSERT_TRUE(service.start([&](PeerDiscoverySnapshot) { completion_count += 1U; }));
  service.set_wifi_ready(false);
  g_mdns_mock.async_get_results_finished = true;
  service.loop();
  TEST_ASSERT_EQUAL(0U, completion_count);
  TEST_ASSERT_FALSE(service.active());
  TEST_ASSERT_EQUAL(1, g_mdns_mock.query_results_free_call_count);
  TEST_ASSERT_EQUAL(1, g_mdns_mock.async_delete_call_count);
}

void test_peer_shutdown_retains_late_queries_and_retries_delete_without_retaking_results() {
  for (const bool resolving : {false, true}) {
    reset_mocks();
    esp_timer_mock::reset(0, 0);
    PeerMdnsFixture partial;
    partial.result.hostname = nullptr;
    partial.result.txt_count = 0U;
    g_mdns_mock.async_results = &partial.result;
    EspIdfPeerDiscoveryService service;
    service.set_wifi_ready(true);
    size_t completions = 0;
    TEST_ASSERT_TRUE(service.start([&](PeerDiscoverySnapshot) { ++completions; }));
    if (resolving) {
      g_mdns_mock.async_get_results_finished = true;
      service.loop();
      g_mdns_mock.async_get_results_finished = false;
    }
    const int pending = resolving ? 2 : 1;
    const int freed = g_mdns_mock.query_results_free_call_count;
    g_mdns_mock.async_wait_expires = true;
    service.shutdown();
    TEST_ASSERT_TRUE(service.active());
    TEST_ASSERT_EQUAL(pending, g_mdns_mock.async_active_count);
    TEST_ASSERT_EQUAL(freed, g_mdns_mock.async_delete_call_count);
    TEST_ASSERT_EQUAL(freed, g_mdns_mock.query_results_free_call_count);
    service.set_wifi_ready(true);
    TEST_ASSERT_FALSE(service.start([](PeerDiscoverySnapshot) {}));
    g_mdns_mock.async_get_results_finished = true;
    g_mdns_mock.async_delete_result = ESP_ERR_INVALID_STATE;
    service.loop();
    const int polls = g_mdns_mock.async_get_results_call_count;
    TEST_ASSERT_EQUAL(pending, g_mdns_mock.async_active_count);
    TEST_ASSERT_EQUAL(freed, g_mdns_mock.query_results_free_call_count);
    g_mdns_mock.async_delete_result = ESP_OK;
    service.loop();
    TEST_ASSERT_TRUE(service.ready());
    TEST_ASSERT_EQUAL(polls, g_mdns_mock.async_get_results_call_count);
    TEST_ASSERT_EQUAL(0, g_mdns_mock.async_active_count);
    TEST_ASSERT_EQUAL(freed + pending, g_mdns_mock.query_results_free_call_count);
    TEST_ASSERT_EQUAL(0U, completions);
    service.shutdown();
    TEST_ASSERT_EQUAL(freed + pending, g_mdns_mock.query_results_free_call_count);
  }
}

void test_peer_destructor_hands_late_queries_to_responder_without_blocking() {
  reset_mocks();
  size_t completions = 0U;
  MdnsBootstrapResponder responder;
  TEST_ASSERT_TRUE(responder.setup());
  {
    EspIdfPeerDiscoveryService service;
    service.set_wifi_ready(true);
    TEST_ASSERT_TRUE(service.start([&](PeerDiscoverySnapshot) { ++completions; }));
    g_mdns_mock.async_wait_expires = true;
  }
  EspIdfPeerDiscoveryService next;
  next.set_wifi_ready(true);
  TEST_ASSERT_FALSE(next.start([](PeerDiscoverySnapshot) {}));
  TEST_ASSERT_EQUAL(1, g_mdns_mock.async_active_count);
  g_mdns_mock.async_get_results_finished = true;
  responder.loop();
  responder.loop();
  TEST_ASSERT_TRUE(next.ready());
  TEST_ASSERT_EQUAL(0U, completions);
  TEST_ASSERT_EQUAL(0, g_mdns_mock.async_active_count);
  TEST_ASSERT_EQUAL(1, g_mdns_mock.async_delete_call_count);
  TEST_ASSERT_EQUAL(1, g_mdns_mock.query_results_free_call_count);
}

void test_owned_responder_releases_late_search_before_restart() {
  reset_mocks();
  MdnsDiscoveryService responder;
  TEST_ASSERT_TRUE(responder.setup(direct_config()));
  {
    EspIdfPeerDiscoveryService service;
    service.set_wifi_ready(true);
    TEST_ASSERT_TRUE(service.start([](PeerDiscoverySnapshot) {}));
    g_mdns_mock.async_wait_expires = true;
  }
  TEST_ASSERT_EQUAL(1, g_mdns_mock.async_active_count);
  responder.shutdown();
  TEST_ASSERT_EQUAL(0, g_mdns_mock.async_active_count);
  const int polls = g_mdns_mock.async_get_results_call_count;
  TEST_ASSERT_TRUE(responder.setup(direct_config()));
  EspIdfPeerDiscoveryService next;
  next.set_wifi_ready(true);
  TEST_ASSERT_TRUE(next.start([](PeerDiscoverySnapshot) {}));
  TEST_ASSERT_EQUAL(polls, g_mdns_mock.async_get_results_call_count);
  g_mdns_mock.async_get_results_finished = true;
  next.loop();
  TEST_ASSERT_TRUE(next.ready());
  responder.shutdown();
}

void test_peer_query_repeated_cancellation_releases_each_operation_once() {
  reset_mocks();
  EspIdfPeerDiscoveryService service;
  size_t completion_count = 0U;
  for (size_t iteration = 0U; iteration < 4U; ++iteration) {
    service.set_wifi_ready(true);
    TEST_ASSERT_TRUE(service.start([&](PeerDiscoverySnapshot) { completion_count += 1U; }));
    TEST_ASSERT_TRUE(service.active());
    service.shutdown();
    service.shutdown();
    TEST_ASSERT_FALSE(service.active());
    TEST_ASSERT_EQUAL(iteration + 1U,
                      static_cast<size_t>(g_mdns_mock.async_delete_call_count));
    TEST_ASSERT_EQUAL(iteration + 1U,
                      static_cast<size_t>(g_mdns_mock.query_results_free_call_count));
  }
  TEST_ASSERT_EQUAL(0U, completion_count);
}

}  // namespace

int main() {
  espectre::test::begin_suite();
  RUN_TEST(test_esphome_direct_advertises_custom_ports_without_answering_browser_bootstrap);
  RUN_TEST(test_registers_identity_service_and_txt);
  RUN_TEST(test_txtvers_is_passed_last_for_espressif_wire_order);
  RUN_TEST(test_peer_txt_case_duplicates_and_release_announcements);
  RUN_TEST(test_follows_wifi_lifecycle_and_updates_txt_atomically);
  RUN_TEST(test_does_not_free_mdns_owned_by_another_component);
  RUN_TEST(test_attaches_without_mutating_existing_responder_identity);
  RUN_TEST(test_initializes_missing_shared_responder_with_fallback_hostname);
  RUN_TEST(test_bootstrap_answers_multicast_a_after_bounded_delay);
  RUN_TEST(test_bootstrap_handles_qu_and_legacy_unicast);
  RUN_TEST(test_bootstrap_answers_chrome_a_with_compressed_aaaa_question);
  RUN_TEST(test_bootstrap_negates_aaaa_without_advertising_ipv6);
  RUN_TEST(test_bootstrap_rejects_static_invalid_and_unsupported_queries);
  RUN_TEST(test_bootstrap_requires_ipv4_and_cancels_pending_responses);
  RUN_TEST(test_bootstrap_bounds_pending_pool_and_global_rate);
  RUN_TEST(test_bootstrap_compression_any_and_multiple_questions);
  RUN_TEST(test_bootstrap_rejects_malformed_compression_and_record_tails);
  RUN_TEST(test_bootstrap_known_answers_match_content_class_name_and_ttl);
  RUN_TEST(test_bootstrap_tc_continuations_and_independent_requesters);
  RUN_TEST(test_bootstrap_deferred_continuations_preserve_ttl_and_delay);
  RUN_TEST(test_bootstrap_deferred_continuations_do_not_survive_invalidation);
  RUN_TEST(test_bootstrap_deferred_continuations_recover_after_saturation);
  RUN_TEST(test_bootstrap_deferred_known_answers_coalesce_and_reject_malformed_tails);
  RUN_TEST(test_bootstrap_random_delay_and_tc_extension_are_bounded);
  RUN_TEST(test_bootstrap_coalesces_multicast_and_tracks_each_record_and_interface);
  RUN_TEST(test_bootstrap_failed_sends_do_not_consume_history_and_reconnect_resets_it);
  RUN_TEST(test_bootstrap_multicast_does_not_cancel_legacy_and_tc_cannot_hold_slots_forever);
  RUN_TEST(test_bootstrap_wrapper_always_forwards_to_espressif);
  RUN_TEST(test_peer_results_are_bounded_validated_sorted_and_serializable);
  RUN_TEST(test_discovery_station_mac_is_optional_normalized_and_conflict_checked);
  RUN_TEST(test_peer_results_reject_every_malformed_and_nonlocal_boundary);
  RUN_TEST(test_peer_results_use_ascii_defaults_for_utf8_labels);
  RUN_TEST(test_peer_serialization_counts_separator_at_exact_byte_limit);
  RUN_TEST(test_peer_results_enforce_address_device_and_serialized_size_limits);
  RUN_TEST(test_peer_query_uses_fixed_bounds_and_frees_results_exactly_once);
  RUN_TEST(test_peer_query_recovers_filtered_ptr_from_wire_only_during_matching_browse);
  RUN_TEST(test_peer_wire_browse_excludes_self_and_has_a_single_owner);
  RUN_TEST(test_peer_wire_browse_caps_distinct_names_and_reports_truncation);
  RUN_TEST(test_peer_query_resolves_ptr_only_instance_and_chains_address_lookup);
  RUN_TEST(test_peer_query_recovers_only_missing_records_and_revalidates_addresses);
  RUN_TEST(test_peer_query_keeps_complete_results_on_resolution_failure_and_cleans_up);
  RUN_TEST(test_peer_query_limits_concurrent_lookups_and_drains_late_answers_after_delivery);
  RUN_TEST(test_peer_query_rejects_allocation_failure_without_leaking_state);
  RUN_TEST(test_peer_query_suppresses_delivery_after_wifi_loss);
  RUN_TEST(test_peer_shutdown_retains_late_queries_and_retries_delete_without_retaking_results);
  RUN_TEST(test_peer_destructor_hands_late_queries_to_responder_without_blocking);
  RUN_TEST(test_owned_responder_releases_late_search_before_restart);
  RUN_TEST(test_peer_query_repeated_cancellation_releases_each_operation_once);
  return espectre::test::end_suite();
}

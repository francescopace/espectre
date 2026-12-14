/*
 * ESPectre - CSI Traffic Service Unit Tests
 *
 * Exercises shared traffic policy without opening platform sockets.
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#include "test_harness.h"

#include <cstring>

#include "csi_traffic_fakes.h"
#include "csi_traffic_service.h"

using namespace espectre;
using namespace espectre::test;

void setUp(void) {}

void tearDown(void) {}

void test_csi_traffic_service_selects_external_ingress_and_reports_diagnostics(void) {
  FakeCsiTrafficGenerator generator;
  FakeCsiTrafficIngress ingress;
  CsiTrafficService service(generator, ingress);
  CsiTrafficServiceConfig config;
  config.mode = TrafficGeneratorMode::EXTERNAL_HOST;
  config.udp_port = 6001U;
  config.multicast_group = "239.12.12.12";

  service.init(config);
  TEST_ASSERT_EQUAL(6001U, ingress.port);
  TEST_ASSERT_EQUAL_STRING("239.12.12.12", ingress.multicast_group.c_str());
  TEST_ASSERT_EQUAL(RUNTIME_CSI_TRAFFIC_MARKER_LENGTH, ingress.expected_payload.size());
  TEST_ASSERT_TRUE(std::memcmp(RUNTIME_CSI_TRAFFIC_MARKER_BYTES,
                               ingress.expected_payload.data(),
                               RUNTIME_CSI_TRAFFIC_MARKER_LENGTH) == 0);

  TEST_ASSERT_TRUE(service.start());
  TEST_ASSERT_EQUAL(0U, generator.start_calls);
  TEST_ASSERT_EQUAL(1U, ingress.start_calls);

  generator.send_successes = 99U;
  ingress.packets_received = 3U;
  ingress.last_sender = {0x0100007FU, 1234U};
  service.loop();
  TEST_ASSERT_EQUAL(1U, ingress.loop_calls);
  TEST_ASSERT_EQUAL(3U, service.get_packets_received());
  TEST_ASSERT_EQUAL(0U, service.get_generator_packets_total());
  TEST_ASSERT_TRUE(service.track_replies(true));
  TEST_ASSERT_FALSE(generator.tracking);
  TEST_ASSERT_EQUAL(3U, service.reply_count());

  UdpDatagramPeer sender{};
  TEST_ASSERT_TRUE(service.get_last_sender(&sender));
  TEST_ASSERT_EQUAL(0x0100007FU, sender.ipv4_addr);
  TEST_ASSERT_EQUAL(1234U, sender.port);

  service.stop();
  TEST_ASSERT_FALSE(service.is_running());
}

void test_csi_traffic_service_selects_internal_generator(void) {
  FakeCsiTrafficGenerator generator;
  FakeCsiTrafficIngress ingress;
  CsiTrafficService service(generator, ingress);
  CsiTrafficServiceConfig config;
  config.mode = TrafficGeneratorMode::DNS_TCP;
  config.rate_pps = 94U;

  service.init(config);
  TEST_ASSERT_EQUAL(94U, generator.rate_pps);
  TEST_ASSERT_TRUE(generator.mode == TrafficGeneratorMode::DNS_TCP);

  TEST_ASSERT_TRUE(service.start(0x0101A8C0U));
  TEST_ASSERT_EQUAL(1U, generator.start_calls);
  TEST_ASSERT_EQUAL(0x0101A8C0U, generator.gateway_addr);
  TEST_ASSERT_EQUAL(0U, ingress.start_calls);

  generator.send_successes = 7U;
  TEST_ASSERT_TRUE(service.track_replies(true));
  TEST_ASSERT_TRUE(generator.tracking);
  generator.replies = 4U;
  TEST_ASSERT_EQUAL(4U, service.reply_count());
  service.track_replies(false);
  TEST_ASSERT_FALSE(generator.tracking);
  TEST_ASSERT_EQUAL(7U, service.get_generator_packets_total());
  TEST_ASSERT_EQUAL(0x1234U, service.internal_icmp_identifier());

  // A stopped generator keeps its loop so it can finish the stop.
  service.stop();
  TEST_ASSERT_EQUAL(1U, generator.stop_calls);
  service.loop();
  TEST_ASSERT_EQUAL(1U, generator.loop_calls);
}

void test_csi_traffic_service_keeps_custom_generator_methods_independent(void) {
  // An SDK 3.2.2 generator can already use these names with different return types.
  class CustomGenerator final : public ICsiTrafficGenerator {
   public:
    void init(uint32_t, TrafficGeneratorMode) override {}
    bool start(uint32_t) override { return true; }
    void stop() override {}
    void loop() override {}
    bool is_running() const override { return false; }
    uint32_t send_success_count() const override { return 0U; }
    uint16_t icmp_identifier() const override { return 0U; }

    void track_replies(bool enabled) { tracking_ = enabled; }
    uint64_t reply_count() const { return tracking_ ? 7U : 0U; }
    bool set_raw_link_ready(bool ready) {
      raw_link_ready = ready;
      return true;
    }
    bool raw_link_ready{false};

   private:
    bool tracking_{false};
  };

  CustomGenerator generator;
  FakeCsiTrafficIngress ingress;
  CsiTrafficService service(generator, ingress);
  service.init(CsiTrafficServiceConfig{});
  TEST_ASSERT_FALSE(service.track_replies(true));
  TEST_ASSERT_EQUAL(0U, generator.reply_count());
  generator.track_replies(true);
  TEST_ASSERT_EQUAL(7U, generator.reply_count());
  TEST_ASSERT_EQUAL(0U, service.reply_count());
  TEST_ASSERT_TRUE(generator.set_raw_link_ready(true));
  service.set_raw_link_ready(false);
  TEST_ASSERT_TRUE(generator.raw_link_ready);
}

void test_csi_traffic_service_forwards_raw_link_state_changes(void) {
  class LinkAwareGenerator final : public FakeCsiTrafficGenerator {
   public:
    void on_raw_link_state_changed(RawLinkState state) override {
      last_state = state;
      ++notifications;
    }
    RawLinkState last_state{RawLinkState::READY};
    unsigned notifications{0U};
  };

  LinkAwareGenerator generator;
  FakeCsiTrafficIngress ingress;
  CsiTrafficService service(generator, ingress);
  service.set_raw_link_ready(false);
  TEST_ASSERT_EQUAL(1U, generator.notifications);
  TEST_ASSERT_TRUE(generator.last_state == RawLinkState::BLOCKED);
  service.set_raw_link_ready(true);
  TEST_ASSERT_EQUAL(2U, generator.notifications);
  TEST_ASSERT_TRUE(generator.last_state == RawLinkState::READY);
}

void test_csi_traffic_projection_keeps_mode_separate_from_positive_target(void) {
  RuntimeConfig runtime_config;
  runtime_config.csi_target_pps = 94U;

  CsiTrafficServiceConfig service_config = to_csi_traffic_config(runtime_config);
  TEST_ASSERT_TRUE(service_config.mode == TrafficGeneratorMode::PING);
  TEST_ASSERT_EQUAL(94U, service_config.rate_pps);

  runtime_config.traffic_generator_mode = TrafficGeneratorMode::DNS;
  service_config = to_csi_traffic_config(runtime_config);
  TEST_ASSERT_TRUE(service_config.mode == TrafficGeneratorMode::DNS);

  runtime_config.traffic_generator_mode = TrafficGeneratorMode::DNS_TCP;
  service_config = to_csi_traffic_config(runtime_config);
  TEST_ASSERT_TRUE(service_config.mode == TrafficGeneratorMode::DNS_TCP);

  runtime_config.traffic_generator_mode = TrafficGeneratorMode::EXTERNAL_HOST;
  runtime_config.csi_traffic_multicast_group.clear();
  service_config = to_csi_traffic_config(runtime_config);
  TEST_ASSERT_TRUE(service_config.mode == TrafficGeneratorMode::EXTERNAL_HOST);
  TEST_ASSERT_TRUE(service_config.multicast_group.empty());
}

int process(void) {
  UNITY_BEGIN();
  RUN_TEST(test_csi_traffic_service_selects_external_ingress_and_reports_diagnostics);
  RUN_TEST(test_csi_traffic_service_selects_internal_generator);
  RUN_TEST(test_csi_traffic_service_keeps_custom_generator_methods_independent);
  RUN_TEST(test_csi_traffic_service_forwards_raw_link_state_changes);
  RUN_TEST(test_csi_traffic_projection_keeps_mode_separate_from_positive_target);
  return UNITY_END();
}

#if defined(ESP_PLATFORM)
extern "C" void app_main(void) { process(); }
#else
int main(int argc, char **argv) {
  (void) argc;
  (void) argv;
  return process();
}
#endif

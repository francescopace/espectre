/*
 * ESPectre - ESP-IDF MQTT Transport
 *
 * ESP-IDF MQTT transport implementation for the native sensing frontend.
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#pragma once

#include <array>
#include <atomic>
#include <deque>
#include <memory>
#include <string>
#include <vector>

#include "runtime/mqtt_transport.h"
#include "runtime/mqtt_payload_assembler.h"
#include "runtime/pending_event.h"
#include "runtime/pending_queue.h"
#include "mqtt_client.h"

namespace espectre {

/**
 * IMqttTransport over the ESP-IDF `esp-mqtt` client.
 *
 * Publishes at QoS 0 through a bounded local queue. Command results take
 * priority without evicting retained state. Callbacks run from loop().
 */
class EspIdfMqttTransport : public IMqttTransport {
 public:
  /** Stop the MQTT client before releasing its event context. */
  ~EspIdfMqttTransport() override;
  bool setup(const EspectreDeviceConfig &config) override;
  void loop() override;
  void shutdown() override;
  bool connected() const override { return connected_.load(std::memory_order_relaxed); }
  bool publish(const std::string &topic, const std::string &payload, bool retain) override;
  bool publish_suffix(const char *suffix, const std::string &payload, bool retain) override;
  bool subscribe(const std::string &topic, MessageCallback callback) override;
  void set_command_callback(CommandCallback callback) override;
  void set_connection_callback(ConnectionCallback callback) override;
  MqttTransportDiagnostics diagnostics() const override;
  bool command_retained() const override { return dispatching_retained_; }

 private:
  struct TopicSubscription {
    std::string topic;
    MessageCallback callback;
  };

  struct PendingMessage {
    std::array<char, 256U> topic{};
    std::array<char, MqttPayloadAssembler::MAX_PAYLOAD_SIZE + 1U> payload{};
    uint16_t topic_len{0U};
    uint16_t payload_len{0U};
    bool retained{false};
  };

  struct PendingPublish {
    std::string topic;
    std::string payload;
    bool retain{false};
    bool replaceable{false};
  };

  static void event_handler_(void *handler_args, esp_event_base_t base, int32_t event_id, void *event_data);
  void handle_event_(esp_mqtt_event_handle_t event);
  bool enqueue_message_(const char *topic, size_t topic_len, const char *payload, size_t payload_len, bool retained = false);
  void dispatch_message_(const PendingMessage &message);
  bool enqueue_publish_(const std::string &topic, const std::string &payload, bool retain, bool replaceable);
  void drain_publish_queue_();
  void reset_message_slots_();
  bool subscribe_topic_(const std::string &topic);
  void subscribe_registered_topics_();

  esp_mqtt_client_handle_t client_{nullptr};
  CommandCallback command_callback_{};
  ConnectionCallback connection_callback_{};
  std::string broker_host_{};
  std::string mqtt_username_{};
  std::string mqtt_password_{};
  std::string topic_base_{};
  std::string publish_topic_{};
  std::string command_topic_{};
  std::string last_will_topic_{};
  std::string last_will_payload_{};
  std::vector<TopicSubscription> subscriptions_{};
  static constexpr size_t kPendingMessageCapacity = 4U;
  static constexpr size_t kPendingPublishCapacity = 16U;
  static constexpr uint64_t kMqttOutboxLimitBytes = 8192U;
  static constexpr size_t kReplaceableOutboxHighWaterBytes = 2048U;
  bool dispatching_retained_{false};
  PendingEvent<bool> connection_event_{};
  struct ReceiveStorage {
    MqttPayloadAssembler assembler;
    bool retained{false};
    std::array<PendingMessage, kPendingMessageCapacity> messages{};
  };
  std::unique_ptr<ReceiveStorage> receive_storage_;
  PendingQueue<uint8_t, kPendingMessageCapacity> free_message_slots_{};
  PendingQueue<uint8_t, kPendingMessageCapacity> ready_message_slots_{};
  std::deque<PendingPublish> pending_publishes_{};
  std::atomic<bool> connected_{false};
  std::atomic<uint32_t> dropped_messages_{0U};
  MqttTransportDiagnostics diagnostics_{};
  bool connected_once_{false};
};

}  // namespace espectre

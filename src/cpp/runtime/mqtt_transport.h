/*
 * ESPectre - MQTT Transport Boundary
 *
 * Abstract MQTT transport used by native frontends and shared helpers.
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

#include "espectre_protocol.h"

namespace espectre {

/** Publish queue and connection counters of an IMqttTransport. */
struct MqttTransportDiagnostics {
  /** Publishes the local queue can hold. */
  size_t queue_capacity{0U};
  /** Byte limit of the MQTT client's outbox. */
  size_t outbox_capacity_bytes{0U};
  /** Publishes waiting in the local queue. */
  size_t queued_publishes{0U};
  /** Publishes discarded because the queue was full or the client rejected them. */
  uint32_t dropped_publishes{0U};
  /** Attempts to hand a publish to the client that failed. */
  uint32_t publish_failures{0U};
  /** Broker reconnections since setup. */
  uint32_t reconnects{0U};
};

/**
 * The MQTT client seam.
 *
 * Implement it to carry ESPectre Protocol messages over an MQTT stack you
 * already own, then hand the instance to a frontend. `EspIdfMqttTransport`
 * (`mqtt_transport_esp_idf.h`) is the shipped implementation over `esp-mqtt`.
 *
 * Topic layout and payload schemas live in
 * [API.md](https://github.com/francescopace/espectre/blob/main/docs/API.md), and
 * `espectre_protocol.h` builds the payloads, so an implementation only has to
 * move bytes.
 *
 * @par Contract for implementers
 * - The transport is driven from the frontend's task: `loop()` is where you
 *   pump your client and deliver queued callbacks.
 * - Publishing while disconnected must fail cleanly rather than block.
 * - Registered subscriptions must survive a reconnect. Callers subscribe once
 *   and expect the broker subscription to be reissued on the next connect.
 */
class IMqttTransport {
 public:
  /** Payload of a message on the device command topic. */
  using CommandCallback = std::function<void(const std::string &)>;
  /** Broker connection state changed; the argument is the new state. */
  using ConnectionCallback = std::function<void(bool connected)>;
  /** Message on a topic registered through `subscribe()`: `(topic, payload)`. */
  using MessageCallback = std::function<void(const std::string &, const std::string &)>;

  virtual ~IMqttTransport() = default;

  /**
   * Configure and start connecting.
   *
   * Asynchronous: true means the client started, not that it reached the
   * broker. Wait for the connection callback before expecting publishes to
   * land. A configuration rejected during validation leaves the current client
   * and its subscriptions running. A valid configuration replaces them.
   *
   * @return false when the configuration cannot produce a client, such as an
   *         empty `EspectreDeviceConfig::mqtt_host`.
   */
  virtual bool setup(const EspectreDeviceConfig &config) = 0;
  /** Pump the client and dispatch callbacks. Called from the frontend loop. */
  virtual void loop() = 0;
  /** Disconnect and release resources. Safe to repeat. */
  virtual void shutdown() = 0;
  /** True while the broker connection is established. */
  virtual bool connected() const = 0;
  /**
   * Publish to an absolute topic.
   *
   * @param topic Full topic name, not a suffix.
   * @param payload Message body, copied before returning.
   * @param retain Ask the broker to retain the message, for state a late
   *        subscriber must still see, such as availability.
   * @return false when disconnected or the bounded publish queue rejects the
   *         message. Published at QoS 0, so true means queued locally, not
   *         delivered to the broker.
   */
  virtual bool publish(const std::string &topic, const std::string &payload, bool retain) = 0;
  /**
   * Publish under this device's protocol topic prefix.
   *
   * The prefix comes from the `EspectreDeviceConfig` passed to `setup()`, so
   * callers pass only the trailing segment, for example `"motion"`.
   */
  virtual bool publish_suffix(const char *suffix, const std::string &payload, bool retain) = 0;
  /**
   * Register a topic and its handler.
   *
   * Idempotent per topic: subscribing again replaces the handler. Call it
   * after a successful setup(); it may run before the connection is up, and
   * the subscription is issued on connect.
   *
   * @return false for an empty topic, an empty callback, or no client.
   */
  virtual bool subscribe(const std::string &topic, MessageCallback callback) = 0;
  /** Handler for the device command topic, which the transport subscribes itself. */
  virtual void set_command_callback(CommandCallback callback) = 0;
  /** Handler for connection state changes, including reconnects. */
  virtual void set_connection_callback(ConnectionCallback callback) = 0;
  /** Bounded outbound queue, drop, failure, and reconnect counters. */
  virtual MqttTransportDiagnostics diagnostics() const { return {}; }
  /** True during delivery of a broker-replayed retained command. A transport
   * that accepts retained requests must expose the flag from the first fragment. */
  virtual bool command_retained() const { return false; }
};

}  // namespace espectre

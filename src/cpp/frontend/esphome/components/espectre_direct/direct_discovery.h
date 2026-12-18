/*
 * ESPectre - ESPHome Direct discovery
 *
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#pragma once

#include "espectre_services_sdk.h"

#include <cstdint>
#include <utility>

namespace esphome::espectre_direct {

// DNS-SD carries the configured port. The browser bootstrap hostname carries
// only an address, so it must resolve to a listener on the default port.
inline bool setup_browser_bootstrap(::espectre::MdnsBootstrapResponder &responder, uint16_t port) {
  return port != ::espectre::ESPECTRE_DIRECT_HTTP_PORT || responder.setup();
}

inline bool publish_direct_service(::espectre::MdnsDiscoveryService &service, uint16_t port, uint64_t device_id,
                                   ::espectre::MdnsTxtRecords records) {
  ::espectre::MdnsDiscoveryServiceConfig discovery;
  discovery.instance_name = "ESPectre " + ::espectre::format_espectre_device_id(device_id);
  discovery.service_type = "_espectre";
  discovery.service_protocol = "_tcp";
  discovery.port = port;
  discovery.txt_records = std::move(records);
  // ESPHome's mdns component owns the responder.
  discovery.responder_mode = ::espectre::MdnsResponderMode::USE_EXISTING_RESPONDER;
  return service.setup(discovery);
}

}  // namespace esphome::espectre_direct

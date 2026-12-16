/*
 * ESPectre - ESP-Matter DNS-SD startup
 *
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#pragma once

namespace espectre {

// Install before esp_matter::start(). All subsequent operations run on CHIP.
void install_matter_dnssd_startup();
void matter_dnssd_station_disconnected();

}  // namespace espectre

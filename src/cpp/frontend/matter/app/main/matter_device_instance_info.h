/*
 * ESPectre - Matter Device Instance Info Provider
 *
 * Reports ESPectre identity on builds without factory data.
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */

#pragma once

#include <platform/CHIPDeviceLayer.h>
#include <platform/ESP32/ESP32Config.h>
#include <platform/internal/GenericDeviceInstanceInfoProvider.h>

namespace espectre {

/**
 * Supplies the community firmware's product details and MAC-derived serial
 * number. Factory-data builds use esp-matter's factory provider instead.
 */
class MatterDeviceInstanceInfoProvider final
    : public chip::DeviceLayer::Internal::GenericDeviceInstanceInfoProvider<
          chip::DeviceLayer::Internal::ESP32Config> {
 public:
  MatterDeviceInstanceInfoProvider();

  CHIP_ERROR GetVendorName(char *buf, size_t buf_size) override;
  CHIP_ERROR GetProductName(char *buf, size_t buf_size) override;
  CHIP_ERROR GetHardwareVersionString(char *buf, size_t buf_size) override;
  CHIP_ERROR GetSerialNumber(char *buf, size_t buf_size) override;
};

}  // namespace espectre

/*
 * ESPectre - Matter Device Instance Info Provider
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */

#include "matter_device_instance_info.h"

#include <cstring>
#include <string_view>

#include <esp_mac.h>
#include <platform/ESP32/ConfigurationManagerImpl.h>
#include <sdkconfig.h>

#include "matter_surface.h"

namespace espectre {
namespace {

CHIP_ERROR copy_device_info(char *buf, size_t buf_size, std::string_view value) {
  VerifyOrReturnError(buf != nullptr && value.size() < buf_size, CHIP_ERROR_BUFFER_TOO_SMALL);
  std::memcpy(buf, value.data(), value.size());
  buf[value.size()] = '\0';
  return CHIP_NO_ERROR;
}

}  // namespace

MatterDeviceInstanceInfoProvider::MatterDeviceInstanceInfoProvider()
    : GenericDeviceInstanceInfoProvider(chip::DeviceLayer::ConfigurationManagerImpl::GetDefaultInstance()) {}

CHIP_ERROR MatterDeviceInstanceInfoProvider::GetVendorName(char *buf, size_t buf_size) {
  return copy_device_info(buf, buf_size, kMatterVendorName);
}

CHIP_ERROR MatterDeviceInstanceInfoProvider::GetProductName(char *buf, size_t buf_size) {
  return copy_device_info(buf, buf_size, kMatterProductName);
}

CHIP_ERROR MatterDeviceInstanceInfoProvider::GetHardwareVersionString(char *buf, size_t buf_size) {
  constexpr auto hardware_version = matter_hardware_version_string(CONFIG_IDF_TARGET);
  return copy_device_info(buf, buf_size, hardware_version);
}

CHIP_ERROR MatterDeviceInstanceInfoProvider::GetSerialNumber(char *buf, size_t buf_size) {
  uint8_t mac[6] = {};
  if (esp_read_mac(mac, ESP_MAC_BASE) != ESP_OK) {
    return GenericDeviceInstanceInfoProvider::GetSerialNumber(buf, buf_size);
  }
  return copy_device_info(buf, buf_size, matter_serial_number_from_mac(mac));
}

}  // namespace espectre

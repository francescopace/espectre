/*
 * ESPectre - Matter Surface Mapping
 *
 * Maps device identity and runtime snapshots to Matter attributes.
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#pragma once

#include "espectre_sdk.h"
#include <cstdint>
#include <string>
#include <string_view>

namespace espectre {

inline bool snapshot_to_motion_detected(const RuntimeSnapshot &snapshot) {
  return snapshot.motion_state == MotionState::MOTION;
}

// Basic Information for community builds. Factory builds use provisioned values.
inline constexpr char kMatterVendorName[] = "Francesco Pace";
inline constexpr char kMatterProductName[] = "ESPectre";

constexpr std::string_view matter_hardware_version_string(std::string_view target) {
  if (target == "esp32") return "ESP32";
  if (target == "esp32c3") return "ESP32_C3";
  if (target == "esp32c5") return "ESP32_C5";
  if (target == "esp32c6") return "ESP32_C6";
  if (target == "esp32s3") return "ESP32_S3";
  return target;
}

/**
 * Basic Information serial number for builds without factory data: stable and
 * unique per chip, derived from the base MAC, and not secret.
 */
inline std::string matter_serial_number_from_mac(const uint8_t (&mac)[6]) {
  static constexpr char kHex[] = "0123456789ABCDEF";
  std::string serial = "ESPECTRE-";
  for (uint8_t byte : mac) {
    serial.push_back(kHex[byte >> 4U]);
    serial.push_back(kHex[byte & 0x0FU]);
  }
  return serial;
}

}  // namespace espectre

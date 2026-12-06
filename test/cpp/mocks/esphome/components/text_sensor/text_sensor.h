// SPDX-License-Identifier: GPL-3.0-only
// Commercial licensing available under separate agreement; see LICENSING.md.
#pragma once

#include <string>

namespace esphome::text_sensor {

class TextSensor {
 public:
  void publish_state(const std::string &value) { state = value; }
  std::string state;
};

}  // namespace esphome::text_sensor

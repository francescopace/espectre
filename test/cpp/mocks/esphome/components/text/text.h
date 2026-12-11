// SPDX-License-Identifier: GPL-3.0-only
// Commercial licensing available under separate agreement; see LICENSING.md.
#pragma once

#include <string>

namespace esphome::text {

class Text {
 public:
  void publish_state(const std::string &value) { state = value; }
  std::string state;

 protected:
  virtual void control(const std::string &value) = 0;
};

}  // namespace esphome::text

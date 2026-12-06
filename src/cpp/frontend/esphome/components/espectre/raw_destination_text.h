// SPDX-License-Identifier: GPL-3.0-only
// Commercial licensing available under separate agreement; see LICENSING.md.
#pragma once

#include "espectre.h"

namespace esphome::espectre_component {

class ESpectreRawDestinationText : public text::Text {
 public:
  void set_parent(ESpectreComponent *parent) { parent_ = parent; }

 protected:
  void control(const std::string &value) override { parent_->set_raw_destination_runtime(value); }

 private:
  ESpectreComponent *parent_{nullptr};
};

}  // namespace esphome::espectre_component

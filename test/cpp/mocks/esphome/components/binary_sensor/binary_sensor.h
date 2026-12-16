/*
 * ESPectre - Mock binary_sensor.h
 *
 * Host-side mock of binary_sensor.h for native C++ tests.
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#pragma once

// Mock ESPHome BinarySensor for host tests

#include <functional>
#include <string>
#include <utility>

namespace esphome {
namespace binary_sensor {

// Mock BinarySensor class
class BinarySensor {
public:
    void publish_state(bool state) {
        state_ = state;
        has_state_ = true;
        publish_count_++;
        if (callback_) callback_(state);
    }
    
    void set_name(const std::string& name) {}
    std::string get_name() const { return ""; }
    
    void set_device_class(const std::string& device_class) {}
    
    bool get_state() const { return state_; }
    bool has_state() const { return has_state_; }
    unsigned int get_publish_count() const { return publish_count_; }
    
    void add_on_state_callback(std::function<void(bool)> callback) { callback_ = std::move(callback); }

private:
    std::function<void(bool)> callback_;
    bool state_{false};
    bool has_state_{false};
    unsigned int publish_count_{0};
};

} // namespace binary_sensor
} // namespace esphome

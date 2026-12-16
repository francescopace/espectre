/*
 * ESPectre - Matter discovery startup
 *
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#pragma once

namespace espectre {

// Only the first DNS-SD initialization can trigger boot subscription resumption.
// After handoff, ESP-Matter handles all address changes and reconnections.
class MatterDiscoveryStartup {
 public:
  enum class Address { NONE, IPV4_ONLY, IPV6 };
  enum class Action { WAIT, ARM_TIMEOUT, START };
  static constexpr unsigned kMaxRetries = 3;

  Action on_init(bool commissioned, Address address) {
    if (state_ == State::STARTED || state_ == State::STARTING) return Action::WAIT;
    if (commissioned && address == Address::NONE) {
      disconnected();
      return Action::WAIT;
    }
    if (state_ == State::RETRY) return Action::WAIT;
    if (!commissioned || address == Address::IPV6) return start_();
    if (state_ == State::WAIT_IPV6) return Action::WAIT;
    state_ = State::WAIT_IPV6;
    return Action::ARM_TIMEOUT;
  }

  Action on_timeout(bool commissioned, Address address) {
    if (state_ != State::WAIT_IPV6 && state_ != State::RETRY) return Action::WAIT;
    if (commissioned && address == Address::NONE) {
      disconnected();
      return Action::WAIT;
    }
    return start_();
  }

  // Both the IP event and timer paths must keep the startup adapter installed
  // until the backend succeeds. After the last retry, wait for a new IP event.
  template <typename Initialize, typename Handoff, typename ScheduleRetry>
  bool try_start(Initialize initialize, Handoff handoff, ScheduleRetry schedule_retry) {
    if (state_ != State::STARTING) return false;
    if (initialize()) {
      state_ = State::STARTED;
      handoff();
      return true;
    }
    if (retries_ < kMaxRetries && schedule_retry()) {
      ++retries_;
      state_ = State::RETRY;
    } else {
      disconnected();
    }
    return false;
  }

  void disconnected() {
    if (state_ != State::STARTED) state_ = State::IDLE;
    retries_ = 0;
  }

  bool retry_pending() const { return state_ == State::RETRY; }

 private:
  enum class State { IDLE, WAIT_IPV6, STARTING, RETRY, STARTED };

  Action start_() {
    state_ = State::STARTING;
    return Action::START;
  }

  State state_{State::IDLE};
  unsigned retries_{0};
};

}  // namespace espectre

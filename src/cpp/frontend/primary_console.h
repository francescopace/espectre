/*
 * ESPectre - Firmware Primary Console
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#pragma once

#include <cstddef>

namespace espectre {

// Accommodate a complete pending Improv response without splitting its bytes
// around unrelated log writes. USB output is still bounded and non-blocking.
constexpr size_t PRIMARY_CONSOLE_TX_BUFFER_SIZE = 1024U;

// ESP-IDF interprets a falling RTS edge as a restart. macOS drops both
// lines together when the last process closes the port, even without HUPCL.
struct UsbCdcLineState {
  bool rts{false};
  bool dtr{false};

  [[gnu::always_inline]] bool forward_change(bool next_rts, bool next_dtr) {
    const bool hangup = rts && dtr && !next_rts && !next_dtr;
    // After a suppressed edge, IDF still remembers RTS high. Wait for a
    // real rising edge before forwarding another low level.
    const bool forward = next_rts || (rts && !hangup);
    rts = next_rts;
    dtr = next_dtr;
    return forward;
  }
};

// Route ESP-IDF logs straight to the installed USB Serial/JTAG driver. Full
// buffers drop whole lines instead of waiting for a reader, and lines longer
// than about 500 bytes are truncated. Call it only where the application owns the
// console; ESPHome keeps its own logger hook.
void use_nonblocking_usb_log_output();

}  // namespace espectre

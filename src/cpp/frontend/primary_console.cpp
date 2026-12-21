/*
 * ESPectre - Firmware Primary Console
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#include "primary_console.h"

#include <sdkconfig.h>

#if CONFIG_IDF_TARGET_ESP32S2 && CONFIG_ESP_CONSOLE_USB_CDC
#include <esp32s2/rom/usb/cdc_acm.h>
#include <esp32s2/rom/usb/usb_common.h>
#include <esp32s2/rom/usb/usb_dc.h>
#include <esp_attr.h>

extern "C" cdc_acm_device *__real_cdc_acm_init(void *memory, int size);

// WORKAROUND(s2-usb-cdc) esp-idf=6.1.1
// With a simulated S2 ROM, ESP-IDF cleanup left the bootloader descriptor active.
// Only the wrapped cdc_acm_init received the ROM descriptor.
// Remove this and --wrap=cdc_acm_init once IDF includes the fix (esp-idf 6081ffba84b9)
// and macOS can reopen the same port after a reset.
extern "C" cdc_acm_device *__wrap_cdc_acm_init(void *memory, int size) {
  // The bootloader's USB descriptor points into RAM reused by the app.
  rom_usb_curr_desc = &acm_usb_descriptors;
  return __real_cdc_acm_init(memory, size);
}

// WORKAROUND(s2-cdc-hangup) esp-idf=6.1.1
// IDF treats a terminal hangup as a reset. Remove this wrapper and its
// linker option when closing the macOS port leaves the application running.
extern "C" void __real_cdc_acm_irq_callback_set(cdc_acm_device *dev, uart_irq_callback_t callback);

namespace {
uart_irq_callback_t console_callback;
espectre::UsbCdcLineState console_lines;

void IRAM_ATTR console_event(cdc_acm_device *dev, int status) {
  if (status == USB_DC_RESET || status == USB_DC_CONNECTED) {
    console_lines = {};
  } else if (status == ACM_STATUS_LINESTATE_CHANGED) {
    uint32_t rts = 0;
    uint32_t dtr = 0;
    if (cdc_acm_line_ctrl_get(dev, LINE_CTRL_RTS, &rts) == 0 &&
        cdc_acm_line_ctrl_get(dev, LINE_CTRL_DTR, &dtr) == 0 &&
        !console_lines.forward_change(rts != 0, dtr != 0)) {
      return;
    }
  }
  console_callback(dev, status);
}
}  // namespace

extern "C" void __wrap_cdc_acm_irq_callback_set(cdc_acm_device *dev, uart_irq_callback_t callback) {
  console_lines = {};
  console_callback = callback;
  __real_cdc_acm_irq_callback_set(dev, callback ? console_event : nullptr);
}
#elif CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <driver/usb_serial_jtag.h>
#include <esp_log.h>

namespace {

// ESP-IDF log v2 writes the prefix, message, and line ending in separate
// calls. Assemble each line so a full USB buffer drops it whole instead of
// splicing fragments of consecutive messages.
constexpr size_t kLogLineCapacity = 512U;
// Log v2 sends the line ending, at most a color reset and a newline, as its
// own call. Flush a longer line early so that ending is never truncated.
constexpr size_t kLineEndingReserve = sizeof(LOG_ANSI_COLOR_RESET "\n") - 1U;
char log_line[kLogLineCapacity];
size_t log_line_length = 0U;
bool discarding_log_line = false;

bool ends_with_newline(const char *text, size_t length) {
  return length > 0U && text[length - 1U] == '\n';
}

int nonblocking_usb_log_printf(const char *format, va_list args) {
  // The driver reports misuse through the log, so never call it uninstalled.
  if (!usb_serial_jtag_is_driver_installed()) return vprintf(format, args);
  // Log v2 holds this recursive lock across one message's calls, but
  // esp_log_write() callers such as Wi-Fi do not. Taking it here keeps their
  // lines out of another task's partially assembled line.
  flockfile(stdout);
  const size_t offset = discarding_log_line ? 0U : log_line_length;
  const size_t available = kLogLineCapacity - offset;
  const int length = vsnprintf(log_line + offset, available, format, args);
  if (length >= 0) {
    const bool truncated = static_cast<size_t>(length) >= available;
    const size_t end = truncated ? kLogLineCapacity - 1U : offset + static_cast<size_t>(length);
    // The reserve keeps log v2 line endings whole, so only a single-call line
    // from log v1 or esp_log_write() can be truncated; its format keeps the
    // newline.
    const bool line_end = truncated ? ends_with_newline(format, std::strlen(format))
                                    : ends_with_newline(log_line, end);
    if (discarding_log_line) {
      // Drop the remainder of an overlong line through its line ending.
      discarding_log_line = !line_end;
      log_line_length = 0U;
    } else if (line_end || end + kLineEndingReserve >= kLogLineCapacity) {
      log_line[end - 1U] = '\n';
      // ESP-IDF's console VFS can wait for USB TX even with O_NONBLOCK. A zero
      // driver timeout drops the line when the host is not reading.
      (void) usb_serial_jtag_write_bytes(log_line, end, 0);
      log_line_length = 0U;
      discarding_log_line = !line_end;
    } else {
      log_line_length = end;
    }
  }
  funlockfile(stdout);
  return length;
}

}  // namespace

namespace espectre {

void use_nonblocking_usb_log_output() {
  esp_log_set_vprintf(&nonblocking_usb_log_printf);
}

}  // namespace espectre
#endif

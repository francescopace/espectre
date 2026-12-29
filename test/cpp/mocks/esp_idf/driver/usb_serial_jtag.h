/*
 * ESP-IDF USB Serial/JTAG console mock for host tests.
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#pragma once

#include "esp_err.h"
#include "freertos/FreeRTOS.h"

struct usb_serial_jtag_driver_config_t {
  uint32_t tx_buffer_size;
  uint32_t rx_buffer_size;
};

bool usb_serial_jtag_is_driver_installed();
esp_err_t usb_serial_jtag_driver_install(usb_serial_jtag_driver_config_t *config);
esp_err_t usb_serial_jtag_driver_uninstall();
esp_err_t usb_serial_jtag_wait_tx_done(uint32_t wait_ticks);
int usb_serial_jtag_write_bytes(const void *data, size_t size, TickType_t wait_ticks);

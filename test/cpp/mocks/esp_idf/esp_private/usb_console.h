/*
 * ESP-IDF ROM USB CDC console mock for host tests.
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#pragma once

#include <sys/types.h>

ssize_t esp_usb_console_read_buf(char *buf, size_t size);
ssize_t esp_usb_console_write_buf(const char *buf, size_t size);

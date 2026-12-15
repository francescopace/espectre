/*
 * ESPectre - Improv Serial Service
 *
 * Standard Improv Wi-Fi provisioning over the ESP-IDF primary console.
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#include "espectre_sdk.h"
#include "improv_serial_service.h"
#include "primary_console.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>
#include <utility>
#include <vector>

#include <improv.h>
#include <esp_system.h>

#if defined(ESP_PLATFORM) && CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG
#include <driver/usb_serial_jtag.h>
#include <driver/usb_serial_jtag_vfs.h>
#include <hal/usb_serial_jtag_ll.h>
#elif defined(ESP_PLATFORM) && CONFIG_ESP_CONSOLE_USB_CDC
#include <atomic>
#include <cstdio>
#include <esp_log.h>
#include <esp_private/usb_console.h>
#elif defined(ESP_PLATFORM) && CONFIG_ESP_CONSOLE_UART
#include <driver/uart.h>
#include <driver/uart_vfs.h>
#endif


namespace espectre {

namespace {

static const char *const TAG = "espectre.improv";
#if defined(ESP_PLATFORM) && CONFIG_ESP_CONSOLE_UART
// Consume a buffered 110-byte Wi-Fi settings request in one frontend loop.
constexpr size_t kMaxReadBytesPerLoop = 128U;
#else
constexpr size_t kMaxReadBytesPerLoop = 64U;
#endif

#if defined(ESP_PLATFORM) && CONFIG_ESP_CONSOLE_USB_CDC
// The ROM CDC driver shares one TX buffer with stdout. The single Improv
// producer can resume a partial frame on a later loop. Log tasks must never
// wait for the host or insert text into that frame.
std::atomic_flag cdc_busy = ATOMIC_FLAG_INIT;
std::atomic<vprintf_like_t> cdc_log_sink{&std::vprintf};
const ImprovSerialService *cdc_owner = nullptr;
bool cdc_partial = false;

int cdc_log_printf(const char *format, va_list args) {
  if (cdc_busy.test_and_set(std::memory_order_acquire)) return 0;
  const int result = cdc_log_sink.load()(format, args);
  cdc_busy.clear(std::memory_order_release);
  return result;
}

int write_cdc_response(const uint8_t *data, size_t length) {
  if (!cdc_partial && cdc_busy.test_and_set(std::memory_order_acquire)) return 0;
  size_t written = 0;
  while (written < length) {
    const auto count = esp_usb_console_write_buf(
        reinterpret_cast<const char *>(data + written), length - written);
    if (count <= 0) break;
    written += static_cast<size_t>(count);
  }
  // A stalled first packet has no bytes on the wire and need not mute logs.
  cdc_partial = written < length && (cdc_partial || written > 0);
  if (!cdc_partial) cdc_busy.clear(std::memory_order_release);
  return static_cast<int>(written);
}
#endif

}  // namespace

ImprovSerialService::ImprovSerialService(ReadCallback read_callback,
                                         WriteCallback write_callback)
    : read_callback_(std::move(read_callback)),
      write_callback_(std::move(write_callback)) {}

bool ImprovSerialService::setup(ImprovSerialServiceConfig config) {
  const bool has_any_provisioning_callback =
      config.begin_provisioning || config.provisioning_state || config.network_connected;
  const bool has_all_provisioning_callbacks =
      config.begin_provisioning && config.provisioning_state && config.network_connected;
  if (config.firmware_name.empty() || config.firmware_version.empty() ||
      config.hardware_variant.empty() || config.device_name.empty() ||
      (has_any_provisioning_callback && !has_all_provisioning_callbacks)) {
    ESPECTRE_LOGE(TAG, "Invalid Improv Serial configuration");
    return false;
  }

#if defined(ESP_PLATFORM) && CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG
  if (!read_callback_ || !write_callback_) {
    if (!usb_serial_jtag_is_driver_installed()) {
      usb_serial_jtag_driver_config_t driver_config = USB_SERIAL_JTAG_DRIVER_CONFIG_DEFAULT();
      driver_config.tx_buffer_size = PRIMARY_CONSOLE_TX_BUFFER_SIZE;
      // WORKAROUND(c6-usb-sof) esp-idf=6.1.1
      // Remove once IDF's usb_serial_jtag_driver_install clears or handles SOF.
      // A retained SOF enable bit continuously interrupts the C6 because the
      // IDF driver handles only RX and TX. Preserve pending status: the driver
      // needs it to receive buffered input and start its first transmission.
      usb_serial_jtag_ll_disable_intr_mask(USB_SERIAL_JTAG_LL_INTR_MASK);
      const esp_err_t result = usb_serial_jtag_driver_install(&driver_config);
      if (result != ESP_OK) {
        ESPECTRE_LOGE(TAG, "Failed to install the primary USB Serial/JTAG driver: %s", esp_err_to_name(result));
        return false;
      }
    }
    // The default polling VFS can lose host-to-device packets while the main
    // loop is busy. The interrupt-driven driver buffers complete Improv RPCs.
    usb_serial_jtag_vfs_use_driver();
    // Improv is a binary protocol. The console VFS defaults to CRLF output and
    // would expand a checksum byte equal to LF into CRLF, corrupting the frame.
    usb_serial_jtag_vfs_set_tx_line_endings(ESP_LINE_ENDINGS_LF);
    usb_serial_jtag_vfs_set_rx_line_endings(ESP_LINE_ENDINGS_LF);
    // Improv owns this console, so logs must not wait for a closed monitor.
    use_nonblocking_usb_log_output();
  }
#elif defined(ESP_PLATFORM) && CONFIG_ESP_CONSOLE_USB_CDC
  if (cdc_owner == this) shutdown();
  // The ROM CDC VFS translates line endings, including bytes in binary frames.
  if (!read_callback_) {
    read_callback_ = [](uint8_t *data, size_t capacity) {
      return static_cast<int>(esp_usb_console_read_buf(reinterpret_cast<char *>(data), capacity));
    };
  }
#elif defined(ESP_PLATFORM) && CONFIG_ESP_CONSOLE_UART
  constexpr auto port = static_cast<uart_port_t>(CONFIG_ESP_CONSOLE_UART_NUM);
  if (!write_callback_ && uart_vfs_dev_port_set_tx_line_endings(port, ESP_LINE_ENDINGS_LF) != 0) {
    ESPECTRE_LOGE(TAG, "Failed to configure binary Improv UART output: errno=%d", errno);
    return false;
  }
  if (!read_callback_) {
    // Buffer two complete frames while the frontend loop is busy. Read the
    // bytes directly so the console VFS cannot translate CR or LF on input.
    if (!uart_is_driver_installed(port)) {
      const esp_err_t result = uart_driver_install(port, 2 * receive_buffer_.size(), 0, 0, nullptr, 0);
      if (result != ESP_OK) {
        ESPECTRE_LOGE(TAG, "Failed to install the primary UART driver: %s", esp_err_to_name(result));
        return false;
      }
    }
    read_callback_ = [](uint8_t *data, size_t capacity) {
      return uart_read_bytes(port, data, capacity, 0);
    };
  }
#endif

  if (!read_callback_) {
    const int flags = fcntl(STDIN_FILENO, F_GETFL, 0);
    if (flags < 0 || fcntl(STDIN_FILENO, F_SETFL, flags | O_NONBLOCK) < 0) {
      ESPECTRE_LOGE(TAG, "Failed to make the primary console non-blocking: errno=%d", errno);
      return false;
    }
    read_callback_ = [](uint8_t *data, size_t capacity) {
      return static_cast<int>(read(STDIN_FILENO, data, capacity));
    };
  }
  if (!write_callback_) {
#if defined(ESP_PLATFORM) && CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG
    static_assert(sizeof(transmit_buffer_) <= PRIMARY_CONSOLE_TX_BUFFER_SIZE,
                  "USB TX must fit the pending Improv response");
    // Unlike the VFS write path, a zero driver timeout cannot wait for the
    // host. Keep unsent binary responses in our buffer for a later loop.
    write_callback_ = [](const uint8_t *data, size_t length) {
      return usb_serial_jtag_write_bytes(data, length, 0);
    };
#elif defined(ESP_PLATFORM) && CONFIG_ESP_CONSOLE_USB_CDC
    if (cdc_owner != nullptr) {
      ESPECTRE_LOGE(TAG, "The primary USB CDC console already has an Improv writer");
      return false;
    }
    cdc_owner = this;
    cdc_log_sink.store(esp_log_set_vprintf(cdc_log_printf));
    write_callback_ = write_cdc_response;
#else
    const int flags = fcntl(STDOUT_FILENO, F_GETFL, 0);
    if (flags < 0 || fcntl(STDOUT_FILENO, F_SETFL, flags | O_NONBLOCK) < 0) {
      ESPECTRE_LOGE(TAG, "Failed to make the primary console output non-blocking: errno=%d", errno);
      return false;
    }
    write_callback_ = [](const uint8_t *data, size_t length) {
      return static_cast<int>(write(STDOUT_FILENO, data, length));
    };
#endif
  }

  config_ = std::move(config);
  receive_position_ = 0U;
  transmit_position_ = 0U;
  transmit_length_ = 0U;
  provisioning_request_pending_ = false;
  setup_complete_ = true;
  state_ = connected_() ? improv::STATE_PROVISIONED : improv::STATE_AUTHORIZED;
  (void) send_error_(improv::ERROR_NONE);
  (void) send_state_(state_);
  ESPECTRE_LOGI(TAG, "Improv Serial ready on the primary console");
  return true;
}

void ImprovSerialService::loop() {
  if (!setup_complete_) {
    return;
  }

  flush_output_();
  uint8_t bytes[kMaxReadBytesPerLoop]{};
  const int count = read_callback_(bytes, sizeof(bytes));
  if (count > 0) {
    for (int index = 0; index < count; ++index) {
      (void) process_byte_(bytes[index]);
    }
  } else if (count < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
    ESPECTRE_LOGW(TAG, "Primary console read failed: errno=%d", errno);
  }

  sync_state_();
  flush_output_();
}

void ImprovSerialService::shutdown() {
#if defined(ESP_PLATFORM) && CONFIG_ESP_CONSOLE_USB_CDC
  if (cdc_owner == this) {
    esp_log_set_vprintf(cdc_log_sink.load());
    if (cdc_partial) cdc_busy.clear(std::memory_order_release);
    cdc_partial = false;
    cdc_owner = nullptr;
    write_callback_ = {};
  }
#endif
  setup_complete_ = false;
  provisioning_request_pending_ = false;
  receive_position_ = 0U;
  transmit_position_ = 0U;
  transmit_length_ = 0U;
  state_ = improv::STATE_STOPPED;
}

bool ImprovSerialService::process_byte_(uint8_t byte) {
  if (receive_position_ >= receive_buffer_.size()) {
    receive_position_ = 0U;
  }

  receive_buffer_[receive_position_] = byte;

  // The upstream parser assumes every RPC body contains at least command and
  // length bytes. Reject a shorter body before it can index that payload.
  if (receive_position_ == 9U && receive_buffer_[7] == improv::TYPE_RPC && receive_buffer_[8] < 2U) {
    receive_position_ = 0U;
    (void) send_error_(improv::ERROR_INVALID_RPC);
    return false;
  }

  const bool keep_receiving = improv::parse_improv_serial_byte(
      receive_position_,
      byte,
      receive_buffer_.data(),
      [this](improv::ImprovCommand command) {
        return handle_command_(static_cast<uint8_t>(command.command), command.ssid, command.password);
      },
      [this](improv::Error error) { (void) send_error_(static_cast<uint8_t>(error)); });

  if (keep_receiving) {
    ++receive_position_;
    return true;
  }

  receive_position_ = byte == static_cast<uint8_t>('I') ? 1U : 0U;
  if (receive_position_ == 1U) {
    receive_buffer_[0] = byte;
  }
  return false;
}

bool ImprovSerialService::handle_command_(uint8_t command,
                                          const std::string &ssid,
                                          const std::string &password) {
  (void) send_error_(improv::ERROR_NONE);

  switch (command) {
    case static_cast<uint8_t>(improv::WIFI_SETTINGS): {
      if (!config_.begin_provisioning) {
        (void) send_error_(improv::ERROR_UNKNOWN_RPC);
        return false;
      }
      std::string message;
      if (!config_.begin_provisioning(ssid, password, &message)) {
        ESPECTRE_LOGW(TAG, "Rejected Improv Wi-Fi settings: %s", message.c_str());
        (void) send_error_(improv::ERROR_INVALID_RPC);
        return false;
      }
      provisioning_request_pending_ = true;
      state_ = improv::STATE_PROVISIONING;
      (void) send_state_(state_);
      return false;
    }
    case static_cast<uint8_t>(improv::GET_CURRENT_STATE):
      if (provisioning_request_pending_) {
        (void) send_state_(improv::STATE_PROVISIONING);
        return false;
      }
      state_ = connected_() ? improv::STATE_PROVISIONED : improv::STATE_AUTHORIZED;
      (void) send_state_(state_);
      if (state_ == improv::STATE_PROVISIONED) {
        (void) send_rpc_response_(improv::GET_CURRENT_STATE, {device_url_()});
      }
      return false;
    case static_cast<uint8_t>(improv::GET_DEVICE_INFO):
      (void) send_rpc_response_(improv::GET_DEVICE_INFO,
                                {config_.firmware_name,
                                 config_.firmware_version,
                                 config_.hardware_variant,
                                 config_.device_name,
                                 "ESP-IDF",
                                 esp_get_idf_version()});
      return false;
    case static_cast<uint8_t>(improv::GET_NETWORK_STATE): {
      if (!config_.network_connected) {
        (void) send_error_(improv::ERROR_UNKNOWN_RPC);
        return false;
      }
      uint8_t flags = improv::NETWORK_SUPPORTS_WIFI;
      if (connected_()) {
        flags |= improv::NETWORK_IS_ONLINE;
        (void) send_rpc_response_(improv::GET_NETWORK_STATE,
                                  {std::to_string(static_cast<unsigned>(flags)), device_url_()});
      } else {
        (void) send_rpc_response_(improv::GET_NETWORK_STATE,
                                  {std::to_string(static_cast<unsigned>(flags))});
      }
      return false;
    }
    case kImprovGetMatterOnboardingCommand: {
      std::string qr;
      std::string manual_code;
      if (!config_.matter_onboarding || !config_.matter_onboarding(&qr, &manual_code) ||
          qr.empty() || manual_code.empty()) {
        (void) send_error_(improv::ERROR_UNKNOWN);
        return false;
      }
      (void) send_rpc_response_(kImprovGetMatterOnboardingCommand, {qr, manual_code});
      return false;
    }
    case static_cast<uint8_t>(improv::UNKNOWN):
    case static_cast<uint8_t>(improv::BAD_CHECKSUM):
      (void) send_error_(improv::ERROR_INVALID_RPC);
      return false;
    default:
      (void) send_error_(improv::ERROR_UNKNOWN_RPC);
      return false;
  }
}

void ImprovSerialService::sync_state_() {
  if (!config_.provisioning_state) {
    return;
  }
  if (!provisioning_request_pending_) {
    const uint8_t current = connected_() ? improv::STATE_PROVISIONED : improv::STATE_AUTHORIZED;
    if (current != state_) {
      state_ = current;
      (void) send_state_(state_);
    }
    return;
  }

  switch (config_.provisioning_state()) {
    case ImprovSerialProvisioningState::APPLIED:
      if (connected_()) {
        state_ = improv::STATE_PROVISIONED;
        (void) send_state_(state_);
        (void) send_rpc_response_(improv::WIFI_SETTINGS, {device_url_()});
        provisioning_request_pending_ = false;
      }
      break;
    case ImprovSerialProvisioningState::FAILED:
      (void) send_error_(improv::ERROR_UNABLE_TO_CONNECT);
      state_ = connected_() ? improv::STATE_PROVISIONED : improv::STATE_AUTHORIZED;
      (void) send_state_(state_);
      provisioning_request_pending_ = false;
      break;
    default:
      break;
  }
}

bool ImprovSerialService::send_state_(uint8_t state) {
  return send_frame_(improv::TYPE_CURRENT_STATE, &state, 1U);
}

bool ImprovSerialService::send_error_(uint8_t error) {
  return send_frame_(improv::TYPE_ERROR_STATE, &error, 1U);
}

bool ImprovSerialService::send_rpc_response_(uint8_t command,
                                             const std::initializer_list<std::string> &data) {
  const std::vector<std::string> values(data);
  std::vector<uint8_t> response =
      improv::build_rpc_response(static_cast<improv::Command>(command), values, false);
  // sdk-cpp reserves its optional checksum byte even when checksum generation
  // is disabled. Serial framing owns that checksum, so omit the reserved byte.
  if (!response.empty()) {
    response.pop_back();
  }
  return send_frame_(improv::TYPE_RPC_RESPONSE, response.data(), response.size());
}

bool ImprovSerialService::send_frame_(uint8_t type, const uint8_t *data, size_t length) {
  if (length > 255U || (length > 0U && data == nullptr)) {
    return false;
  }

  std::array<uint8_t, 266U> frame{};
  constexpr uint8_t header[] = {'I', 'M', 'P', 'R', 'O', 'V'};
  size_t position = 0U;
  for (uint8_t byte : header) {
    frame[position++] = byte;
  }
  frame[position++] = improv::IMPROV_SERIAL_VERSION;
  frame[position++] = type;
  frame[position++] = static_cast<uint8_t>(length);
  for (size_t index = 0U; index < length; ++index) {
    frame[position++] = data[index];
  }
  uint8_t checksum = 0U;
  for (size_t index = 0U; index < position; ++index) {
    checksum = static_cast<uint8_t>(checksum + frame[index]);
  }
  frame[position++] = checksum;
  // ESP Web Tools uses LF to recover framing after console output or a
  // partial packet that was already buffered when the serial client attached.
  frame[position++] = static_cast<uint8_t>('\n');
  const size_t pending = transmit_length_ - transmit_position_;
  if (pending + position > transmit_buffer_.size()) {
    return false;
  }
  if (pending > 0U && transmit_position_ > 0U) {
    std::memmove(transmit_buffer_.data(), transmit_buffer_.data() + transmit_position_, pending);
  }
  transmit_position_ = 0U;
  transmit_length_ = pending;
  std::memcpy(transmit_buffer_.data() + transmit_length_, frame.data(), position);
  transmit_length_ += position;
  flush_output_();
  return true;
}

void ImprovSerialService::flush_output_() {
  if (!write_callback_ || transmit_position_ >= transmit_length_) {
    transmit_position_ = 0U;
    transmit_length_ = 0U;
    return;
  }
  const size_t remaining = transmit_length_ - transmit_position_;
  const int written = write_callback_(transmit_buffer_.data() + transmit_position_, remaining);
  if (written <= 0) {
    return;
  }
  transmit_position_ += std::min(static_cast<size_t>(written), remaining);
  if (transmit_position_ == transmit_length_) {
    transmit_position_ = 0U;
    transmit_length_ = 0U;
  }
}

bool ImprovSerialService::connected_() const {
  return config_.network_connected && config_.network_connected();
}

std::string ImprovSerialService::device_url_() const {
  return config_.device_url ? config_.device_url() : std::string{};
}

}  // namespace espectre

# SPDX-License-Identifier: GPL-3.0-only
set(sdk "${CMAKE_CURRENT_LIST_DIR}/../../../../src/cpp")
set(radio "${sdk}/runtime/esp_idf")
include("${sdk}/espectre_sources.cmake")
idf_component_register(
    SRCS "receiver.cpp"
        "${sdk}/core/espectre_log.cpp"
        "${sdk}/runtime/runtime_config_utils.cpp"
        "${sdk}/runtime/runtime_time.cpp"
        "${radio}/csi_frame_identity.cpp"
        "${radio}/csi_platform_config.cpp"
        "${radio}/device_config_store.cpp"
        "${radio}/standalone_wifi_service.cpp"
        "${radio}/wifi_lifecycle.cpp"
        ${ESPECTRE_RUNTIME_ESP_IDF_TRAFFIC_SOURCES}
    INCLUDE_DIRS "${sdk}" "${radio}"
    PRIV_REQUIRES esp_driver_usb_serial_jtag esp_event esp_netif esp_timer esp_wifi nvs_flash lwip
)

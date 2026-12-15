include("${CMAKE_CURRENT_LIST_DIR}/../../espectre_frontend_sources.cmake")

set(espectre_native_sources
    ${ESPECTRE_FRONTEND_NATIVE_SOURCES}
    ${ESPECTRE_FRONTEND_NATIVE_ESP_IDF_SOURCES}
    ${ESPECTRE_CORE_SOURCES}
    ${ESPECTRE_RUNTIME_ESP_IDF_SOURCES}
    ${ESPECTRE_RUNTIME_FRONTEND_SUPPORT_SOURCES}
    ${ESPECTRE_RUNTIME_ESP_IDF_PROVISIONING_SOURCES}
    ${ESPECTRE_FRONTEND_IMPROV_SOURCES}
    ${ESPECTRE_RUNTIME_ESP_IDF_MQTT_SOURCES}
    ${ESPECTRE_RUNTIME_ESP_IDF_DIRECT_SOURCES}
    ${ESPECTRE_FRONTEND_OTA_SOURCES}
)

set(espectre_native_requires
    esp_wifi
    esp_event
    esp_netif
    esp_timer
    mqtt
    app_update
    esp_http_client
    esp_http_server
    esp_https_ota
    esp-tls
    mbedtls
    nvs_flash
    lwip
    esp_driver_gpio
    esp_driver_uart
    esp_driver_usb_serial_jtag
    freertos
    heap
    improv__improv
    mdns
    log
)

idf_component_register(
    SRCS
        ${espectre_native_sources}
    INCLUDE_DIRS
        "."
        ${ESPECTRE_SHARED_INCLUDE_DIRS}
        "${ESPECTRE_FRONTEND_ROOT}"
    REQUIRES
        ${espectre_native_requires}
    PRIV_REQUIRES
        esp_driver_uart
        espectre_config
)

if(COMMAND espectre_apply_s2_log_v2_fix)
    espectre_apply_s2_log_v2_fix()
elseif(CONFIG_IDF_TARGET_ESP32S2 AND CONFIG_LOG_VERSION_2 AND
       NOT BOOTLOADER_BUILD AND NOT CONFIG_LOG_API_CONSTRAINED_ENV_SAFE AND
       "${IDF_VERSION_MAJOR}.${IDF_VERSION_MINOR}.${IDF_VERSION_PATCH}" STREQUAL "6.1.1")
    # WORKAROUND(s2-log-v2) esp-idf=6.1.1
    # Older SDKs lack the helper that keeps early logs out of the libc lock
    # before heap initialization. Remove once all supported SDKs provide it.
    idf_component_get_property(log_lib log COMPONENT_LIB)
    target_compile_definitions(${log_lib} PRIVATE CONFIG_LOG_API_CONSTRAINED_ENV_SAFE=1)
endif()

if(CONFIG_ESPECTRE_RAW_USB_SERIAL_JTAG)
    idf_component_optional_requires(PRIVATE esp_driver_usb_serial_jtag)
endif()

idf_component_optional_requires(PRIVATE esp_tinyusb espressif__esp_tinyusb)

if(CONFIG_ESPECTRE_TINYUSB_PRIMARY_CONSOLE)
    target_link_options(
        ${COMPONENT_LIB}
        INTERFACE
            "LINKER:--wrap=esp_usb_console_available_for_read"
            "LINKER:--wrap=esp_usb_console_read_buf"
            "LINKER:--wrap=esp_usb_console_write_buf"
    )
endif()

idf_component_get_property(espectre_mdns_dir espressif__mdns COMPONENT_DIR)
target_include_directories(${COMPONENT_LIB} PRIVATE "${espectre_mdns_dir}/private_include")
target_link_options(${COMPONENT_LIB} INTERFACE "LINKER:--wrap=mdns_priv_receive_action")

target_link_options(${COMPONENT_LIB} INTERFACE ${ESPECTRE_RUNTIME_ESP_IDF_TRAFFIC_LINK_OPTIONS})

espectre_link_emulator_csi_replay(${COMPONENT_LIB})

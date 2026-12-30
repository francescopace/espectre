include(FetchContent)
include("${ESPECTRE_CPP_ROOT}/frontend/espectre_frontend_sources.cmake")

if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()

find_package(ZLIB REQUIRED)
find_package(OpenSSL REQUIRED COMPONENTS Crypto)

# Use the host codecs so Carquet never needs to fetch or build them.
# Homebrew's lz4 does not provide a CMake target on all installations.
foreach(codec IN ITEMS lz4 zstd)
    find_path(${codec}_INCLUDE_DIR ${codec}.h REQUIRED)
    find_library(${codec}_LIBRARY ${codec} REQUIRED)
    add_library(host_${codec} UNKNOWN IMPORTED)
    set_target_properties(host_${codec} PROPERTIES
        IMPORTED_LOCATION "${${codec}_LIBRARY}"
        INTERFACE_INCLUDE_DIRECTORIES "${${codec}_INCLUDE_DIR}"
    )
endforeach()
set(CARQUET_LZ4_TARGET host_lz4)
set(CARQUET_ZSTD_TARGET host_zstd)
set(CARQUET_ZLIB_TARGET ZLIB::ZLIB)
set(CARQUET_ENABLE_BROTLI OFF)
set(CARQUET_BUILD_CLI OFF)
FetchContent_Declare(
    Carquet
    URL https://codeload.github.com/Vitruves/carquet/legacy.tar.gz/refs/tags/v0.9.0
    URL_HASH SHA256=7fde4ce708ecbac055fea0f42ab5a374063f3c6bfc0e9c48d77aa66faa9a7704
)
FetchContent_MakeAvailable(Carquet)
# The host reader uses POSIX file and memory APIs.
set_target_properties(carquet PROPERTIES C_EXTENSIONS ON)

find_path(ARDUINOJSON_INCLUDE_DIR ArduinoJson.h)
if(NOT ARDUINOJSON_INCLUDE_DIR)
    FetchContent_Declare(
        ArduinoJson
        URL https://github.com/bblanchon/ArduinoJson/releases/download/v6.21.4/ArduinoJson-v6.21.4.hpp
        DOWNLOAD_NO_EXTRACT TRUE
        DOWNLOAD_NAME ArduinoJson.h
    )
    FetchContent_MakeAvailable(ArduinoJson)
    set(ARDUINOJSON_INCLUDE_DIR "${arduinojson_SOURCE_DIR}")
endif()

FetchContent_Declare(
    ImprovWifiSdk
    URL https://components-file.espressif.com/components/improv/improv/1.2.7/improv__improv-v1.2.7.zip
    URL_HASH SHA256=83d2c1f5d4dc6e97e91328687731d19a51fd4527ba6b4f4f274a194b3281e8b5
)
FetchContent_MakeAvailable(ImprovWifiSdk)

add_library(improv_wifi_testlib STATIC
    "${improvwifisdk_SOURCE_DIR}/src/improv.cpp"
)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    # The pinned upstream source has three signedness warnings under -Wall.
    # Keep project diagnostics enabled without applying them to third-party code.
    target_compile_options(improv_wifi_testlib PRIVATE -Wno-sign-compare)
endif()
target_include_directories(improv_wifi_testlib
    PUBLIC
        "${improvwifisdk_SOURCE_DIR}/src"
)

add_library(espectre_test_framework STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/support/test_harness.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/mocks/esp_idf/esp_event_mock.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/mocks/esp_idf/esp_http_server_mock.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/mocks/esp_idf/mdns_mock.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/mocks/esp_idf/mqtt_client_mock.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/mocks/esp_idf/esp_netif_mock.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/mocks/esp_idf/nvs_mock.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/mocks/esp_idf/esp_wifi_mock.cpp"
)
target_include_directories(espectre_test_framework
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/support"
)
target_link_libraries(espectre_test_framework
    PUBLIC
        espectre_test_mocks
)

add_library(espectre_test_support STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/support/parquet_test_data.cpp"
)
target_include_directories(espectre_test_support
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/support"
        "${ARDUINOJSON_INCLUDE_DIR}"
)
target_link_libraries(espectre_test_support
    PUBLIC
        espectre_test_mocks
    PRIVATE
        carquet
)

add_library(espectre_core_testlib STATIC
    ${ESPECTRE_CORE_SOURCES}
)
target_compile_definitions(espectre_core_testlib PRIVATE ESPECTRE_TEST_TEMPORAL_EXPIRY=1)
target_link_libraries(espectre_core_testlib
    PUBLIC
        espectre_test_framework
        espectre_test_mocks
)

add_library(espectre_runtime_testlib STATIC
    "${ESPECTRE_CPP_ROOT}/runtime/csi_traffic_service.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/device_identity.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/periodic_sensing_status_logger.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/espectre_protocol.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/direct_http_protocol.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/peer_discovery.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/protocol_json.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/runtime_config_utils.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/runtime_diagnostics.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/runtime_diagnostics_protocol.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/runtime_time.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/csi_capture_service.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/csi_pipeline.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/csi_payload_normalizer.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/csi_platform_config.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/esp_idf_runtime.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/esp_idf_runtime_base.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/nvs_helpers.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/runtime_frontend_controller.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/runtime_guest_access.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/runtime_detector_store.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/runtime_motion_hits_store.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/runtime_traffic_mode_store.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/runtime_performance_diagnostics.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/runtime_sensing_kconfig.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/mdns_discovery_service.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/peer_discovery_service_esp_idf.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/standalone_wifi_service.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/network_traffic.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/sta_socket_helpers.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/csi_frame_identity.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/direct_wifi_snapshot_esp_idf.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/traffic_generator_service.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/udp_datagram_socket_esp_idf.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/udp_listener.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/wifi_lifecycle.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/wifi_tx_rate.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/frontend_bootstrap_helpers.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/frontend_command_engine.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/frontend_ha_mqtt_helpers.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/frontend_mqtt_helpers.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/frontend_sysinfo_helpers.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/raw_csi_session_controller.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/device_config_store.cpp"
    "${ESPECTRE_FRONTEND_ROOT}/improv_serial_service.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/wifi_provisioning_service.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/wifi_bssid_pin_service.cpp"
)
# Exercise the ROM CDC path with the host USB and logging mocks.
set_source_files_properties("${ESPECTRE_FRONTEND_ROOT}/improv_serial_service.cpp"
    PROPERTIES COMPILE_DEFINITIONS "ESP_PLATFORM=1;CONFIG_ESP_CONSOLE_USB_CDC=1"
)
target_link_libraries(espectre_runtime_testlib
    PUBLIC
        espectre_core_testlib
        espectre_test_mocks
        improv_wifi_testlib
        OpenSSL::Crypto
)
target_compile_definitions(espectre_runtime_testlib
    PRIVATE
        ESPECTRE_HOST_WIFI_CONTROL_TEST=1
)

add_library(espectre_runtime_invalid_kconfig_testlib STATIC
    "${ESPECTRE_CPP_ROOT}/runtime/runtime_config_utils.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/runtime_sensing_kconfig.cpp"
)
target_compile_definitions(espectre_runtime_invalid_kconfig_testlib
    PRIVATE
        CONFIG_ESPECTRE_MOTION_ON_HITS=260
        CONFIG_ESPECTRE_MOTION_OFF_HITS=258
        CONFIG_ESPECTRE_HAMPEL_WINDOW=263
        CONFIG_ESPECTRE_CSI_TRAFFIC_MULTICAST_GROUP="not-an-address"
)
target_link_libraries(espectre_runtime_invalid_kconfig_testlib
    PUBLIC
        espectre_core_testlib
        espectre_test_mocks
)

add_library(espectre_direct_service_testlib STATIC
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/direct_http_service_esp_idf.cpp"
)

target_compile_definitions(espectre_direct_service_testlib PRIVATE ESPECTRE_TEST_REAL_MUTEX)

add_library(espectre_native_mdns_bootstrap_testlib STATIC
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/mdns_bootstrap_responder.cpp"
)
target_link_libraries(espectre_native_mdns_bootstrap_testlib
    PUBLIC
        espectre_test_mocks
)
target_include_directories(espectre_native_mdns_bootstrap_testlib
    PUBLIC
        "${ESPECTRE_CPP_ROOT}/runtime/esp_idf"
)

add_library(espectre_frontend_emulator_replay_testlib STATIC ${ESPECTRE_FRONTEND_EMULATOR_REPLAY_SOURCES})
target_include_directories(espectre_frontend_emulator_replay_testlib PUBLIC "${ESPECTRE_FRONTEND_ROOT}")
target_link_libraries(espectre_frontend_emulator_replay_testlib
    PUBLIC
        espectre_runtime_testlib
        espectre_test_mocks
)
add_library(espectre_frontend_ota_protocol_testlib STATIC ${ESPECTRE_FRONTEND_OTA_PROTOCOL_SOURCES})
target_link_libraries(espectre_frontend_ota_protocol_testlib PUBLIC espectre_runtime_testlib)
add_library(espectre_ota_https_testlib STATIC
    "${ESPECTRE_FRONTEND_ROOT}/ota_service_https.cpp"
)
target_compile_definitions(espectre_ota_https_testlib PUBLIC
    CONFIG_SECURE_SIGNED_ON_UPDATE_NO_SECURE_BOOT=1
    CONFIG_SECURE_SIGNED_ON_UPDATE=1
    CONFIG_IDF_FIRMWARE_CHIP_ID=23
)
target_link_libraries(espectre_ota_https_testlib
    PUBLIC
        espectre_frontend_ota_protocol_testlib
        espectre_test_mocks
)
target_link_libraries(espectre_direct_service_testlib
    PUBLIC
        espectre_runtime_testlib
        espectre_test_mocks
)
target_compile_definitions(espectre_runtime_testlib
    PUBLIC
        CONFIG_ESPECTRE_HA_DISCOVERY_ENABLED=1
)

# The dual-band radio policy is selected at compile time by CONFIG_SOC_WIFI_SUPPORT_5G,
# which the host sdkconfig mock leaves off because it models a 2.4 GHz-only part.
# Compiling the same lifecycle unit a second time with the capability forced on is
# what keeps the ESP32-C5 branch under host test.
add_library(espectre_runtime_dual_band_testlib STATIC
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/standalone_wifi_service.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/wifi_provisioning_service.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/wifi_lifecycle.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/wifi_tx_rate.cpp"
)
target_link_libraries(espectre_runtime_dual_band_testlib
    PUBLIC
        espectre_runtime_testlib
)
target_compile_definitions(espectre_runtime_dual_band_testlib
    PUBLIC
        CONFIG_SOC_WIFI_SUPPORT_5G=1
)

# The exact HT40 duplicate key changes detector storage. Compile the core
# with the same opt-in as its callers, including the host radio variants.
add_library(espectre_core_ht40_testlib STATIC ${ESPECTRE_CORE_SOURCES})
target_compile_definitions(espectre_core_ht40_testlib
    PRIVATE ESPECTRE_TEST_TEMPORAL_EXPIRY=1
    PUBLIC CONFIG_ESPECTRE_HT40_PAIRS_2G=1
)
target_link_libraries(espectre_core_ht40_testlib PUBLIC espectre_test_framework espectre_test_mocks)

# Keep the target RX metadata and HT40 policy consistent across runtime,
# Wi-Fi mock, and test code. ESP32 represents the classic RX layout.
function(add_ht40_runtime_testlib variant)
    set(target "espectre_runtime_${variant}_ht40_testlib")
    add_library(${target} STATIC
        $<TARGET_PROPERTY:espectre_runtime_testlib,SOURCES>
        "${ESPECTRE_TEST_ROOT}/mocks/esp_idf/esp_wifi_mock.cpp"
    )
    target_link_libraries(${target} PUBLIC
        espectre_core_ht40_testlib improv_wifi_testlib OpenSSL::Crypto
    )
    target_compile_definitions(${target} PUBLIC
        $<TARGET_PROPERTY:espectre_runtime_testlib,COMPILE_DEFINITIONS>
        ${ARGN}
    )
endfunction()

add_ht40_runtime_testlib(c5
    CONFIG_IDF_TARGET_ESP32=0 CONFIG_IDF_TARGET_ESP32C5=1
    CONFIG_SOC_WIFI_HE_SUPPORT=1 CONFIG_SOC_WIFI_SUPPORT_5G=1
    CONFIG_ESPECTRE_HT40_PAIRS_5G=1
)
add_ht40_runtime_testlib(c6
    CONFIG_IDF_TARGET_ESP32=0 CONFIG_IDF_TARGET_ESP32C6=1
    CONFIG_SOC_WIFI_HE_SUPPORT=1
)
add_ht40_runtime_testlib(esp32 CONFIG_IDF_TARGET_ESP32=1)

add_library(espectre_direct_ht40_testlib STATIC
    $<TARGET_PROPERTY:espectre_direct_service_testlib,SOURCES>
)
target_compile_definitions(espectre_direct_ht40_testlib
    PRIVATE ESPECTRE_TEST_REAL_MUTEX
    PUBLIC CONFIG_ESPECTRE_RAW_USB_SERIAL_JTAG=1
)
target_link_libraries(espectre_direct_ht40_testlib
    PUBLIC espectre_runtime_c6_ht40_testlib espectre_test_mocks
)

add_library(espectre_arduino_adapter_testlib STATIC
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/espectre_sensor.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/support/frontend_runtime_shim.cpp"
)
target_include_directories(espectre_arduino_adapter_testlib
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/mocks/arduino"
)
target_link_libraries(espectre_arduino_adapter_testlib
    PUBLIC
        espectre_runtime_testlib
        espectre_test_mocks
)

add_library(espectre_frontend_matter_testlib STATIC
    ${ESPECTRE_FRONTEND_MATTER_SOURCES}
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/runtime_direct_http_bridge.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/support/direct_http_service_mock.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/support/matter_bindings_mock.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/support/frontend_runtime_shim.cpp"
)
target_compile_definitions(espectre_frontend_matter_testlib
    PRIVATE
        ESPECTRE_HOST_WIFI_CONTROL_TEST=1
)
target_link_libraries(espectre_frontend_matter_testlib
    PUBLIC
        espectre_runtime_testlib
        espectre_test_mocks
)
target_include_directories(espectre_frontend_matter_testlib
    PUBLIC
        "${ESPECTRE_FRONTEND_ROOT}/matter/espectre"
)

add_library(espectre_frontend_native_testlib STATIC
    ${ESPECTRE_FRONTEND_NATIVE_SOURCES}
    "${CMAKE_CURRENT_SOURCE_DIR}/support/direct_http_service_mock.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/support/mqtt_transport_mock.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/support/ota_service_mock.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/support/frontend_runtime_shim.cpp"
)
target_link_libraries(espectre_frontend_native_testlib
    PUBLIC
        espectre_frontend_ota_protocol_testlib
        espectre_test_mocks
)
target_include_directories(espectre_frontend_native_testlib
    PUBLIC
        "${ESPECTRE_FRONTEND_ROOT}/native/espectre"
)

# Instrument every first-party static library, including adapters linked by a
# single test. Coverage flags on an executable do not instrument its libraries.
get_property(test_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
foreach(target_name IN LISTS test_targets)
    get_target_property(target_type "${target_name}" TYPE)
    if(target_name MATCHES "^espectre_" AND target_type STREQUAL "STATIC_LIBRARY")
        espectre_apply_coverage("${target_name}")
    endif()
endforeach()

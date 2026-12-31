function(add_espectre_test target_name source_path)
    set(options)
    set(oneValueArgs)
    set(multiValueArgs LIBRARIES)
    cmake_parse_arguments(ARG "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    add_executable("${target_name}" "${source_path}")
    target_link_libraries("${target_name}"
        PRIVATE
            espectre_test_support
            ${ARG_LIBRARIES}
    )
    add_test(NAME "${target_name}" COMMAND "${target_name}")
    set_tests_properties("${target_name}" PROPERTIES
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
        LABELS "unit"
    )
    espectre_apply_coverage("${target_name}")
endfunction()

function(add_espectre_dataset_cases target_name gate_name)
    set(shared_chips ESP32 C3 S2 S3 C5 C6)
    set_tests_properties("${target_name}" PROPERTIES
        LABELS "integration;performance;aggregate;dataset:${gate_name}"
    )
    foreach(chip IN LISTS shared_chips)
        string(TOLOWER "${chip}" chip_id)
        set(test_name "${target_name}.${gate_name}.${chip_id}")
        add_test(
            NAME "${test_name}"
            COMMAND "${target_name}" --gate "${gate_name}" --chip "${chip}"
        )
        set_tests_properties("${test_name}" PROPERTIES
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
            SKIP_RETURN_CODE 77
            LABELS "integration;performance;chip:${chip_id};dataset:${gate_name}"
        )
    endforeach()
endfunction()

add_espectre_test(test_utils
    "${CMAKE_CURRENT_SOURCE_DIR}/core/test_utils.cpp"
    LIBRARIES espectre_core_testlib
)

add_espectre_test(test_core_helpers
    "${CMAKE_CURRENT_SOURCE_DIR}/core/test_core_helpers.cpp"
    LIBRARIES espectre_core_testlib
)

add_espectre_test(test_hampel_filter
    "${CMAKE_CURRENT_SOURCE_DIR}/core/test_hampel_filter.cpp"
    LIBRARIES espectre_core_testlib
)

add_espectre_test(test_clocked_presence
    "${CMAKE_CURRENT_SOURCE_DIR}/core/test_clocked_presence.cpp"
    LIBRARIES espectre_core_testlib
)

add_espectre_test(test_lightweight_detector
    "${CMAKE_CURRENT_SOURCE_DIR}/core/test_lightweight_detector.cpp"
    LIBRARIES espectre_core_testlib
)

add_espectre_test(test_high_accuracy_detector
    "${CMAKE_CURRENT_SOURCE_DIR}/core/test_high_accuracy_detector.cpp"
    LIBRARIES espectre_core_testlib
)

foreach(suite IN ITEMS lightweight_detector high_accuracy_detector clocked_presence)
    add_espectre_test(test_${suite}_ht40
        "${CMAKE_CURRENT_SOURCE_DIR}/core/test_${suite}.cpp"
        LIBRARIES espectre_core_ht40_testlib
    )
endforeach()

add_espectre_test(test_traffic_generator
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/test_traffic_generator.cpp"
    LIBRARIES espectre_runtime_testlib
)

# Verify the shared raw injection default on another legacy-API target.
add_espectre_test(test_traffic_generator_s2
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/test_traffic_generator.cpp"
    LIBRARIES espectre_runtime_testlib
)
target_sources(test_traffic_generator_s2 PRIVATE
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/traffic_generator_service.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/wifi_tx_rate.cpp"
)
target_compile_definitions(test_traffic_generator_s2 PRIVATE
    CONFIG_IDF_TARGET_ESP32=0 CONFIG_IDF_TARGET_ESP32S2=1
)

# Raw injection remains OFDM when station TX A-MPDU is enabled.
add_espectre_test(test_traffic_generator_ampdu
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/test_traffic_generator.cpp"
    LIBRARIES espectre_runtime_testlib
)
target_sources(test_traffic_generator_ampdu PRIVATE
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/traffic_generator_service.cpp"
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/wifi_tx_rate.cpp"
)
target_compile_definitions(test_traffic_generator_ampdu PRIVATE
    CONFIG_ESP_WIFI_AMPDU_TX_ENABLED=1
)

# Compile both implementations with the same target and version as the test.
function(add_traffic_generator_variant variant)
    set(target test_traffic_generator_${variant})
    add_espectre_test(${target}
        "${CMAKE_CURRENT_SOURCE_DIR}/runtime/test_traffic_generator.cpp"
        LIBRARIES espectre_runtime_testlib
    )
    target_sources(${target} PRIVATE
        "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/traffic_generator_service.cpp"
        "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/wifi_tx_rate.cpp"
    )
    target_compile_definitions(${target} PRIVATE ${ARGN})
endfunction()

add_traffic_generator_variant(auto CONFIG_ESPECTRE_WIFI_TX_RATE_MBPS=\"0\")
add_traffic_generator_variant(s2_auto
    CONFIG_IDF_TARGET_ESP32=0 CONFIG_IDF_TARGET_ESP32S2=1
    CONFIG_ESPECTRE_WIFI_TX_RATE_MBPS=\"0\"
)

function(add_c5_traffic_variant variant idf_version tx_rate expect_compat)
    add_traffic_generator_variant(c5_${variant}
        CONFIG_IDF_TARGET_ESP32=0 CONFIG_IDF_TARGET_ESP32C5=1
        CONFIG_ESPECTRE_WIFI_TX_RATE_MBPS=\"${tx_rate}\"
        ESP_IDF_VERSION=${idf_version} EXPECT_VHT20_COMPAT=${expect_compat}
    )
endfunction()

# Keep expected outcomes independent of the driver guard. The next patch
# numbers are synthetic probes for accidental use of the private setter.
add_c5_traffic_variant(idf_553  0x050503 0 true)
add_c5_traffic_variant(idf_554  0x050504 0 true)
add_c5_traffic_variant(prev_idf 0x050505 0 true)
add_c5_traffic_variant(auto     0x050506 0 true)
add_c5_traffic_variant(fixed    0x050506 6 true)
add_c5_traffic_variant(next_idf 0x050507 0 false)
add_c5_traffic_variant(idf_610  0x060100 0 false)
add_c5_traffic_variant(idf_611  0x060101 0 true)
add_c5_traffic_variant(idf_612  0x060102 0 false)

add_espectre_test(test_runtime_helpers
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/test_runtime_helpers.cpp"
    LIBRARIES espectre_runtime_testlib
)

# Exercise the HE metadata branch in the same capture admission test owner.
add_espectre_test(test_runtime_helpers_he
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/test_runtime_helpers.cpp"
    LIBRARIES espectre_runtime_testlib
)
target_sources(test_runtime_helpers_he PRIVATE
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/csi_capture_service.cpp"
)
target_compile_definitions(test_runtime_helpers_he PRIVATE CONFIG_SOC_WIFI_HE_SUPPORT=1)

add_espectre_test(test_frontend_sysinfo_helpers
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/test_frontend_sysinfo_helpers.cpp"
    LIBRARIES espectre_runtime_testlib
)

add_espectre_test(test_periodic_sensing_status_logger
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/test_periodic_sensing_status_logger.cpp"
    LIBRARIES espectre_runtime_testlib
)

add_espectre_test(test_device_identity
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/test_device_identity.cpp"
    LIBRARIES espectre_runtime_testlib
)

add_espectre_test(test_device_identity_psa
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/test_device_identity.cpp"
    LIBRARIES espectre_runtime_testlib
)
target_sources(test_device_identity_psa PRIVATE
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/device_identity.cpp"
)
target_compile_definitions(test_device_identity_psa PRIVATE ESP_IDF_VERSION=0x060000)

foreach(target IN ITEMS test_device_identity test_device_identity_psa)
    set(identity_failures mac_failure hash_failure)
    if(target STREQUAL "test_device_identity_psa")
        list(APPEND identity_failures init_failure short_digest long_digest empty_digest)
    endif()
    foreach(scenario IN LISTS identity_failures)
        add_test(NAME "${target}.${scenario}" COMMAND "${target}" "${scenario}")
        set_tests_properties("${target}.${scenario}" PROPERTIES LABELS "unit")
    endforeach()
endforeach()

add_espectre_test(test_ota_service_https
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/test_ota_service_https.cpp"
    LIBRARIES espectre_ota_https_testlib
)

add_espectre_test(test_runtime_frontend_controller
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/test_runtime_frontend_controller.cpp"
    LIBRARIES espectre_frontend_matter_testlib
)

add_espectre_test(test_runtime_direct_http_bridge
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/test_runtime_direct_http_bridge.cpp"
    LIBRARIES espectre_frontend_matter_testlib espectre_direct_service_testlib
)

add_espectre_test(test_sdk_surface
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/test_sdk_surface.cpp"
    LIBRARIES espectre_runtime_testlib
)

add_espectre_test(test_runtime_sensing_invalid_kconfig
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/test_runtime_sensing_invalid_kconfig.cpp"
    LIBRARIES espectre_runtime_invalid_kconfig_testlib
)

add_espectre_test(test_runtime_detector_switch
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/test_runtime_detector_switch.cpp"
    LIBRARIES espectre_runtime_testlib
)

# Exercise the VHT20 receive path with matching C5 metadata in the runtime,
# CSI callback, and Wi-Fi mock. The classic runtime uses a different RX layout.
add_espectre_test(test_runtime_detector_switch_c5
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/test_runtime_detector_switch.cpp"
    LIBRARIES espectre_core_testlib improv_wifi_testlib OpenSSL::Crypto
)
target_sources(test_runtime_detector_switch_c5 PRIVATE
    $<TARGET_PROPERTY:espectre_runtime_testlib,SOURCES>
    "${ESPECTRE_TEST_ROOT}/mocks/esp_idf/esp_wifi_mock.cpp"
)
target_compile_definitions(test_runtime_detector_switch_c5 PRIVATE
    $<TARGET_PROPERTY:espectre_runtime_testlib,COMPILE_DEFINITIONS>
    CONFIG_IDF_TARGET_ESP32=0 CONFIG_IDF_TARGET_ESP32C5=1
    CONFIG_SOC_WIFI_HE_SUPPORT=1 CONFIG_SOC_WIFI_SUPPORT_5G=1
)

# Exercise C6 traffic eligibility through the same runtime and frontend paths.
add_espectre_test(test_runtime_detector_switch_c6
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/test_runtime_detector_switch.cpp"
    LIBRARIES espectre_runtime_testlib
)
target_sources(test_runtime_detector_switch_c6 PRIVATE
    "${ESPECTRE_CPP_ROOT}/runtime/runtime_config_utils.cpp"
)
target_compile_definitions(test_runtime_detector_switch_c6 PRIVATE
    CONFIG_IDF_TARGET_ESP32=0 CONFIG_IDF_TARGET_ESP32C6=1
)

add_espectre_test(test_wifi_lifecycle
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/test_wifi_lifecycle.cpp"
    LIBRARIES espectre_runtime_testlib
)

# Station rates belong to Wi-Fi startup, independently of traffic generation.
foreach(variant IN ITEMS s2 auto ampdu 6m c6)
    add_espectre_test(test_wifi_lifecycle_${variant}
        "${CMAKE_CURRENT_SOURCE_DIR}/runtime/test_wifi_lifecycle.cpp"
        LIBRARIES espectre_runtime_testlib
    )
    target_sources(test_wifi_lifecycle_${variant} PRIVATE
        "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/wifi_lifecycle.cpp"
        "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/wifi_tx_rate.cpp"
    )
endforeach()
target_compile_definitions(test_wifi_lifecycle_s2 PRIVATE
    CONFIG_IDF_TARGET_ESP32=0 CONFIG_IDF_TARGET_ESP32S2=1
)
target_compile_definitions(test_wifi_lifecycle_c6 PRIVATE
    CONFIG_IDF_TARGET_ESP32=0 CONFIG_IDF_TARGET_ESP32C6=1 CONFIG_SOC_WIFI_HE_SUPPORT=1
)
target_sources(test_wifi_lifecycle_c6 PRIVATE
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/standalone_wifi_service.cpp"
    "${ESPECTRE_TEST_ROOT}/mocks/esp_idf/esp_wifi_mock.cpp"
)
target_compile_definitions(test_wifi_lifecycle_auto PRIVATE
    CONFIG_ESPECTRE_WIFI_TX_RATE_MBPS=\"0\"
)
target_compile_definitions(test_wifi_lifecycle_ampdu PRIVATE
    CONFIG_ESP_WIFI_AMPDU_TX_ENABLED=1
)
target_compile_definitions(test_wifi_lifecycle_6m PRIVATE
    CONFIG_ESPECTRE_WIFI_TX_RATE_MBPS=\"6\"
)

# Exercise the MicroPython Wi-Fi bridge against the same station-rate policy.
foreach(target IN ITEMS test_wifi_lifecycle test_wifi_lifecycle_s2 test_wifi_lifecycle_auto
                        test_wifi_lifecycle_ampdu test_wifi_lifecycle_6m test_wifi_lifecycle_c6)
    target_sources(${target} PRIVATE
        "${ESPECTRE_REPO_ROOT}/src/python/micro_espectre/firmware/native_components/native_wifi.cpp"
    )
    target_include_directories(${target} PRIVATE
        "${ESPECTRE_REPO_ROOT}/src/python/micro_espectre/firmware/native_components"
    )
endforeach()

add_espectre_test(test_wifi_lifecycle_dual_band
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/test_wifi_lifecycle_dual_band.cpp"
    LIBRARIES espectre_runtime_dual_band_testlib
)

add_espectre_test(test_wifi_lifecycle_c5_ht40
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/test_wifi_lifecycle_dual_band.cpp"
    LIBRARIES espectre_runtime_c5_ht40_testlib
)

# Call the ESP-IDF connection hook explicitly on hosts without GNU ld --wrap.
foreach(target IN ITEMS test_wifi_lifecycle_dual_band test_wifi_lifecycle_c5_ht40)
    target_sources(${target} PRIVATE "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/wifi_station_policy.cpp")
endforeach()
target_compile_definitions(test_wifi_lifecycle_c5_ht40 PRIVATE ESPECTRE_DEDICATED_STATION)

add_espectre_test(test_mdns_discovery_service
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/test_mdns_discovery_service.cpp"
    LIBRARIES espectre_runtime_testlib espectre_native_mdns_bootstrap_testlib
)

add_espectre_test(test_direct_http_service
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/test_direct_http_service.cpp"
    LIBRARIES espectre_direct_service_testlib
)

add_espectre_test(test_direct_http_service_ht40
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/test_direct_http_service.cpp"
    LIBRARIES espectre_direct_ht40_testlib
)

add_espectre_test(test_mqtt_transport_esp_idf
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/test_mqtt_transport_esp_idf.cpp"
    LIBRARIES espectre_runtime_testlib espectre_test_mocks
)
add_espectre_test(test_mqtt_transport_esp_idf_no_bundle
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/test_mqtt_transport_esp_idf.cpp"
    LIBRARIES espectre_runtime_testlib espectre_test_mocks
)
foreach(target IN ITEMS test_mqtt_transport_esp_idf test_mqtt_transport_esp_idf_no_bundle)
    target_sources(${target} PRIVATE "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/mqtt_transport_esp_idf.cpp")
endforeach()
target_compile_definitions(test_mqtt_transport_esp_idf PRIVATE CONFIG_MBEDTLS_CERTIFICATE_BUNDLE=1)

add_espectre_test(test_pending_event
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/test_pending_event.cpp"
    LIBRARIES espectre_runtime_testlib
)

add_espectre_test(test_wifi_provisioning_service
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/test_wifi_provisioning_service.cpp"
    LIBRARIES espectre_runtime_testlib
)

add_espectre_test(test_wifi_bssid_pin_service
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/test_wifi_bssid_pin_service.cpp"
    LIBRARIES espectre_runtime_testlib
)

add_espectre_test(test_device_config_store
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/test_device_config_store.cpp"
    LIBRARIES espectre_runtime_testlib
)

add_espectre_test(test_espectre_protocol
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/test_espectre_protocol.cpp"
    LIBRARIES espectre_frontend_ota_protocol_testlib
)

add_espectre_test(test_csi_pipeline
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/test_csi_pipeline.cpp"
    LIBRARIES espectre_runtime_testlib
)

add_espectre_test(test_csi_frame_identity
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/test_csi_frame_identity.cpp"
    LIBRARIES espectre_runtime_testlib
)

add_espectre_test(test_csi_frame_identity_c5
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/test_csi_frame_identity.cpp"
    LIBRARIES espectre_runtime_testlib
)
target_sources(test_csi_frame_identity_c5 PRIVATE
    "${ESPECTRE_CPP_ROOT}/runtime/esp_idf/csi_frame_identity.cpp"
)
target_compile_definitions(test_csi_frame_identity_c5 PRIVATE
    CONFIG_IDF_TARGET_ESP32=0 CONFIG_IDF_TARGET_ESP32C5=1 CONFIG_SOC_WIFI_HE_SUPPORT=1
)

foreach(variant IN ITEMS c5 c6 esp32)
    add_espectre_test(test_csi_frame_identity_${variant}_ht40
        "${CMAKE_CURRENT_SOURCE_DIR}/runtime/test_csi_frame_identity.cpp"
        LIBRARIES espectre_runtime_${variant}_ht40_testlib
    )
endforeach()

add_espectre_test(test_csi_traffic_service
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/test_csi_traffic_service.cpp"
    LIBRARIES espectre_runtime_testlib
)

add_espectre_test(test_udp_listener
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/test_udp_listener.cpp"
    LIBRARIES espectre_runtime_testlib
)

add_espectre_test(test_motion_detection
    "${CMAKE_CURRENT_SOURCE_DIR}/integration/test_motion_detection.cpp"
    LIBRARIES espectre_runtime_testlib
)

add_espectre_test(test_long_recordings
    "${CMAKE_CURRENT_SOURCE_DIR}/integration/test_long_recordings.cpp"
    LIBRARIES espectre_runtime_testlib
)

add_espectre_test(test_low_rssi
    "${CMAKE_CURRENT_SOURCE_DIR}/integration/test_low_rssi.cpp"
    LIBRARIES espectre_runtime_testlib
)

add_espectre_test(test_empty_rooms
    "${CMAKE_CURRENT_SOURCE_DIR}/integration/test_empty_rooms.cpp"
    LIBRARIES espectre_runtime_testlib
)

add_espectre_test(test_packet_rate_adaptation
    "${CMAKE_CURRENT_SOURCE_DIR}/integration/test_packet_rate_adaptation.cpp"
    LIBRARIES espectre_runtime_testlib
)

add_espectre_dataset_cases(test_motion_detection normal)
add_espectre_dataset_cases(test_motion_detection reserved)
add_espectre_dataset_cases(test_long_recordings long)
add_espectre_dataset_cases(test_low_rssi weak)
add_espectre_dataset_cases(test_empty_rooms empty)
add_espectre_dataset_cases(test_packet_rate_adaptation packet_rate)

add_espectre_test(test_emulator_csi_replay
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/test_emulator_csi_replay.cpp"
    LIBRARIES espectre_frontend_emulator_replay_testlib
)
add_test(NAME test_emulator_csi_replay.active COMMAND test_emulator_csi_replay --active)
set_tests_properties(test_emulator_csi_replay.active PROPERTIES
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    LABELS "unit"
)

add_espectre_test(test_native_frontend_lifecycle
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/test_native_frontend_lifecycle.cpp"
    LIBRARIES espectre_frontend_native_testlib
)
target_sources(test_native_frontend_lifecycle PRIVATE "${ESPECTRE_FRONTEND_ROOT}/primary_console.cpp")
target_compile_definitions(test_native_frontend_lifecycle PRIVATE CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG=1)

add_espectre_test(test_native_direct_frontend
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/test_native_direct_frontend.cpp"
    LIBRARIES espectre_frontend_native_testlib
)

add_espectre_test(test_native_mqtt_frontend
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/test_native_mqtt_frontend.cpp"
    LIBRARIES espectre_frontend_native_testlib
)

add_espectre_test(test_home_assistant_mqtt_frontend
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/test_home_assistant_mqtt_frontend.cpp"
    LIBRARIES espectre_frontend_native_testlib
)

add_espectre_test(test_native_frontend_ota
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/test_native_frontend_ota.cpp"
    LIBRARIES espectre_frontend_native_testlib
)

add_espectre_test(test_recovery_button_service
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/test_recovery_button_service.cpp"
    LIBRARIES espectre_frontend_native_testlib
)

add_espectre_test(test_arduino_adapter
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/test_arduino_adapter.cpp"
    LIBRARIES espectre_arduino_adapter_testlib
)

add_espectre_test(test_matter_frontend
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/test_matter_frontend.cpp"
    LIBRARIES espectre_frontend_matter_testlib
)

option(ESPECTRE_TEST_SDK_COMPATIBILITY "Run released SDK consumer tests against the current SDK" OFF)
if(ESPECTRE_TEST_SDK_COMPATIBILITY)
    find_package(Git REQUIRED)
    set(sdk_compat_commit d6f731b6d39a089c99de08377315da217aaef336) # 3.2.2
    set(sdk_compat_dir "${CMAKE_CURRENT_BINARY_DIR}/sdk_compat")
    file(MAKE_DIRECTORY "${sdk_compat_dir}")
    add_custom_target(sdk_compatibility)

    # Import only consumer code. SDK headers, libraries, and host shims must all match the checkout.
    function(extract_sdk_consumer path)
        get_filename_component(filename "${path}" NAME)
        execute_process(
            COMMAND "${GIT_EXECUTABLE}" show "${sdk_compat_commit}:test/cpp/${path}"
            WORKING_DIRECTORY "${ESPECTRE_REPO_ROOT}"
            OUTPUT_FILE "${sdk_compat_dir}/${filename}"
            COMMAND_ERROR_IS_FATAL ANY
        )
    endfunction()

    function(add_sdk_compat_test name library)
        extract_sdk_consumer("suites/runtime/test_${name}.cpp")
        add_espectre_test("sdk_compat_${name}" "${sdk_compat_dir}/test_${name}.cpp" LIBRARIES "${library}")
        set_tests_properties("sdk_compat_${name}" PROPERTIES LABELS "sdk-compatibility")
        add_dependencies(sdk_compatibility "sdk_compat_${name}")
    endfunction()

    # The released generator must compile without implementing any new callbacks.
    extract_sdk_consumer("support/csi_traffic_fakes.h")
    add_sdk_compat_test(sdk_surface espectre_runtime_testlib)
    add_sdk_compat_test(csi_traffic_service espectre_runtime_testlib)
    add_sdk_compat_test(espectre_protocol espectre_frontend_ota_protocol_testlib)
    add_sdk_compat_test(runtime_direct_http_bridge espectre_frontend_matter_testlib)

    # Also check the reverse direction for ESPECTRE_SDK_ROOT. Compile the current
    # Native adapters against the last SDK without binary Direct uploads. Never
    # link objects built with different versions of the SDK's configuration types.
    set(native_sdk_commit 991e650d21d97f705f344302b0c54676b71dbc98) # 3.2.3
    set(native_sdk_dir "${sdk_compat_dir}/${native_sdk_commit}/src/cpp")
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" archive --format=tar "${native_sdk_commit}" -- "src/cpp/*.h"
        WORKING_DIRECTORY "${ESPECTRE_REPO_ROOT}"
        OUTPUT_FILE "${sdk_compat_dir}/headers.tar"
        COMMAND_ERROR_IS_FATAL ANY
    )
    file(ARCHIVE_EXTRACT INPUT "${sdk_compat_dir}/headers.tar" DESTINATION "${sdk_compat_dir}/${native_sdk_commit}")
    add_library(sdk_compat_native_direct OBJECT EXCLUDE_FROM_ALL
        "${ESPECTRE_FRONTEND_ROOT}/native/espectre/home_assistant_mqtt_frontend.cpp"
        "${ESPECTRE_FRONTEND_ROOT}/native/espectre/native_command_bindings.cpp"
        "${ESPECTRE_FRONTEND_ROOT}/native/espectre/native_mqtt_frontend.cpp"
        "${ESPECTRE_FRONTEND_ROOT}/native/espectre/native_direct_frontend.cpp"
        "${ESPECTRE_FRONTEND_ROOT}/native/espectre/native_frontend.cpp"
    )
    target_include_directories(sdk_compat_native_direct PRIVATE
        "${native_sdk_dir}" "${native_sdk_dir}/core" "${native_sdk_dir}/runtime" "${native_sdk_dir}/runtime/esp_idf"
        "${ESPECTRE_FRONTEND_ROOT}" "${ESPECTRE_TEST_ROOT}/mocks" "${ESPECTRE_TEST_ROOT}/mocks/esp_idf"
    )
    add_dependencies(sdk_compatibility sdk_compat_native_direct)
endif()

# This is intentionally a probe rather than a CTest case: the Python owner
# suite executes it and compares its JSON with the independent MicroPython
# registry.
add_executable(espectre_capabilities_probe
    "${ESPECTRE_TEST_ROOT}/support/espectre_capabilities_probe.cpp"
)
target_link_libraries(espectre_capabilities_probe
    PRIVATE
        espectre_frontend_ota_protocol_testlib
)
espectre_apply_coverage(espectre_capabilities_probe)

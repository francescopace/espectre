idf_component_register(
    SRCS
        "app_main.cpp"
        "matter_bindings_esp_matter.cpp"
        "matter_commissioning_data.cpp"
        "matter_device_instance_info.cpp"
        "matter_dnssd_startup.cpp"
    INCLUDE_DIRS
        "."
        "../../espectre"
        "../../.."
    REQUIRES
        espectre
        bootloader_support
        esp_matter
        esp_partition
        log
        nvs_flash
)

target_compile_options(${COMPONENT_LIB} PRIVATE "-DCHIP_HAVE_CONFIG_H")

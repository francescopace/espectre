# Reuse the Native USB descriptor fix without replacing ESPHome's logger.
include("${CMAKE_CURRENT_LIST_DIR}/../../espectre_frontend_sources.cmake")

# ESP-IDF references the wrapper after the linker has passed this archive.
idf_component_register(
    SRCS "${ESPECTRE_FRONTEND_ROOT}/primary_console.cpp"
    PRIV_REQUIRES esp_rom
    WHOLE_ARCHIVE
)
espectre_link_primary_console(${COMPONENT_LIB})

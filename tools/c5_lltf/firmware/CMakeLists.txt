# SPDX-License-Identifier: GPL-3.0-only
cmake_minimum_required(VERSION 3.16)
set(COMPONENTS main)
include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(c5-lltf)
if(NOT IDF_TARGET STREQUAL "esp32c5")
    message(FATAL_ERROR "This LLTF experiment requires an ESP32-C5")
endif()

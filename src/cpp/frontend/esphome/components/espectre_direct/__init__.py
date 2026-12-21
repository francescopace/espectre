# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""ESPectre Direct API for the espectre component built into ESPHome.

The built-in component owns sensing and its entities. This add-on serves the
ESPectre Direct API next to it: device, sensing, and diagnostics resources,
live events, raw CSI collection, and discovery. Sensing changes are handed to
the built-in component, so its entities and saved settings stay right.

Author: Francesco Pace <francesco.pace@gmail.com>
"""

import os
from pathlib import Path
import re

import esphome.codegen as cg
from esphome.components import esp32, espectre, socket, wifi
from esphome.components.esp32.const import KEY_COMPONENTS, KEY_ESP32, KEY_PATH, KEY_REF, KEY_REPO
from esphome.components.logger import USB_CDC
import esphome.config_validation as cv
from esphome.const import CONF_HARDWARE_UART, CONF_ID, CONF_LOGGER, CONF_PATH, CONF_PORT, CONF_VERSION
from esphome.core import CORE, EsphomeError
from esphome.coroutine import CoroPriority, coroutine_with_priority
from esphome.helpers import copy_file_if_changed
from esphome.yaml_util import ESPHomeDataBase, make_data_base

CODEOWNERS = ["@francescopace"]
DEPENDENCIES = ["espectre", "wifi"]
AUTO_LOAD = ["mdns"]

CONF_RAW_CSI = "raw_csi"
CONF_SDK = "sdk"

# ESPECTRE_DIRECT_HTTP_PORT in the SDK.
DIRECT_HTTP_PORT = 62587
SDK_COMPONENT = "francescopace/espectre"
SDK_DIRECTORIES = ("francescopace__espectre", "espectre")
SDK_SOURCE_DIRECTORIES = ("core", "runtime")
SDK_SOURCE_SUFFIXES = {".h", ".hpp", ".c", ".cpp", ".cmake"}
SDK_BUILD_FILES = {"CMakeLists.txt", "Kconfig.projbuild", "idf_component.yml"}
# The first SDK with guest access to a runtime that another component owns.
MIN_SDK_VERSION = (3, 2, 0)
MIN_EXTENDED_HITS_SDK_VERSION = (3, 2, 3)
LEGACY_MOTION_HITS_MAX = 20

espectre_direct_ns = cg.esphome_ns.namespace("espectre_direct")
ESPectreDirect = espectre_direct_ns.class_("ESPectreDirect", cg.Component)


def _sdk_path(value):
    # A relative directory can exist beside both the main YAML and an included
    # package. Let ESPHome resolve the header using the declaring document.
    header = str(Path(cv.string_strict(value)) / "espectre_sdk.h")
    if isinstance(value, ESPHomeDataBase):
        header = make_data_base(header, value)
    return str(cv.file_(header).parent.resolve())


def _sdk_source_files(source):
    """Keep the SDK build inputs separate from frontend and example trees."""
    for root, dirs, files in source.walk():
        if root == source:
            dirs[:] = [d for d in dirs if d in SDK_SOURCE_DIRECTORIES]
        else:
            dirs[:] = [d for d in dirs if not d.startswith((".", "build")) and d != "managed_components"]
        for name in files:
            path = root / name
            if name.startswith(".") or path.is_symlink():
                continue
            if name in SDK_BUILD_FILES or path.suffix in SDK_SOURCE_SUFFIXES:
                yield path


def _stage_sdk(source):
    """ESP-IDF names a local component after its real directory, even for symlinks."""
    if source.name in SDK_DIRECTORIES:
        return source
    staged = CORE.relative_build_path("espectre_sdk", "espectre")
    wanted = set()
    for path in _sdk_source_files(source):
        target = staged / path.relative_to(source)
        copy_file_if_changed(path, target)
        wanted.add(target)
    # A source removed between builds must not survive in the copy.
    for path in _sdk_source_files(staged):
        if path not in wanted:
            path.unlink()
    return staged


CONFIG_SCHEMA = cv.All(
    cv.Schema(
        {
            cv.GenerateID(): cv.declare_id(ESPectreDirect),
            cv.GenerateID(espectre.CONF_ESPECTRE_ID): cv.use_id(espectre.ESPectreComponent),
            cv.Optional(CONF_PORT, default=DIRECT_HTTP_PORT): cv.port,
            cv.Optional(CONF_RAW_CSI, default=True): cv.boolean,
            # Explicit YAML settings take precedence over ESPECTRE_SDK_ROOT.
            cv.Optional(CONF_SDK): cv.Schema(
                {
                    cv.Exclusive(CONF_VERSION, CONF_SDK): cv.string_strict,
                    cv.Exclusive(CONF_PATH, CONF_SDK): _sdk_path,
                }
            ),
        }
    ).extend(cv.COMPONENT_SCHEMA),
    cv.only_on_esp32,
    # The SDK starts a separate esp_http_server with seven client slots,
    # one TCP listener, and two UDP control sockets.
    socket.consume_sockets(7, "espectre_direct"),
    socket.consume_sockets(1, "espectre_direct", socket.SocketType.TCP_LISTEN),
    socket.consume_sockets(2, "espectre_direct", socket.SocketType.UDP),
)


def _sdk_version(ref):
    """Return a release version as a tuple, or None for a branch, a commit, or a pre-release."""
    match = re.fullmatch(r"(?:={1,2}\s*)?v?(\d+)\.(\d+)\.(\d+)", str(ref).strip())
    return tuple(map(int, match.groups())) if match else None


def _local_sdk_compatible(source, extended):
    # Checkout versions are stamped only when packaging a release.
    runtime = Path(source) / "runtime"
    if not (runtime / "esp_idf/runtime_guest_access.h").is_file():
        return False
    if not extended:
        return True
    # The runtime and the Direct callbacks must both accept the extended range.
    field = re.compile(rb"^\s*(?:std::)?uint8_t\s+motion_hits_max\b", re.MULTILINE)
    for header in (runtime / "runtime_config.h", runtime / "esp_idf/runtime_direct_http_bridge.h"):
        if not header.is_file() or not field.search(header.read_bytes()):
            return False
    return True


# ESPHome applies esp32.framework.components at FINAL, after Direct selects its SDK.
@coroutine_with_priority(CoroPriority.FINAL - 1)
async def _require_compatible_sdk(motion_hits_max):
    """Check the dependency that ESPHome will write to the ESP-IDF manifest."""
    selected = CORE.data[KEY_ESP32][KEY_COMPONENTS].get(SDK_COMPONENT, {})
    extended = motion_hits_max is not None and motion_hits_max > LEGACY_MOTION_HITS_MAX
    minimum = MIN_EXTENDED_HITS_SDK_VERSION if extended else MIN_SDK_VERSION
    if not selected.get(KEY_REPO) and (path := selected.get(KEY_PATH)):
        # Local paths are relative to the manifest. Git paths name a repository subdirectory.
        source = (CORE.relative_build_path("src") / os.path.expandvars(path)).resolve()
        compatible = _local_sdk_compatible(source, extended)
        choice = f"the local SDK at {path}"
    else:
        ref = selected.get(KEY_REF)
        version = _sdk_version(ref)
        # Preserve non-release references for legacy components.
        compatible = version >= minimum if version is not None else not extended
        choice = f"SDK version {ref!r}"

    if compatible:
        return
    required = ".".join(map(str, minimum))
    reason = f"the built-in espectre component with up to {motion_hits_max} motion hits" if extended else "guest access"
    raise EsphomeError(
        f"espectre_direct cannot use {choice} for {reason}. "
        "Remove any `francescopace/espectre` override from `esp32.framework.components`. "
        f"Set `espectre_direct.sdk.version` to an exact release of ESPectre SDK {required} or later, "
        "or point `espectre_direct.sdk.path` to a compatible SDK directory."
    )


# Runs after the built-in component, whose SDK version this may replace.
@coroutine_with_priority(CoroPriority.LATE)
async def to_code(config):
    wifi.request_wifi_connect_state_listener()
    wifi.request_wifi_scan_results()
    wifi.request_wifi_scan_results_listener()
    var = cg.new_Pvariable(config[CONF_ID])
    await cg.register_component(var, config)
    parent = await cg.get_variable(config[espectre.CONF_ESPECTRE_ID])
    cg.add(var.set_parent(parent))
    cg.add(var.set_port(config[CONF_PORT]))
    cg.add(var.set_raw_csi(config[CONF_RAW_CSI]))
    # ESPHome 2026.10 has no motion hit controls; the C++ side requires this from 2026.11.
    motion_hits_max = getattr(espectre, "MOTION_HITS_MAX", None)
    if motion_hits_max is not None:
        cg.add_define("ESPECTRE_DIRECT_MOTION_HITS_MAX", motion_hits_max)

    sdk = config.get(CONF_SDK, {})
    if CONF_VERSION in sdk:
        esp32.add_idf_component(name=SDK_COMPONENT, ref=sdk[CONF_VERSION])
    elif override := sdk.get(CONF_PATH) or os.environ.get("ESPECTRE_SDK_ROOT"):
        try:
            source = sdk[CONF_PATH] if CONF_PATH in sdk else _sdk_path(override)
        except cv.Invalid as err:
            raise EsphomeError(f"Invalid ESPECTRE_SDK_ROOT: {err}") from err
        esp32.add_idf_component(name=SDK_COMPONENT, path=str(_stage_sdk(Path(source))))
    else:
        # A Git add-on carries its own checkout, even in Device Builder.
        checkout_sdk = (Path(__file__).parent / "../../../..").resolve()
        if (checkout_sdk / "espectre_sdk.h").is_file():
            esp32.add_idf_component(name=SDK_COMPONENT, path=str(_stage_sdk(checkout_sdk)))
    CORE.add_job(_require_compatible_sdk, motion_hits_max)
    # The built-in sensor and the SDK do not link the firmware's S2 console fix.
    if (esp32.get_esp32_variant() == esp32.VARIANT_ESP32S2
            and CORE.config.get(CONF_LOGGER, {}).get(CONF_HARDWARE_UART) == USB_CDC):
        console = Path(__file__).resolve().parents[2] / "espectre_s2_cdc"
        if console.is_dir():
            esp32.add_idf_component(name=console.name, path=str(console))
    esp32.add_idf_sdkconfig_option("CONFIG_ESPECTRE_SDK_ENABLE_DIRECT", True)
    esp32.include_builtin_idf_component("esp_http_server")

# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""
ESPectre - CLI ESPHome

ESPHome frontend wrappers.

Author: Francesco Pace <francesco.pace@gmail.com>
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

import yaml

from .build_artifacts import print_build_artifact_metadata
from .common import (
    Fore,
    REPO_ROOT,
    Style,
    resolve_serial_port,
)
from .idf import flash_factory_image, flash_prebuilt_idf_build
from .targets import ESPHOME_CONFIGS, IDF_TARGET_BY_CHIP, resolve_esphome_config

ACTION_MAP = {
    "build": "compile",
    "flash": "upload",
    "config": "config",
    "monitor": "logs",
}

ESPHOME_COMMAND_PREFIX = [
    "esphome",
    "--toolchain",
    "esp-idf",
    "-s",
    "component_source",
    "local",
]


def detect_espectre_project_version() -> str:
    """Resolve the canonical firmware version through the shared repository script."""
    version_script = REPO_ROOT / ".github" / "scripts" / "detect_git_version.py"
    try:
        process = subprocess.Popen(
            [sys.executable, str(version_script)],
            cwd=REPO_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        stdout, _ = process.communicate()
    except OSError:
        return ""
    return stdout.strip() if process.returncode == 0 else ""


def _shared_esphome_stem(config_path: Path) -> bool:
    """A removed sibling may still have written the old stem-only build."""
    sibling = config_path.with_suffix(".yml" if config_path.suffix == ".yaml" else ".yaml")
    storage = config_path.parent / ".esphome" / "storage"
    return sibling.exists() or (storage / f"{sibling.name}.json").exists()


def esphome_build_root(config_path: Path, *, example: bool = False) -> Path:
    """Return the config-specific root passed to ESPHome for local builds."""
    data = config_path.parent / ".esphome"
    isolated = data / "build-by-config" / config_path.name
    if example or config_path in ESPHOME_CONFIGS.values():
        if not isolated.exists() and not _shared_esphome_stem(config_path):
            return data / "build" / config_path.stem
    return isolated


def esphome_command_environment(config_path: Path, *, example: bool = False) -> dict[str, str]:
    """Isolate each repository config while preserving the caller environment."""
    environment = os.environ.copy()
    environment["ESPHOME_BUILD_PATH"] = str(esphome_build_root(config_path, example=example))
    # ESPHome 2026.12 lacks this platform. Probe the installation so development builds work too.
    if (
        config_path.name in {"espectre-c5.yaml", "espectre-cyd-c5.yaml"}
        and find_spec("esphome") is not None
        and find_spec("esphome.components.wifi.select") is not None
    ):
        environment.setdefault("ESPECTRE_WIFI_BAND_SELECT", "true")
    if not environment.get("ESPECTRE_GIT_VERSION"):
        version = detect_espectre_project_version()
        if version:
            environment["ESPECTRE_GIT_VERSION"] = version
    return environment


def _esphome_build_inputs(path: Path) -> dict:
    """Keep local build settings without loading unrelated secrets or component includes."""
    from esphome import yaml_util
    from esphome.core import EsphomeError

    with path.open(encoding="utf-8") as source:
        documents = list(yaml.compose_all(source, Loader=yaml.SafeLoader))
    if not documents or not isinstance(documents[-1], yaml.MappingNode):
        raise ValueError("Invalid ESPHome configuration")
    root = documents[-1]
    root.value = [(k, v) for k, v in root.value if k.value in ("esphome", "substitutions", "packages", "<<")]
    for key, node in root.value:
        if key.value == "esphome" and isinstance(node, yaml.MappingNode) and node.tag != "!include":
            node.value = [(k, v) for k, v in node.value if k.value in ("name", "build_path", "<<")]
    try:
        config = yaml_util.parse_yaml(path, io.StringIO(yaml.serialize(root)))
    except EsphomeError:
        # A prebuilt image may be flashed without the Wi-Fi secrets used at compile time.
        # Keep the package declarations so an inherited build_path still has to match.
        variables = next((v for k, v in root.value if k.value == "substitutions"), None)
        if not isinstance(variables, yaml.MappingNode) or not any(v.tag == "!secret" for _, v in variables.value):
            raise
        variables.value = [(k, v) for k, v in variables.value if v.tag != "!secret"]
        config = yaml_util.parse_yaml(path, io.StringIO(yaml.serialize(root)))
    packages = config.get("packages", {})
    if isinstance(packages, (dict, list)):
        for package in packages.values() if isinstance(packages, dict) else packages:
            if isinstance(package, yaml_util.IncludeFile):
                package.yaml_loader = lambda file: _esphome_build_inputs(file) if file.is_file() else {}
    return config


def _explicit_esphome_artifact(config_path: Path) -> Path | None:
    """Resolve a YAML build_path, which overrides ESPHOME_BUILD_PATH without appending the node name."""
    from esphome import config_validation as cv
    from esphome.components.packages import merge_packages
    from esphome.components.substitutions import ContextVars, do_substitution_pass, substitute
    from esphome.core import CORE, EsphomeError

    previous_path = CORE.config_path
    CORE.config_path = config_path
    try:
        substitutions = {"component_source": "local"}
        config = _esphome_build_inputs(config_path)
        if "packages" in config:
            # Expand local includes without fetching remote packages. Package variables
            # can only be checked once all packages have been merged.
            package_vars = do_substitution_pass(
                {"substitutions": config.get("substitutions", {})}, substitutions
            )
            config["packages"] = substitute(
                config["packages"], ["packages"], ContextVars(package_vars["substitutions"]), strict_undefined=False
            )
            config = merge_packages(config)
        # A default build needs no substitutions from unrelated include files.
        node = config.get("esphome", {})
        if isinstance(node, dict) and "build_path" not in node:
            return None
        node = do_substitution_pass(config, substitutions).get("esphome")
        if not node or "build_path" not in node:
            return None
        name, path = node["name"], node["build_path"]
        if not name or Path(name).name != name or not path:
            raise ValueError("Invalid ESPHome build path or node name")
        return CORE.data_dir / path / "build" / f"{name}.bin"
    except (EsphomeError, cv.Invalid, KeyError, OSError, TypeError, ValueError, yaml.YAMLError) as exc:
        raise FileNotFoundError(f"Cannot resolve the ESPHome build path for {config_path}") from exc
    finally:
        CORE.config_path = previous_path


def _check_esphome_build_owner(storage_path: Path, artifact: Path) -> None:
    """A second config using the same build directory may have overwritten the image."""
    directory = artifact.parent.resolve()
    for other in storage_path.parent.glob("*.y*ml.json"):
        if other == storage_path:
            continue
        try:
            metadata = json.loads(other.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            # Only a valid reference to this build is evidence of a conflicting owner.
            continue
        if not isinstance(metadata, dict):
            continue
        build = metadata.get("build_path")
        firmware = metadata.get("firmware_bin_path")
        if (
            (isinstance(build, str) and build and (Path(build) / "build").resolve() == directory)
            or (isinstance(firmware, str) and firmware and Path(firmware).resolve().parent == directory)
        ):
            raise FileNotFoundError(f"ESPHome build directory {directory} is also used by {other.stem}.")


def resolve_esphome_build_artifact(config_path: Path, *, allow_legacy: bool = False) -> Path:
    """Return the application image produced for an ESPHome config."""
    data = config_path.parent / ".esphome"
    storage_path = data / "storage" / f"{config_path.name}.json"
    explicit = _explicit_esphome_artifact(config_path)
    root = explicit.parents[1] if explicit else esphome_build_root(config_path)
    # Before extension-specific roots, both configs could have metadata
    # pointing to the same image, including after one overwrote the other.
    legacy_root = data / "build" / config_path.stem
    if not explicit and not root.exists() and not _shared_esphome_stem(config_path):
        root = legacy_root
    try:
        storage = json.loads(storage_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        if explicit:
            raise FileNotFoundError(f"Missing ESPHome build metadata for {config_path}. Rebuild this config.") from None
        # ESPHome appends the node name to the CLI's per-YAML build root.
        images = [node / "build" / f"{node.name}.bin" for node in root.glob("*")]
        candidates = [image for image in images if image.is_file()]
        if len(candidates) == 1:
            _check_esphome_build_owner(storage_path, candidates[0])
            return candidates[0]
        # A legacy single-config build has no per-YAML directory. Only report
        # it immediately after compiling the default example.
        legacy = data / "build" / "espectre" / "build" / "espectre.bin"
        if (
            allow_legacy and root == legacy_root and legacy.is_file()
            and list(root.parent.iterdir()) == [legacy.parents[1]]
            and list(config_path.parent.glob("*.y*ml")) == [config_path]
        ):
            return legacy
    except (OSError, ValueError) as exc:
        raise FileNotFoundError(f"Cannot read ESPHome build metadata for {config_path}") from exc
    else:
        if isinstance(storage, dict):
            firmware = storage.get("firmware_bin_path")
            build_path = storage.get("build_path")
            name = storage.get("name")
            directory = Path(build_path) / "build" if isinstance(build_path, str) and build_path else None
            if not firmware and directory and isinstance(name, str) and name:
                firmware = str(directory / f"{name}.bin")
            if isinstance(firmware, str) and firmware:
                artifact = Path(firmware)
                if (
                    (not explicit or artifact == explicit)
                    and artifact.resolve().is_relative_to(root.resolve())
                    and (not name or artifact.name == f"{name}.bin")
                    and (not build_path or artifact.parent == directory)
                    and artifact.is_file()
                ):
                    _check_esphome_build_owner(storage_path, artifact)
                    return artifact
    raise FileNotFoundError(f"Cannot identify the ESPHome build artifact for {config_path}. Rebuild this config.")


def _is_network_device(device: str | None) -> bool:
    """Return whether --device names a hostname, IP address, or URL rather than a serial port."""
    if not device:
        return False
    if device.startswith("/") or device.lower().startswith("com"):
        return False
    return True


def run_esphome_command(args) -> None:
    """Run an ESPHome action against the resolved repository config."""
    try:
        config_path = resolve_esphome_config(args.chip, args.config)
    except ValueError as e:
        print(f"{Fore.RED}❌ {e}{Style.RESET_ALL}")
        raise SystemExit(1)

    if not config_path.exists():
        print(f"{Fore.RED}❌ ESPHome config not found: {config_path}{Style.RESET_ALL}")
        raise SystemExit(1)

    action = ACTION_MAP[args.esphome_command]
    commands: list[list[str]] = []
    if args.esphome_command == "build":
        if getattr(args, "clean_all", False):
            commands.append([*ESPHOME_COMMAND_PREFIX, "clean-all", str(config_path)])
        elif getattr(args, "clean", False):
            commands.append([*ESPHOME_COMMAND_PREFIX, "clean", str(config_path)])

    command = [*ESPHOME_COMMAND_PREFIX, action, str(config_path)]
    device = getattr(args, "device", None)
    if args.esphome_command in {"flash", "monitor"} and not _is_network_device(device):
        if args.esphome_command == "flash":
            if args.chip is None:
                print(f"{Fore.RED}❌ --chip is required for serial flash.{Style.RESET_ALL}")
                raise SystemExit(1)
            chip = args.chip
            device = resolve_serial_port(
                device,
                chip=chip,
                frontend="esphome",
                purpose="flash",
            )
        else:
            device = resolve_serial_port(
                device,
                chip=getattr(args, "chip", None),
                frontend="esphome",
                purpose="monitor",
            )
    if args.esphome_command == "flash" and not _is_network_device(device):
        chip = args.chip
        try:
            if getattr(args, "firmware", None):
                flash_factory_image(
                    Path(args.firmware).resolve(),
                    device,
                    IDF_TARGET_BY_CHIP[chip],
                    chip=chip,
                    erase=bool(getattr(args, "erase", False)),
                )
            else:
                flash_prebuilt_idf_build(
                    resolve_esphome_build_artifact(config_path).parent,
                    device,
                    IDF_TARGET_BY_CHIP[chip],
                    chip=chip,
                    erase=bool(getattr(args, "erase", False)),
                )
        except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
            print(f"{Fore.RED}❌ Error flashing ESPHome firmware: {exc}{Style.RESET_ALL}")
            raise SystemExit(getattr(exc, "returncode", 1)) from exc
        return
    if device:
        command.extend(["--device", device])
    if getattr(args, "firmware", None):
        command.extend(["--file", args.firmware])
    commands.append(command)

    try:
        display_path = config_path.relative_to(REPO_ROOT)
    except ValueError:
        display_path = config_path
    print(f"{Fore.CYAN}Config: {display_path}{Style.RESET_ALL}")
    for command in commands:
        print(f"{Fore.CYAN}Command: {' '.join(command)}{Style.RESET_ALL}")
    try:
        for command in commands:
            subprocess.run(
                command,
                check=True,
                env=esphome_command_environment(config_path, example=not args.config),
            )
    except FileNotFoundError:
        print(f"{Fore.RED}❌ esphome not found. Install it in the project environment first.{Style.RESET_ALL}")
        raise SystemExit(1)
    except subprocess.CalledProcessError as e:
        print(f"{Fore.RED}❌ ESPHome command failed with exit code {e.returncode}{Style.RESET_ALL}")
        raise SystemExit(e.returncode)
    if args.esphome_command == "build" and bool(getattr(args, "json", False)):
        try:
            artifact = resolve_esphome_build_artifact(config_path, allow_legacy=not args.config)
            print_build_artifact_metadata(
                frontend="esphome",
                chip=getattr(args, "chip", None),
                artifact=artifact,
            )
        except FileNotFoundError as exc:
            print(f"{Fore.RED}❌ {exc}{Style.RESET_ALL}")
            raise SystemExit(1) from exc

# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""
ESPectre - CLI IDF

Thin wrappers around idf.py for ESPectre frontends.

Author: Francesco Pace <francesco.pace@gmail.com>
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
import json
import os
import re
import shlex
import shutil
import subprocess
import time
from pathlib import Path
from typing import TYPE_CHECKING

from .build_artifacts import print_build_artifact_metadata, publish_idf_flash_artifacts
from .common import (
    Fore,
    REPO_ROOT,
    Style,
    cli_command,
    get_serial_port,
    resolve_serial_port,
    serial_console_mode,
)
from .esptool_runner import (
    flash_build as run_esptool_flash_build,
    flash_factory_image as run_esptool_flash_factory_image,
    run_firmware,
)
from .idf_container import (
    DockerBackendError,
    IDF_VERSION,
    IDF_DOCKER_IMAGE,
    container_sdk_root,
    ensure_docker_backend,
    run_idf_container,
)
from .targets import (
    IDF_APP_BIN_NAMES,
    IDF_FRONTENDS,
    IDF_TARGET_BY_CHIP,
    resolve_idf_target,
)


if TYPE_CHECKING:
    import serial


MATTER_QR_PATTERN = re.compile(rb"MATTER_QR=(MT:[A-Z0-9.\-]+)(?:\x1b\[0m)?\r?$")
MATTER_MANUAL_CODE_PATTERN = re.compile(rb"MATTER_MANUAL_CODE=([0-9]{11}(?:[0-9]{10})?)(?:\x1b\[0m)?\r?$")
IDF_TARGET_CONFIG_PATTERN = re.compile(r'^CONFIG_IDF_TARGET="([^"]+)"$', re.MULTILINE)
ESPHOME_IDF_STAMP_FILE = ".esphome.stamp.json"


@dataclass(frozen=True)
class ResolvedIdfEnvironment:
    """Describe how the CLI will launch idf.py on the current host."""

    mode: str
    source: str
    install_dir: Path | None = None
    export_script: Path | None = None
    export_kind: str | None = None
    idf_path_entry: str | None = None
    python_executable: Path | None = None
    process_env: dict[str, str] | None = None

    def release_version(self) -> str:
        """Read the release from this installation without running its tools."""
        if self.install_dir is None:
            raise RuntimeError("The resolved local ESP-IDF path is unavailable")
        version_file = self.install_dir / "version.txt"
        if not version_file.is_file():
            raise RuntimeError(f"ESP-IDF version file is missing: {version_file}")
        return version_file.read_text(encoding="utf-8").strip().removeprefix("v")


@dataclass(frozen=True)
class ResolvedIdfBuildBackend:
    """Selected local or Docker backend for an ESP-IDF build."""

    mode: str
    idf_environment: ResolvedIdfEnvironment | None = None
    docker: str | None = None


def remove_idf_artifacts(app_path: Path, artifact_names: list[str]) -> None:
    """Remove the selected ESP-IDF artifacts relative to the app directory."""
    removed: list[str] = []
    seen: set[str] = set()

    for artifact_name in artifact_names:
        if artifact_name in seen:
            continue
        seen.add(artifact_name)
        artifact_path = app_path / artifact_name
        if artifact_path.is_dir():
            shutil.rmtree(artifact_path)
            removed.append(artifact_name)
        elif artifact_path.exists():
            artifact_path.unlink()
            removed.append(artifact_name)

    if removed:
        print(f"{Fore.CYAN}Cleaned:   {', '.join(removed)}{Style.RESET_ALL}")
    else:
        print(f"{Fore.CYAN}Cleaned:   nothing to remove{Style.RESET_ALL}")


def clean_idf_build_artifacts(app_path: Path, build_dir_name: str | None = None) -> None:
    """Remove only the selected ESP-IDF build directory before rebuilding."""
    remove_idf_artifacts(app_path, [build_dir_name or "build"])


def clean_all_idf_build_artifacts(app_path: Path) -> None:
    """Remove all ESP-IDF build directories and shared frontend artifacts."""
    artifact_names = [
        entry.name
        for entry in app_path.iterdir()
        if entry.name == "build" or (entry.is_dir() and entry.name.startswith("build-"))
    ]
    if build_dir_name := os.environ.get("ESPECTRE_IDF_BUILD_DIR"):
        artifact_names.append(build_dir_name)
    artifact_names.extend(["sdkconfig", "sdkconfig.old", "dependencies.lock"])
    remove_idf_artifacts(app_path, artifact_names)


def resolve_sdkconfig_defaults(app_path: Path, idf_target: str | None = None) -> str:
    """Resolve SDKCONFIG defaults from the environment or local app defaults."""
    env_defaults = os.environ.get("SDKCONFIG_DEFAULTS")
    if env_defaults:
        return env_defaults

    sdkconfig_defaults = ["sdkconfig.defaults"]
    if idf_target:
        target_defaults = app_path / f"sdkconfig.defaults.{idf_target}"
        if target_defaults.exists():
            sdkconfig_defaults.append(target_defaults.name)
    if (app_path / "sdkconfig.wifi").exists():
        sdkconfig_defaults.append("sdkconfig.wifi")
    return ";".join(sdkconfig_defaults)


def build_idf_base_command(build_dir_name: str | None) -> list[str]:
    """Build the shared idf.py command prefix."""
    command = ["idf.py"]
    if build_dir_name:
        command.extend(["-B", build_dir_name])
    return command


def resolve_configured_idf_target(app_path: Path) -> str | None:
    """Read the configured ESP-IDF target from sdkconfig when present."""
    sdkconfig = app_path / "sdkconfig"
    if not sdkconfig.is_file():
        return None
    try:
        content = sdkconfig.read_text(encoding="utf-8")
    except OSError:
        return None
    match = IDF_TARGET_CONFIG_PATTERN.search(content)
    return match.group(1) if match else None


def resolve_idf_build_dir_name(
    app_path: Path,
    idf_target: str | None = None,
    *,
    container: bool = False,
    prefer_existing_default: bool = False,
) -> str | None:
    """Resolve the ESP-IDF build directory, honoring overrides and per-target defaults."""
    if build_dir_name := os.environ.get("ESPECTRE_IDF_BUILD_DIR"):
        return build_dir_name

    configured_target = idf_target or resolve_configured_idf_target(app_path)
    if not configured_target:
        return None

    target_build_dir_name = f"build-{configured_target}{'-docker' if container else ''}"
    if not prefer_existing_default:
        return target_build_dir_name

    legacy_build_dir = app_path / "build"
    target_build_dir = app_path / target_build_dir_name
    if target_build_dir.exists() or not legacy_build_dir.exists():
        return target_build_dir_name
    return None


def resolve_flash_idf_selection(
    frontend: str,
    app_path: Path,
    chip: str,
) -> tuple[str, str | None]:
    """Return the requested target and its existing build directory."""
    env_build_dir = os.environ.get("ESPECTRE_IDF_BUILD_DIR")
    try:
        _, idf_target = resolve_idf_target(frontend, chip)
    except ValueError as exc:
        print(f"{Fore.RED}❌ {exc}{Style.RESET_ALL}")
        raise SystemExit(1) from exc
    if env_build_dir:
        return idf_target, env_build_dir
    return idf_target, f"build-flash-{idf_target}"


def prebuilt_idf_flash_metadata_path(app_path: Path, build_dir_name: str | None) -> Path | None:
    """Return the generated ESP-IDF flash metadata for a complete build."""
    if not build_dir_name:
        return None
    metadata_path = app_path / build_dir_name / "flasher_args.json"
    return metadata_path if metadata_path.is_file() else None


def flash_prebuilt_idf_build(
    build_dir: Path,
    port: str,
    idf_target: str,
    *,
    chip: str,
    erase: bool,
    defer_boot: bool = False,
) -> None:
    """Flash one generated ESP-IDF build through the shared esptool owner."""
    run_esptool_flash_build(
        build_dir,
        chip=chip,
        idf_target=idf_target,
        port=port,
        erase=erase,
        defer_boot=defer_boot,
    )


def flash_factory_image(
    factory_image: Path,
    port: str,
    idf_target: str,
    *,
    chip: str,
    erase: bool,
) -> None:
    """Flash one merged factory image through the shared esptool owner."""
    run_esptool_flash_factory_image(
        factory_image,
        chip=chip,
        idf_target=idf_target,
        port=port,
        erase=erase,
    )


def is_windows_host() -> bool:
    """Return True when the current host is Windows."""
    return os.name == "nt"


def format_idf_host_label() -> str:
    """Return a compact host label for user-facing output."""
    return "Windows" if is_windows_host() else "macOS/Linux"


def is_idf_environment_active() -> bool:
    """Best-effort check for an already prepared ESP-IDF shell."""
    return bool(shutil.which("idf.py") and os.environ.get("IDF_PATH") and os.environ.get("IDF_PYTHON_ENV_PATH"))


def iter_idf_install_candidates(version: str = IDF_VERSION) -> list[tuple[str, Path]]:
    """Return likely ESP-IDF installation directories for the current host."""
    candidates: list[tuple[str, Path]] = []
    seen: set[Path] = set()

    env_idf_path = os.environ.get("IDF_PATH")
    if env_idf_path:
        candidates.append(("IDF_PATH", Path(env_idf_path).expanduser()))

    home = Path(os.environ.get("USERPROFILE") or Path.home()) if is_windows_host() else Path.home()
    candidates.append(("standard ESP-IDF install", home / "esp" / "esp-idf"))
    if is_windows_host():
        candidates.append(("standard ESP-IDF install", home / "esp" / f"v{version.rsplit('.', 1)[0]}" / "esp-idf"))

    unique_candidates: list[tuple[str, Path]] = []
    for source, candidate in candidates:
        try:
            normalized = candidate.expanduser().resolve(strict=False)
        except OSError:
            normalized = candidate.expanduser()
        if normalized in seen:
            continue
        seen.add(normalized)
        unique_candidates.append((source, candidate.expanduser()))
    return unique_candidates


def resolve_idf_export_script_for_install(install_dir: Path) -> tuple[Path, str] | None:
    """Find a usable export script inside an ESP-IDF installation directory."""
    if is_windows_host():
        candidates = [
            (install_dir / "export.bat", "bat"),
            (install_dir / "export.ps1", "ps1"),
        ]
    else:
        candidates = [(install_dir / "export.sh", "sh")]

    for script_path, script_kind in candidates:
        if script_path.is_file():
            return script_path, script_kind
    return None


def get_esphome_idf_tools_path() -> Path | None:
    """Return ESPHome's native ESP-IDF cache path when ESPHome is available."""
    try:
        from esphome.espidf.framework import get_idf_tools_path
    except ImportError:
        return None

    try:
        return Path(get_idf_tools_path())
    except (OSError, RuntimeError, ValueError):
        return None


def build_esphome_idf_process_environment(
    framework_path: Path, python_env_path: Path
) -> dict[str, str]:
    """Build the subprocess environment for an ESPHome-managed ESP-IDF install."""
    from esphome.core import CORE
    from esphome.espidf.framework import get_framework_env

    previous_build_path = CORE.build_path
    CORE.build_path = REPO_ROOT
    try:
        return get_framework_env(framework_path, python_env_path, env=os.environ.copy())
    finally:
        CORE.build_path = previous_build_path


def repair_esphome_managed_idf_install(version: str = IDF_VERSION) -> tuple[Path, Path]:
    """Complete an interrupted ESPHome-managed ESP-IDF installation."""
    from esphome.espidf.framework import check_esp_idf_install

    framework_path, python_env_path = check_esp_idf_install(version)
    return Path(framework_path), Path(python_env_path)


def resolve_esphome_managed_idf_environment(version: str = IDF_VERSION) -> ResolvedIdfEnvironment | None:
    """Resolve the pinned native ESP-IDF toolchain already managed by ESPHome."""
    tools_path = get_esphome_idf_tools_path()
    if tools_path is None:
        return None

    framework_path = tools_path / "frameworks" / version
    python_env_path = tools_path / "penvs" / version
    idf_py = framework_path / "tools" / "idf.py"
    python_executable = python_env_path / ("Scripts/python.exe" if is_windows_host() else "bin/python")
    if not idf_py.is_file():
        return None

    environment_complete = python_executable.is_file() and (
        python_env_path / ESPHOME_IDF_STAMP_FILE
    ).is_file()
    if not environment_complete:
        try:
            framework_path, python_env_path = repair_esphome_managed_idf_install(version)
        except (ImportError, OSError, RuntimeError, ValueError):
            return None
        idf_py = framework_path / "tools" / "idf.py"
        python_executable = python_env_path / (
            "Scripts/python.exe" if is_windows_host() else "bin/python"
        )
        if not idf_py.is_file() or not python_executable.is_file():
            return None

    try:
        process_env = build_esphome_idf_process_environment(framework_path, python_env_path)
    except (ImportError, OSError, RuntimeError, ValueError):
        return None

    return ResolvedIdfEnvironment(
        mode="esphome",
        source="ESPHome-managed native toolchain",
        install_dir=framework_path,
        idf_path_entry=str(idf_py),
        python_executable=python_executable,
        process_env=process_env,
    )


def _iter_idf_environments(version: str) -> Iterator[ResolvedIdfEnvironment]:
    """Try local toolchains in priority order, deferring ESPHome setup until needed."""
    if is_idf_environment_active():
        yield ResolvedIdfEnvironment(
            mode="active",
            source="active ESP-IDF shell",
            install_dir=Path(os.environ["IDF_PATH"]).expanduser(),
        )

    for source, install_dir in iter_idf_install_candidates(version):
        export_script = resolve_idf_export_script_for_install(install_dir)
        if export_script is None:
            continue
        script_path, script_kind = export_script
        yield ResolvedIdfEnvironment(
            mode="export",
            source=source,
            install_dir=install_dir,
            export_script=script_path,
            export_kind=script_kind,
        )

    if esphome_env := resolve_esphome_managed_idf_environment(version):
        yield esphome_env

    # A different ESP-IDF release can shadow the required one on PATH.
    for directory in dict.fromkeys(os.get_exec_path()):
        idf_on_path = shutil.which("idf.py", path=directory)
        if not idf_on_path:
            continue
        yield ResolvedIdfEnvironment(
            mode="path", source="PATH", idf_path_entry=idf_on_path,
            install_dir=Path(idf_on_path).resolve().parent.parent,
        )


def resolve_idf_environment(version: str = IDF_VERSION, exact_version: bool = False) -> ResolvedIdfEnvironment:
    """Resolve how the CLI should launch idf.py on this host."""
    for candidate in _iter_idf_environments(version):
        if exact_version:
            try:
                if candidate.release_version() != version:
                    continue
            except (OSError, RuntimeError, UnicodeError):
                continue
        return candidate

    raise FileNotFoundError("idf.py")


def describe_idf_environment(env: ResolvedIdfEnvironment) -> str:
    """Return a user-facing description of the resolved ESP-IDF environment."""
    if env.mode == "active":
        return f"using active shell environment at {env.install_dir}"
    if env.mode == "export":
        return f"auto-loading {env.source} at {env.install_dir}"
    if env.mode == "esphome":
        return f"using {env.source} at {env.install_dir}"
    return f"using idf.py from PATH at {env.idf_path_entry}"


def ccache_binary(path: str | None = None) -> str | None:
    """Return the ccache executable when it is available on PATH."""
    if path is None:
        return shutil.which("ccache")
    return shutil.which("ccache", path=path)


def apply_local_ccache(env: dict[str, str]) -> bool:
    """Enable ESP-IDF ccache when the binary exists and the caller did not set a policy."""
    current = env.get("IDF_CCACHE_ENABLE")
    if current is not None and current != "":
        return current not in {"0", "false", "False", "no", "No"}
    if ccache_binary(env.get("PATH")) is None:
        return False
    env["IDF_CCACHE_ENABLE"] = "1"
    return True


def idf_subprocess_env(env: ResolvedIdfEnvironment) -> dict[str, str] | None:
    """Return an explicit subprocess environment when local ccache must be injected."""
    if env.process_env is not None:
        process_env = dict(env.process_env)
        apply_local_ccache(process_env)
        return process_env
    if os.environ.get("IDF_CCACHE_ENABLE"):
        return None
    if ccache_binary() is None:
        return None
    process_env = os.environ.copy()
    process_env["IDF_CCACHE_ENABLE"] = "1"
    return process_env


def run_idf_subprocess(
    command: list[str],
    env: ResolvedIdfEnvironment,
    *,
    cwd: Path | None = None,
    check: bool = True,
) -> None:
    """Run one toolchain command, enabling local ccache when available."""
    extra: dict[str, object] = {}
    if cwd is not None:
        extra["cwd"] = cwd
    process_env = idf_subprocess_env(env)
    if process_env is not None:
        extra["env"] = process_env
    subprocess.run(command, check=check, **extra)


def resolve_idf_build_backend(
    requested_backend: str = "auto",
    pull_policy: str = "ask",
    version: str = IDF_VERSION,
    image: str = IDF_DOCKER_IMAGE,
    *,
    match_version_in_auto: bool = False,
) -> ResolvedIdfBuildBackend:
    """Select the common local-first or pinned-Docker ESP-IDF backend."""
    if requested_backend not in {"auto", "local", "docker"}:
        raise ValueError(f"Unsupported ESP-IDF build backend: {requested_backend}")

    if requested_backend != "docker":
        try:
            return ResolvedIdfBuildBackend(
                mode="local",
                idf_environment=resolve_idf_environment(version, match_version_in_auto and requested_backend == "auto"),
            )
        except FileNotFoundError:
            if requested_backend == "local":
                raise

    return ResolvedIdfBuildBackend(
        mode="docker",
        docker=ensure_docker_backend(pull_policy, image=image),
    )


def print_idf_recovery_instructions() -> None:
    """Print concise, platform-aware recovery guidance."""
    print(f"{Fore.YELLOW}Try one of these setup paths, then rerun {cli_command('doctor')}.{Style.RESET_ALL}")
    print(f"  1. {cli_command('esphome', 'build', '--chip', 'c3')}")
    if is_windows_host():
        print('  2. . "$env:USERPROFILE\\esp\\esp-idf\\export.ps1"')
        print(f"     {cli_command('doctor')}")
    else:
        print("  2. source ~/esp/esp-idf/export.sh")
        print(f"     {cli_command('doctor')}")


def quote_powershell_literal(value: str) -> str:
    """Quote a string as a PowerShell single-quoted literal."""
    return "'" + value.replace("'", "''") + "'"


def prepare_idf_subprocess_command(
    command: list[str], env: ResolvedIdfEnvironment
) -> tuple[list[str], Path | None]:
    """Prepare the subprocess command for the resolved ESP-IDF environment."""
    if env.mode == "esphome":
        assert env.python_executable is not None
        assert env.idf_path_entry is not None
        return [str(env.python_executable), env.idf_path_entry, *command[1:]], None
    if env.mode != "export":
        return command, None

    assert env.export_script is not None
    assert env.export_kind is not None

    if env.export_kind == "sh":
        shell = shutil.which("bash") or shutil.which("zsh") or "/bin/sh"
        shell_command = f". {shlex.quote(str(env.export_script))} >/dev/null && {shlex.join(command)}"
        return [shell, "-lc", shell_command], env.export_script

    if env.export_kind == "bat":
        shell = os.environ.get("COMSPEC") or shutil.which("cmd") or "cmd.exe"
        shell_command = f'call "{env.export_script}" >NUL && {subprocess.list2cmdline(command)}'
        return [shell, "/d", "/c", shell_command], env.export_script

    shell = shutil.which("powershell") or shutil.which("pwsh")
    if not shell:
        raise FileNotFoundError("powershell")
    quoted_command = " ".join(quote_powershell_literal(part) for part in command)
    shell_command = f"& {{ . {quote_powershell_literal(str(env.export_script))}; & {quoted_command} }}"
    return [shell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", shell_command], env.export_script


def run_in_idf_environment(
    command: list[str],
    env: ResolvedIdfEnvironment,
    *,
    cwd: Path,
) -> None:
    """Run an arbitrary toolchain command in one resolved ESP-IDF environment."""
    if env.mode == "export" or (command and command[0] == "idf.py"):
        subprocess_command, _ = prepare_idf_subprocess_command(command, env)
    else:
        subprocess_command = command
    run_idf_subprocess(subprocess_command, env, cwd=cwd)


def prepare_idf_subprocess_command_sequence(
    commands: list[list[str]], env: ResolvedIdfEnvironment
) -> tuple[list[str], Path | None]:
    """Prepare a single subprocess command that runs multiple idf.py commands."""
    if not commands:
        raise ValueError("at least one idf.py command is required")
    if len(commands) == 1 or env.mode != "export":
        return prepare_idf_subprocess_command(commands[0], env)

    assert env.export_script is not None
    assert env.export_kind is not None

    if env.export_kind == "sh":
        shell = shutil.which("bash") or shutil.which("zsh") or "/bin/sh"
        joined_commands = " && ".join(shlex.join(command) for command in commands)
        shell_command = f". {shlex.quote(str(env.export_script))} >/dev/null && {joined_commands}"
        return [shell, "-lc", shell_command], env.export_script

    if env.export_kind == "bat":
        shell = os.environ.get("COMSPEC") or shutil.which("cmd") or "cmd.exe"
        joined_commands = " && ".join(subprocess.list2cmdline(command) for command in commands)
        shell_command = f'call "{env.export_script}" >NUL && {joined_commands}'
        return [shell, "/d", "/c", shell_command], env.export_script

    shell = shutil.which("powershell") or shutil.which("pwsh")
    if not shell:
        raise FileNotFoundError("powershell")
    joined_commands = " ; ".join(
        "& " + " ".join(quote_powershell_literal(part) for part in command) for command in commands
    )
    shell_command = f"& {{ . {quote_powershell_literal(str(env.export_script))}; {joined_commands} }}"
    return [shell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", shell_command], env.export_script


def run_idf_doctor(_args) -> int:
    """Validate the local ESP-IDF environment used by the repository CLI."""
    print(f"{Fore.CYAN}Host:     {format_idf_host_label()}{Style.RESET_ALL}")
    try:
        env = resolve_idf_environment()
    except FileNotFoundError:
        print(f"{Fore.RED}❌ No usable ESP-IDF installation was auto-detected.{Style.RESET_ALL}")
        print_idf_recovery_instructions()
        raise SystemExit(1)

    print(f"{Fore.CYAN}ESP-IDF:  {describe_idf_environment(env)}{Style.RESET_ALL}")
    command = ["idf.py", "--version"]
    subprocess_command, export_script = prepare_idf_subprocess_command(command, env)
    if export_script is not None:
        print(f"{Fore.CYAN}Export:   {export_script}{Style.RESET_ALL}")
    print(f"{Fore.CYAN}Command:  {' '.join(command)}{Style.RESET_ALL}")
    process_env = idf_subprocess_env(env)
    if (process_env or os.environ).get("IDF_CCACHE_ENABLE") == "1":
        print(f"{Fore.CYAN}Compiler cache: ccache{Style.RESET_ALL}")
    try:
        run_idf_subprocess(subprocess_command, env)
    except FileNotFoundError:
        print(f"{Fore.RED}❌ The resolved ESP-IDF launcher could not be started.{Style.RESET_ALL}")
        print_idf_recovery_instructions()
        raise SystemExit(1)
    except subprocess.CalledProcessError as e:
        print(f"{Fore.RED}❌ ESP-IDF validation failed with exit code {e.returncode}.{Style.RESET_ALL}")
        print_idf_recovery_instructions()
        raise SystemExit(e.returncode)
    print(f"{Fore.GREEN}✅ ESP-IDF is ready for repository build commands.{Style.RESET_ALL}")
    return 0


def _read_matter_codes(connection: serial.Serial, deadline: float) -> tuple[str, str] | None:
    """Collect a complete QR and manual code from one boot."""
    qr_payload = manual_code = None
    partial_line = b""
    while (remaining := deadline - time.monotonic()) > 0:
        timeout = min(1.0, remaining)
        if connection.timeout != timeout:
            connection.timeout = timeout
        chunk = connection.read(max(1, min(connection.in_waiting, 4096)))
        if not chunk:
            continue
        *lines, partial_line = (partial_line + chunk).split(b"\n")
        # Only complete console lines carry codes. Bound unrelated boot output.
        partial_line = partial_line[-4096:]
        for line in lines:
            if qr_match := MATTER_QR_PATTERN.search(line):
                qr_payload = qr_match.group(1).decode("ascii")
            if manual_match := MATTER_MANUAL_CODE_PATTERN.search(line):
                manual_code = manual_match.group(1).decode("ascii")
        if qr_payload and manual_code:
            return qr_payload, manual_code
    return None


def _reset_matter_usb(connection: serial.Serial) -> None:
    """Pulse RTS on the open USB Serial/JTAG port so startup logs reach the reader."""
    from esptool.reset import HardReset

    connection.dtr = False
    HardReset(connection, uses_usb=True).reset()


def read_matter_onboarding(
    port: str,
    timeout_seconds: float = 20.0,
    *,
    chip: str | None = None,
    json_output: bool = False,
    reset: bool = True,
    boot_from_stub: bool = False,
) -> bool:
    """Read and print a Matter device's persisted onboarding codes."""
    try:
        import serial
    except ImportError:
        print(f"{Fore.RED}❌ pyserial is required to read the Matter QR code.{Style.RESET_ALL}")
        return False

    action = "starting and waiting on" if reset else "reading current boot from"
    print(f"{Fore.CYAN}Matter QR: {action} {port}...{Style.RESET_ALL}")

    # A deferred flash must start the app on the open port, just like a USB QR request.
    reset_on_open = boot_from_stub or (
        reset and chip is not None and serial_console_mode(None, port) == "usb_serial_jtag"
    )
    if reset and not reset_on_open:
        if chip is None:
            print(f"{Fore.RED}❌ --chip is required when resetting a Matter device.{Style.RESET_ALL}")
            return False
        run_firmware(
            chip=chip,
            idf_target=IDF_TARGET_BY_CHIP[chip],
            port=port,
        )

    deadline = time.monotonic() + timeout_seconds
    connection = None
    try:
        port = resolve_serial_port(
            port,
            chip=chip,
            frontend="matter",
            purpose="onboarding",
            wait_timeout_s=deadline - time.monotonic(),
        )
        connection = serial.Serial(None if reset_on_open else port, baudrate=115200, timeout=1.0)
        if reset_on_open:
            # Keep both lines released on open so the only reset is the explicit RTS pulse.
            connection.dtr = False
            connection.rts = False
            connection.port = port
            connection.open()
            connection.reset_input_buffer()
            _reset_matter_usb(connection)
        codes = _read_matter_codes(connection, deadline)
        if codes:
            qr_payload, manual_code = codes
            if json_output:
                print(
                    json.dumps(
                        {
                            "chip": chip,
                            "event": "matter_onboarding",
                            "frontend": "matter",
                            "manual_code": manual_code,
                            "port": port,
                            "qr_payload": qr_payload,
                        },
                        sort_keys=True,
                    )
                )
            else:
                print(f"{Fore.GREEN}✅ Matter onboarding data{Style.RESET_ALL}")
                print(f"  QR payload:  {qr_payload}")
                print(f"  Manual code: {manual_code}")
            return True
    except (OSError, serial.SerialException) as exc:
        print(f"{Fore.RED}❌ Cannot read Matter onboarding data: {exc}{Style.RESET_ALL}")
    finally:
        if connection is not None:
            connection.close()

    retry_args = ["matter", "qr", "--port", port]
    if chip is not None:
        retry_args.extend(["--chip", chip])
    print(
        f"{Fore.YELLOW}Matter onboarding data was not received. Reset the board and retry with "
        f"{cli_command(*retry_args)}.{Style.RESET_ALL}"
    )
    return False


def read_matter_onboarding_for_command(port: str, args, *, boot_from_stub: bool = False) -> bool:
    """Read onboarding data using the command's optional JSON contract."""
    timeout_seconds = float(getattr(args, "timeout", 20.0))
    return read_matter_onboarding(
        port,
        timeout_seconds=timeout_seconds,
        chip=getattr(args, "chip", None),
        json_output=bool(getattr(args, "json", False)),
        reset=boot_from_stub or (args.idf_command == "qr" and not args.no_reset),
        boot_from_stub=boot_from_stub,
    )


def print_idf_build_metadata(
    frontend: str,
    chip: str,
    app_path: Path,
    build_dir_name: str,
) -> None:
    """Print final JSON metadata for a successful ESP-IDF build."""
    print_build_artifact_metadata(
        frontend=frontend,
        chip=chip,
        artifact=app_path / build_dir_name / IDF_APP_BIN_NAMES[frontend],
    )


def publish_idf_build(app_path: Path, build_dir_name: str, idf_target: str) -> None:
    """Publish the last successful build for backend-independent flashing."""
    try:
        publish_idf_flash_artifacts(
            app_path / build_dir_name,
            app_path / f"build-flash-{idf_target}",
        )
    except (OSError, ValueError) as exc:
        print(f"{Fore.RED}❌ Cannot publish flash artifacts: {exc}{Style.RESET_ALL}")
        raise SystemExit(1) from exc


def run_idf_command(frontend: str, args) -> None:
    """Run an IDF workflow for the given frontend."""
    chip = getattr(args, "chip", None)
    try:
        if args.idf_command == "build":
            app_dir, idf_target = resolve_idf_target(frontend, chip)
        else:
            app_dir = IDF_FRONTENDS[frontend]["app_dir"]
            idf_target = None
    except ValueError as e:
        print(f"{Fore.RED}❌ {e}{Style.RESET_ALL}")
        raise SystemExit(1)

    print(f"{Fore.CYAN}Frontend: {frontend}{Style.RESET_ALL}")
    print(f"{Fore.CYAN}App dir:   {app_dir}{Style.RESET_ALL}")

    app_path = Path(app_dir)
    build_dir_name = None
    if args.idf_command == "qr":
        port = get_serial_port(
            args.port,
            chip=getattr(args, "chip", None),
            frontend=frontend,
            purpose="onboarding",
        )
        if not read_matter_onboarding_for_command(port, args):
            raise SystemExit(1)
        return
    idf_env = None
    docker = None
    build_backend = "local"
    if args.idf_command == "build":
        requested_backend = getattr(args, "backend", "auto")
        try:
            resolved_backend = resolve_idf_build_backend(
                requested_backend,
                getattr(args, "pull", "ask"),
            )
        except FileNotFoundError:
            print(f"{Fore.RED}❌ No usable local ESP-IDF installation was auto-detected.{Style.RESET_ALL}")
            print_idf_recovery_instructions()
            raise SystemExit(1)
        except DockerBackendError as exc:
            print(f"{Fore.RED}❌ {exc}{Style.RESET_ALL}")
            raise SystemExit(1)
        build_backend = resolved_backend.mode
        idf_env = resolved_backend.idf_environment
        docker = resolved_backend.docker
        if build_backend == "docker":
            print(f"{Fore.CYAN}Build env: Docker with the pinned ESP-IDF image{Style.RESET_ALL}")
        build_dir_name = resolve_idf_build_dir_name(
            app_path,
            idf_target,
            container=build_backend == "docker",
        )
    if args.idf_command == "build":
        if getattr(args, "clean_all", False):
            clean_all_idf_build_artifacts(app_path)
        elif getattr(args, "clean", False):
            clean_idf_build_artifacts(app_path, build_dir_name)

    sdkconfig_defaults = ""
    commands = []
    if args.idf_command == "build":
        sdkconfig_defaults = resolve_sdkconfig_defaults(app_path, idf_target)
        base_command = build_idf_base_command(build_dir_name)
        sdk_root = os.environ.get("ESPECTRE_SDK_ROOT", "")
        if sdk_root:
            sdk_path = Path(sdk_root).expanduser().resolve()
            sdk_root = (
                container_sdk_root(sdk_path, REPO_ROOT)
                if build_backend == "docker"
                else str(sdk_path)
            )
        cmake_args = [
            f"-DSDKCONFIG_DEFAULTS={sdkconfig_defaults}",
            f"-DIDF_TARGET={idf_target}",
            # An empty entry also invalidates a previously selected external SDK.
            f"-DESPECTRE_SDK_ROOT={sdk_root}",
        ]
        if custom_sdkconfig := os.environ.get("ESPECTRE_IDF_SDKCONFIG"):
            cmake_args.append(f"-DSDKCONFIG={Path(custom_sdkconfig).resolve()}")
        else:
            generated_sdkconfig = Path(build_dir_name or "build") / "sdkconfig"
            cmake_args.append(f"-DSDKCONFIG={generated_sdkconfig}")
        if frontend == "native":
            ota_channel = getattr(args, "ota_channel", None)
            if ota_channel:
                cmake_args.append(f"-DNATIVE_OTA_CHANNEL={ota_channel}")
                print(f"{Fore.CYAN}OTA channel: {ota_channel}{Style.RESET_ALL}")
        commands = [[*base_command, *cmake_args, "build"]]
    elif args.idf_command == "flash":
        flash_chip = args.chip
        port = resolve_serial_port(
            args.port,
            chip=flash_chip,
            frontend=frontend,
            purpose="flash",
        )
        erase_requested = bool(getattr(args, "erase", False))
        idf_target, build_dir_name = resolve_flash_idf_selection(
            frontend,
            app_path,
            flash_chip,
        )
        print(f"{Fore.CYAN}Target:   {idf_target}{Style.RESET_ALL}")
        if build_dir_name is None or prebuilt_idf_flash_metadata_path(app_path, build_dir_name) is None:
            build_label = build_dir_name or f"build-{idf_target}"
            print(f"{Fore.RED}❌ No complete {idf_target} image in {build_label}.{Style.RESET_ALL}")
            print(
                f"  Build it first with: "
                f"{Fore.GREEN}{cli_command(frontend, 'build', '--chip', flash_chip)}{Style.RESET_ALL}"
            )
            raise SystemExit(1)
        print(f"{Fore.CYAN}Flashing existing {idf_target} image from {build_dir_name}.{Style.RESET_ALL}")
        # Decide once before flashing, while the USB transport can still be identified.
        defer_boot = frontend == "matter" and serial_console_mode(None, port) == "usb_serial_jtag"
        try:
            flash_prebuilt_idf_build(
                app_path / build_dir_name,
                port,
                idf_target,
                chip=flash_chip,
                erase=erase_requested,
                defer_boot=defer_boot,
            )
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            print(f"{Fore.RED}❌ Error flashing firmware: {exc}{Style.RESET_ALL}")
            raise SystemExit(getattr(exc, "returncode", 1)) from exc
        if frontend == "matter" and not read_matter_onboarding_for_command(
            port,
            args,
            boot_from_stub=defer_boot,
        ):
            raise SystemExit(1)
        return

    if args.idf_command == "build" and build_backend == "docker":
        for command in commands:
            print(f"{Fore.CYAN}Command: {' '.join(command)}{Style.RESET_ALL}")
        try:
            run_idf_container(
                frontend=frontend,
                app_path=app_path,
                commands=commands,
                repo_root=REPO_ROOT,
                sdkconfig_defaults=sdkconfig_defaults,
                pull_policy=getattr(args, "pull", "ask"),
                docker=docker,
            )
        except DockerBackendError as exc:
            print(f"{Fore.RED}❌ {exc}{Style.RESET_ALL}")
            raise SystemExit(1)
        assert build_dir_name is not None and idf_target is not None
        publish_idf_build(app_path, build_dir_name, idf_target)
        if bool(getattr(args, "json", False)):
            assert chip is not None and build_dir_name is not None
            print_idf_build_metadata(frontend, chip, app_path, build_dir_name)
        return

    try:
        env = idf_env or resolve_idf_environment()
    except FileNotFoundError:
        print(f"{Fore.RED}❌ No usable local ESP-IDF installation was auto-detected.{Style.RESET_ALL}")
        print_idf_recovery_instructions()
        raise SystemExit(1)

    print(f"{Fore.CYAN}ESP-IDF: {describe_idf_environment(env)}{Style.RESET_ALL}")
    process_env = idf_subprocess_env(env)
    if (process_env or os.environ).get("IDF_CCACHE_ENABLE") == "1":
        print(f"{Fore.CYAN}Compiler cache: ccache{Style.RESET_ALL}")
    try:
        if env.mode == "export" and len(commands) > 1:
            for command in commands:
                print(f"{Fore.CYAN}Command: {' '.join(command)}{Style.RESET_ALL}")
            subprocess_command, export_script = prepare_idf_subprocess_command_sequence(commands, env)
            assert export_script is not None
            print(f"{Fore.CYAN}Export:  {export_script}{Style.RESET_ALL}")
            run_idf_subprocess(subprocess_command, env, cwd=app_dir)
        else:
            fallback_notice_printed = False
            for command in commands:
                print(f"{Fore.CYAN}Command: {' '.join(command)}{Style.RESET_ALL}")
                subprocess_command, export_script = prepare_idf_subprocess_command(command, env)
                if export_script is not None and not fallback_notice_printed:
                    print(f"{Fore.CYAN}Export:  {export_script}{Style.RESET_ALL}")
                    fallback_notice_printed = True
                run_idf_subprocess(subprocess_command, env, cwd=app_dir)
    except FileNotFoundError:
        print(f"{Fore.RED}❌ The resolved ESP-IDF launcher could not be started.{Style.RESET_ALL}")
        print_idf_recovery_instructions()
        raise SystemExit(1)
    except subprocess.CalledProcessError as e:
        print(f"{Fore.RED}❌ idf.py command failed with exit code {e.returncode}{Style.RESET_ALL}")
        raise SystemExit(e.returncode)
    if args.idf_command == "build":
        assert build_dir_name is not None and idf_target is not None
        publish_idf_build(app_path, build_dir_name, idf_target)
    if args.idf_command == "build" and bool(getattr(args, "json", False)):
        assert chip is not None and build_dir_name is not None
        print_idf_build_metadata(frontend, chip, app_path, build_dir_name)

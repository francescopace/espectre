#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Verify registry contents and prepare an SDK consumer outside the checkout."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import struct
import subprocess
import sys
import tarfile
import time
from urllib.request import urlopen
import zipfile

import yaml

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from build_sdk_package import COMPONENT_NAME, SDK_EXAMPLES


REPO_ROOT = Path(__file__).resolve().parents[2]
LINK_CHECK_SOURCE = REPO_ROOT / ".github" / "sdk" / "optional_services_link_check.cpp"
SDK_SERVICE_PROFILES = ("frontend_support", "mqtt", "provisioning", "direct")
EXAMPLE_APP_BYTES = 2 * 1024 * 1024
MIN_FREE_APP_BYTES = 256 * 1024
# Compatibility builds beside the release toolchain pinned in espectre_cli.idf_container:
# the minimum version the SDK manifest accepts and the 6.x versions in CI.
IDF_COMPATIBILITY_IMAGES = {
    "5.5.3": "espressif/idf:v5.5.3@sha256:8ccd4d2ce413889c6c2bba57e986c670302094efb91c913c6091152e317a7805",
    "6.1": "espressif/idf:v6.1@sha256:81893c71bb5e570088901f21def8684c25cd2a9020281bd01b843a7655edb18c",
    "6.1.1": "espressif/idf:v6.1.1@sha256:2b4f966c37eaedc19542b0637a5f850b2eff9478d8e858192aa0073d92c2dc91",
}


def archive_files(data: bytes) -> dict[str, bytes]:
    """Read regular files, rejecting links, duplicate names, and escaping paths."""
    files = {}
    if zipfile.is_zipfile(io.BytesIO(data)):
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            for member in archive.infolist():
                path = PurePosixPath(member.filename)
                if path.is_absolute() or ".." in path.parts:
                    raise ValueError(f"Unsafe archive path: {member.filename}")
                if member.is_dir():
                    continue
                if (member.external_attr >> 16) & 0o170000 == 0o120000 or str(path) in files:
                    raise ValueError(f"Unsupported archive entry: {member.filename}")
                files[str(path)] = archive.read(member)
        return files
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"Unsafe archive path: {member.name}")
            if member.isdir():
                continue
            if not member.isfile() or str(path) in files:
                raise ValueError(f"Unsupported archive entry: {member.name}")
            files[str(path)] = archive.extractfile(member).read()
    return files


def hashes(files: dict[str, bytes], *, normalize_manifest: bool = False) -> dict[str, str]:
    result = {}
    for name, data in files.items():
        if normalize_manifest and PurePosixPath(name).name == "idf_component.yml":
            # Component Manager rewrites component and example manifests for upload.
            # Compare all values, preserving scalar types and list order, instead of layout.
            data = json.dumps(yaml.safe_load(data), sort_keys=True, allow_nan=False).encode("utf-8")
        result[name] = hashlib.sha256(data).hexdigest()
    return result


def require_same_files(actual: dict[str, str], expected: dict[str, str]) -> None:
    if actual != expected:
        changed = sorted(name for name in actual.keys() | expected.keys()
                         if actual.get(name) != expected.get(name))
        raise ValueError(f"Component contents differ: {', '.join(changed)}")


def load_package(path: Path) -> tuple[dict, dict[str, bytes]]:
    inventory = json.loads(path.read_text(encoding="utf-8"))
    if inventory["schema_version"] != 1 or inventory["component"] != COMPONENT_NAME:
        raise ValueError("Unexpected component inventory identity")
    archive = path.parent / inventory["archive"]
    if archive.parent.resolve() != path.parent.resolve():
        raise ValueError("Archive must be beside its inventory")
    data = archive.read_bytes()
    if hashlib.sha256(data).hexdigest() != inventory["sha256"]:
        raise ValueError("Component archive checksum mismatch")
    files = archive_files(data)
    require_same_files(hashes(files), inventory["files"])
    manifest = yaml.safe_load(files["idf_component.yml"])
    metadata = json.loads(files["sdk-metadata.json"])
    if (manifest["version"] != inventory["version"]
            or metadata != {"component": COMPONENT_NAME, "version": inventory["version"], "commit": inventory["commit"]}):
        raise ValueError("Component, metadata, and inventory identities differ")
    for name in SDK_EXAMPLES:
        example = yaml.safe_load(files[f"examples/{name}/main/idf_component.yml"])
        if example["dependencies"][COMPONENT_NAME]["version"] != inventory["version"]:
            raise ValueError(f"{name} requires a different SDK version")
    return inventory, files


def download(url: str) -> bytes:
    with urlopen(url, timeout=60) as response:
        return response.read()


def registry_files(registry: str, inventory: dict, expected_files: dict[str, bytes], wait_seconds: int,
                   allow_missing: bool = False) -> dict | None:
    # The client shares an HTTP cache across instances. Poll the live index so
    # a response fetched before publication cannot hide the version forever.
    os.environ["IDF_COMPONENT_CACHE_HTTP_REQUESTS"] = "0"
    from idf_component_tools.registry.client_errors import ComponentNotFound, VersionNotFound
    from idf_component_tools.registry.multi_storage_client import MultiStorageClient

    expected_hashes = hashes(expected_files, normalize_manifest=True)
    deadline = time.monotonic() + wait_seconds
    while True:
        client = MultiStorageClient(registry_url=registry)
        # MultiStorageClient otherwise treats an unreachable registry as an empty source.
        if client.registry_storage_client is None:
            raise RuntimeError(f"Registry storage is unavailable: {registry}")
        try:
            metadata = client.component(COMPONENT_NAME, f"=={inventory['version']}")
            files = archive_files(download(metadata["download_url"]))
            require_same_files(hashes(files, normalize_manifest=True), expected_hashes)
            print(f"Verified {COMPONENT_NAME} {inventory['version']} at {registry}", flush=True)
            return metadata
        except (ComponentNotFound, VersionNotFound):
            if time.monotonic() >= deadline:
                if allow_missing:
                    return None
                raise RuntimeError(f"Registry did not publish version {inventory['version']} in time") from None
            print("Waiting for registry processing...", flush=True)
            time.sleep(min(15, max(0, deadline - time.monotonic())))


def write_files(destination: Path, files: dict[str, bytes]) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


def example_files(files: dict[str, bytes], example_name: str) -> dict[str, bytes]:
    prefix = f"examples/{example_name}/"
    return {name.removeprefix(prefix): data for name, data in files.items() if name.startswith(prefix)}


def registry_example(registry: str, inventory: dict, files: dict[str, bytes],
                     wait_seconds: int, example_name: str) -> dict[str, bytes]:
    metadata = registry_files(registry, inventory, files, wait_seconds)
    example_url = next((item["url"] for item in metadata["examples"] if item["name"] == example_name), None)
    if not example_url:
        raise ValueError(f"Registry is missing the {example_name} example")
    example = archive_files(download(example_url))
    expected = example_files(files, example_name)
    require_same_files(hashes(example, normalize_manifest=True), hashes(expected, normalize_manifest=True))
    return example


def prepare(args: argparse.Namespace, inventory: dict, files: dict[str, bytes]) -> None:
    destination = args.destination.resolve()
    if destination.is_relative_to(REPO_ROOT):
        raise ValueError("The verification project must be outside the checkout")
    if destination.exists() and any(destination.iterdir()):
        raise ValueError(f"Verification destination must be empty: {destination}")
    project = destination / args.example
    expected_example = example_files(files, args.example)
    if args.registry_url and not args.package_example:
        if args.example_dir:
            downloaded_example = {str(path.relative_to(args.example_dir)): path.read_bytes()
                                  for path in args.example_dir.rglob("*") if path.is_file()}
            require_same_files(hashes(downloaded_example, normalize_manifest=True),
                               hashes(expected_example, normalize_manifest=True))
        else:
            downloaded_example = registry_example(args.registry_url, inventory, files, args.wait_seconds, args.example)
        write_files(project, downloaded_example)
    else:
        if not args.registry_url:
            write_files(destination / "francescopace__espectre", files)
        write_files(project, expected_example)

    manifest_path = project / "main" / "idf_component.yml"
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    dependency = manifest["dependencies"][COMPONENT_NAME]
    if args.registry_url:
        # The SDK manifest separately pins external dependencies to production.
        dependency["registry_url"] = args.registry_url
    else:
        dependency["override_path"] = "../../francescopace__espectre"
    manifest_path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    defaults = project / "sdkconfig.defaults"
    profiles = () if args.profile == "minimal" else (args.profile,)
    if args.profile == "all":
        profiles = SDK_SERVICE_PROFILES
    elif args.profile == "direct_mqtt_no_bundle":
        profiles = ("direct", "mqtt")
    if args.profile == "minimal":
        # Compile only the example's dependency closure, so unused bundled
        # stacks cannot hide unconditional SDK dependencies in this check.
        cmake = project / "CMakeLists.txt"
        cmake.write_text(cmake.read_text(encoding="utf-8").replace(
            'include($ENV{IDF_PATH}/tools/cmake/project.cmake)',
            'set(COMPONENTS main)\ninclude($ENV{IDF_PATH}/tools/cmake/project.cmake)',
        ), encoding="utf-8")
    if profiles:
        # Link every enabled service group without shipping the check in the example.
        shutil.copy2(LINK_CHECK_SOURCE, project / "main" / LINK_CHECK_SOURCE.name)
        main_cmake = project / "main" / "CMakeLists.txt"
        text = main_cmake.read_text(encoding="utf-8")
        if 'SRCS "app_main.cpp"' not in text:
            raise ValueError("Unexpected example main/CMakeLists.txt")
        text = text.replace('SRCS "app_main.cpp"', f'SRCS "app_main.cpp" "{LINK_CHECK_SOURCE.name}"', 1)
        text += 'target_link_options(${COMPONENT_LIB} INTERFACE "-Wl,-u,espectre_check_optional_services")\n'
        main_cmake.write_text(text, encoding="utf-8")
    with defaults.open("a", encoding="utf-8") as output:
        # Keep the sensing startup reachable to the linker in credential-free CI.
        output.write('\nCONFIG_ESPECTRE_EXAMPLE_WIFI_SSID="sdk-ci-placeholder"\n')
        for profile in profiles:
            output.write(f"CONFIG_ESPECTRE_SDK_ENABLE_{profile.upper()}=y\n")
        if args.profile == "direct_mqtt_no_bundle":
            output.write("CONFIG_MBEDTLS_CERTIFICATE_BUNDLE=n\n")
    print(f"Prepared {args.target}/{args.profile}: {project}")


def verify_install(project: Path, inventory: dict, files: dict[str, bytes], target: str) -> None:
    lock = yaml.safe_load((project / "dependencies.lock").read_text(encoding="utf-8"))
    dependency = lock["dependencies"][COMPONENT_NAME]
    if str(dependency["version"]) != inventory["version"]:
        raise ValueError("The resolver selected a different SDK version")
    if dependency["source"]["type"] != "service":
        raise ValueError("The SDK was not installed from the registry")
    installed = project / "managed_components" / "francescopace__espectre"
    actual = {str(path.relative_to(installed)): path.read_bytes()
              for path in installed.rglob("*") if path.is_file()
              and str(path.relative_to(installed)) not in {".component_hash", "CHECKSUMS.json"}}
    require_same_files(hashes(actual, normalize_manifest=True), hashes(files, normalize_manifest=True))
    if lock["target"] != target:
        raise ValueError("Unexpected installed target")
    print(f"Verified clean registry installation on {target}")


def verify_s2_log_v2(project: Path, config: dict) -> None:
    """A successful link alone cannot detect an early log crash on ESP32-S2."""
    if not config.get("LOG_VERSION_2"):
        raise ValueError("The ESP32-S2 SDK example must exercise Log V2")
    commands = json.loads((project / "build/compile_commands.json").read_text(encoding="utf-8"))
    patched = [Path(entry["file"]).as_posix() for entry in commands
               if "-DCONFIG_LOG_API_CONSTRAINED_ENV_SAFE=1" in entry["command"].split()]
    if not any(path.endswith("/components/log/src/log.c") for path in patched):
        raise ValueError("The ESP32-S2 Log V2 fix is missing from ESP-IDF log.c")
    if any("/components/log/" not in path for path in patched):
        raise ValueError("The ESP32-S2 Log V2 fix must stay private to the ESP-IDF log component")


def verify_app_partition(build_dir: Path, app_bin: str) -> None:
    """Measure the flashed app against the partition table generated by ESP-IDF."""
    table = (build_dir / "partition_table/partition-table.bin").read_bytes()
    # ESP-IDF gen_esp32part.py records end at the checksum or erased padding.
    entry = struct.Struct("<2sBBII20x")
    if len(table) % entry.size:
        raise ValueError("Truncated ESP-IDF partition table")
    apps = []
    for magic, kind, subtype, offset, size in entry.iter_unpack(table):
        if magic != b"\xaa\x50":
            break
        if kind == 0:
            apps.append((subtype, offset, size))
    if apps != [(0, 0x10000, EXAMPLE_APP_BYTES)]:
        raise ValueError(f"Expected one 2 MiB factory app at 0x10000, got {apps}")

    image = build_dir / app_bin
    if not image.is_file() or not (used := image.stat().st_size):
        raise ValueError(f"Missing or empty SDK example image: {image}")
    free = EXAMPLE_APP_BYTES - used
    print(f"{app_bin}: {used} of {EXAMPLE_APP_BYTES} bytes used, {free} bytes free")
    if free < MIN_FREE_APP_BYTES:
        raise ValueError(f"{app_bin}: {free} bytes free, at least {MIN_FREE_APP_BYTES} required")


def verify_build_configuration(project: Path) -> None:
    """Check the isolated example's effective configuration and resolved stacks."""
    config = json.loads((project / "build/config/sdkconfig.json").read_text(encoding="utf-8"))
    lock = yaml.safe_load((project / "dependencies.lock").read_text(encoding="utf-8"))
    idf_version = str(lock["dependencies"]["idf"]["version"])
    if config["IDF_TARGET"] == "esp32s2" and idf_version == "6.1.1":
        verify_s2_log_v2(project, config)
    for line in (project / "sdkconfig.defaults").read_text(encoding="utf-8").splitlines():
        if line.startswith(("CONFIG_ESPECTRE_SDK_ENABLE_", "CONFIG_MBEDTLS_CERTIFICATE_BUNDLE=")):
            option, value = line.removeprefix("CONFIG_").split("=", 1)
            if config.get(option, False) != (value == "y"):
                raise ValueError(f"SDK build did not apply requested option: {line}")
    expected = set()
    if config.get("ESPECTRE_SDK_ENABLE_MQTT") and int(idf_version.split(".", 1)[0]) >= 6:
        expected.add("espressif/mqtt")
    if config.get("ESPECTRE_SDK_ENABLE_DIRECT"):
        expected.add("espressif/mdns")
    actual = set(lock["dependencies"]) - {COMPONENT_NAME, "idf"}
    if actual != expected:
        raise ValueError(f"Unexpected SDK dependencies: expected {sorted(expected)}, got {sorted(actual)}")
    description = json.loads((project / "build/project_description.json").read_text(encoding="utf-8"))
    verify_app_partition(project / "build", description["app_bin"])
    if not any(config.get(f"ESPECTRE_SDK_ENABLE_{profile.upper()}") for profile in SDK_SERVICE_PROFILES):
        unused_stacks = set(description["build_components"]) & {
            "mqtt", "espressif__mqtt", "esp_http_server", "mdns", "espressif__mdns",
        }
        if unused_stacks:
            raise ValueError(f"Minimal SDK compiled unused stacks: {sorted(unused_stacks)}")
    for name in expected:
        source = lock["dependencies"][name]["source"]
        if (source["type"] != "service"
                or source["registry_url"].rstrip("/") != "https://components.espressif.com"):
            raise ValueError(f"SDK dependency did not resolve from production: {name}")
    print(f"Verified optional dependencies: {', '.join(sorted(actual)) or 'none'}")


def build(args: argparse.Namespace, inventory: dict, files: dict[str, bytes]) -> None:
    project = args.destination.resolve() / args.example
    if project.is_relative_to(REPO_ROOT):
        raise ValueError("The build must run outside the checkout")
    if args.docker:
        # Read only the toolchain pin; the checkout is never mounted in the container.
        sys.path.insert(0, str(REPO_ROOT / "src" / "python"))
        from espectre_cli.idf_container import IDF_DOCKER_IMAGE

        command = ["docker", "run", "--rm", "-v", f"{project.parent}:/consumer",
                   "-w", f"/consumer/{args.example}"]
        if args.registry_url:
            command.extend(["-e", "IDF_COMPONENT_CACHE_HTTP_REQUESTS=0"])
        image = IDF_COMPATIBILITY_IMAGES[args.idf_version] if args.idf_version else IDF_DOCKER_IMAGE
        command.extend([image, "idf.py", f"-DIDF_TARGET={args.target}", "build"])
    else:
        command = ["idf.py", f"-DIDF_TARGET={args.target}", "build"]
    if args.registry_url:
        # Separate runners can observe different registry index propagation times.
        # Retry only an unavailable SDK version, never a compiler or dependency error.
        deadline = time.monotonic() + args.wait_seconds
        missing_version = f"- no versions of {COMPONENT_NAME} match {inventory['version']}"
        while True:
            result = subprocess.run(command, cwd=project, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True,
                                    env={**os.environ, "IDF_COMPONENT_CACHE_HTTP_REQUESTS": "0"})
            print(result.stdout, end="", flush=True)
            if result.returncode == 0:
                break
            unresolved_versions = [line.strip() for line in result.stdout.splitlines()
                                   if line.strip().startswith("- no versions of ")]
            if ("ERROR: Version solving failed:" not in result.stdout
                    or unresolved_versions != [missing_version] or time.monotonic() >= deadline):
                result.check_returncode()
            print("Waiting for the SDK version to reach this build runner...", flush=True)
            time.sleep(min(15, max(0, deadline - time.monotonic())))
    else:
        subprocess.run(command, cwd=project, check=True)
    verify_build_configuration(project)
    if args.idf_version:
        lock = yaml.safe_load((project / "dependencies.lock").read_text(encoding="utf-8"))
        resolved = str(lock["dependencies"]["idf"]["version"])
        if resolved != args.idf_version and not resolved.startswith(f"{args.idf_version}."):
            raise ValueError(f"The build did not use ESP-IDF {args.idf_version}")
    if args.registry_url:
        verify_install(project, inventory, files, args.target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "extract", "fetch-example", "prepare", "build", "verify-install"))
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--expected-commit", help="Require the inventory to match this source commit.")
    parser.add_argument("--snapshot-channel", choices=("preview", "develop"),
                        help="Require a snapshot version bound to this channel and --expected-commit.")
    parser.add_argument("--registry-url")
    parser.add_argument("--wait-seconds", type=int, default=600)
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument("--destination", type=Path)
    parser.add_argument("--example", choices=SDK_EXAMPLES, default="wifi_motion_detection",
                        help="Select the SDK example to download, prepare, build, or verify.")
    parser.add_argument("--example-dir", type=Path,
                        help="Use the registry example already downloaded and verified by this workflow.")
    parser.add_argument("--package-example", action="store_true",
                        help="Prepare the example from the CI package; resolve the SDK during the build.")
    parser.add_argument("--target", choices=("esp32", "esp32s2", "esp32s3", "esp32c3", "esp32c5", "esp32c6"),
                        default="esp32c3")
    parser.add_argument("--profile", choices=("minimal", *SDK_SERVICE_PROFILES, "all", "direct_mqtt_no_bundle"),
                        default="minimal")
    parser.add_argument("--docker", action="store_true")
    parser.add_argument("--idf-version", choices=tuple(IDF_COMPATIBILITY_IMAGES),
                        help="Build with this ESP-IDF image instead of the release toolchain.")
    args = parser.parse_args()
    if args.idf_version and (args.command != "build" or not args.docker):
        parser.error("--idf-version requires build with --docker")
    if args.command == "fetch-example" and not args.registry_url:
        parser.error("fetch-example requires --registry-url")
    if args.example_dir and (args.command != "prepare" or not args.registry_url):
        parser.error("--example-dir requires prepare with --registry-url")
    if args.package_example and (args.command != "prepare" or args.example_dir):
        parser.error("--package-example requires prepare without --example-dir")
    inventory, files = load_package(args.inventory)
    if args.expected_commit and inventory["commit"] != args.expected_commit:
        raise ValueError("Component source commit does not match the validated CI run")
    if args.snapshot_channel:
        if not args.expected_commit:
            parser.error("--snapshot-channel requires --expected-commit")
        branch = {"preview": "main", "develop": "develop"}[args.snapshot_channel]
        suffix = f".{branch}"
        if not inventory["version"].endswith(suffix):
            raise ValueError("Component version does not match the snapshot channel")
    if args.command == "check":
        exists = False
        if args.registry_url:
            exists = registry_files(args.registry_url, inventory, files,
                                    args.wait_seconds, args.allow_missing) is not None
        if os.environ.get("GITHUB_OUTPUT"):
            with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
                output.write(f"exists={str(exists).lower()}\n")
        print(f"Verified archive: {inventory['archive']} ({len(files)} files)")
    elif args.destination is None:
        parser.error("--destination is required for this command")
    elif args.command == "fetch-example":
        if args.destination.exists() and any(args.destination.iterdir()):
            raise ValueError("Example destination must be empty")
        write_files(args.destination, registry_example(args.registry_url, inventory, files,
                                                      args.wait_seconds, args.example))
    elif args.command == "extract":
        if args.destination.exists() and any(args.destination.iterdir()):
            raise ValueError("Extraction destination must be empty")
        write_files(args.destination, files)
    elif args.command == "prepare":
        prepare(args, inventory, files)
    elif args.command == "build":
        build(args, inventory, files)
    else:
        verify_install(args.destination / args.example, inventory, files, args.target)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Promote verified Native applications to the opt-in Beta OTA catalog."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from urllib.parse import quote

from esptool.targets import CHIP_DEFS

from build_firmware_compliance_bundle import COMPLIANCE_SUFFIXES, build_bundle
from build_firmware_manifest import CHIP_METADATA, FRONTEND_CHIPS, build_artifact_url, build_manifest, published_asset_prefix
from detect_git_version import detect_git_version
from firmware_signing import (
    RSA_SECRET, manifest_claims, private_key_from_secret, sign_manifest, verify_manifest, verify_published_apps,
)

REPOSITORY = "francescopace/espectre"
TAG = "snapshot-beta"
CATALOG = "firmware-manifest-beta.json"
NATIVE = FRONTEND_CHIPS["native"]


def check_application(path: Path, chip: str, version: str) -> None:
    with path.open("rb") as stream:
        header = stream.read(288)
    if (len(header) != 288 or path.stat().st_size > 0x1E0000 or header[0] != 0xE9
            or int.from_bytes(header[12:14], "little") != CHIP_DEFS[chip].IMAGE_CHIP_ID
            or int.from_bytes(header[32:36], "little") != 0xABCD5432
            or not header[80:112].startswith(b"espectre-native\x00")
            or not header[48:80].startswith(version.encode("ascii") + b"\x00")):
        raise ValueError(f"Expected Native {chip} application {version} in {path.name}")


def assemble(inputs: Path, output: Path, version: str, sha: str) -> dict:
    """Check all six original OTA/factory pairs. Publish only OTA files and compliance."""
    expected = {f"firmware-native-{CHIP_METADATA[c]['label']}": c for c in NATIVE}
    if {p.name for p in inputs.iterdir()} != set(expected):
        raise ValueError("Expected one CI archive for every Native chip")
    if not re.fullmatch(r"[a-f0-9]{40}", sha) or not re.fullmatch(r"[0-9A-Za-z.+_-]{1,31}", version):
        raise ValueError("Invalid source revision or application version")
    output.mkdir()
    prefix = published_asset_prefix("beta", "native", version)
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        for directory, chip in expected.items():
            src = inputs / directory
            original = f"espectre-native-ci-{chip}"
            for suffix in (".bin", "-ota.bin", *("-ota" + end for end in COMPLIANCE_SUFFIXES)):
                file = src / (original + suffix)
                if file.is_symlink() or not file.is_file() or file.stat().st_size == 0:
                    raise ValueError(f"Missing Native CI file: {file.name}")
                shutil.copyfile(file, stage / (prefix + chip + suffix))
            check_application(stage / (prefix + chip + "-ota.bin"), chip, version)

        manifest = build_manifest(argparse.Namespace(
            firmware_dir=stage, output=stage / CATALOG, channel="beta", version=version,
            release_tag=TAG, commit=sha, url_prefix=None,
        ))
        verify_published_apps(manifest, stage)
        bundle = output / f"firmware-compliance-native-beta-{version}.zip"
        build_bundle(stage, bundle)
        native = manifest["frontends"]["native"]
        apps = [entry for entry in native["artifacts"] if entry["build_type"] == "ota"]
        if len(apps) != len(NATIVE) or {app["chip"] for app in apps} != NATIVE:
            raise ValueError("Incomplete Native Beta catalog")
        for app in apps:
            filename = app["filename"]
            shutil.copyfile(stage / filename, output / filename)
            app["compliance"] = [{"kind": "bundle", "filename": bundle.name,
                                  "url": build_artifact_url(bundle.name, TAG, None)}]
        manifest["frontends"] = {"native": {"label": native["label"], "artifacts": apps}}
        return manifest


def prepare(inputs: Path, output: Path, sha: str) -> None:
    manifest = assemble(inputs, output, detect_git_version(), sha)
    sign_manifest(manifest, private_key_from_secret(RSA_SECRET, "rsa3072"))
    verify_manifest(manifest, firmware_dir=output)
    (output / CATALOG).write_text(json.dumps(manifest, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Verified and signed Native Beta {manifest['version']} for {len(NATIVE)} targets.")


def gh(*args: str) -> str:
    return subprocess.check_output(["gh", *args], text=True)


def api(endpoint: str, *args: str) -> dict:
    return json.loads(gh("api", f"repos/{REPOSITORY}/{endpoint}", *args))


def require_current(sha: str) -> None:
    branch = os.environ["GITHUB_REF_NAME"]
    run = api("actions/runs/" + str(int(os.environ["SOURCE_RUN_ID"])))
    ref = api("branches/" + quote(branch, safe=""))
    if (os.environ["GITHUB_REPOSITORY"] != REPOSITORY or not re.fullmatch(r"release/[^/]+", branch)
            or not ref["protected"] or ref["commit"]["sha"] != sha
            or run["head_sha"] != sha or run["head_branch"] != branch
            or run["head_repository"]["full_name"] != REPOSITORY
            or run["event"] != "push" or run["path"] != ".github/workflows/ci.yml"
            or run["status"] != "completed" or run["conclusion"] != "success"
            or run["run_attempt"] != int(os.environ["SOURCE_ATTEMPT"])):
        raise ValueError("The protected branch or its successful CI run changed before promotion")


def lookup(endpoint: str) -> dict | None:
    try:
        return api(endpoint)
    except subprocess.CalledProcessError as error:
        if error.output and str(json.loads(error.output).get("status")) == "404":
            return None
        raise


def beta_release() -> dict | None:
    release = lookup(f"releases/tags/{TAG}")
    if release is None:
        return None
    if release["draft"] or not release["prerelease"] or release["tag_name"] != TAG:
        raise ValueError("Expected a published Beta prerelease")
    return release


def check_catalog(file: Path, *, source: str | None = None) -> dict:
    data = json.loads(file.read_text(encoding="utf-8"))
    verify_manifest(data, firmware_dir=file.parent if source else None)
    if (data["channel"] != "beta" or data["release_tag"] != TAG or set(data["frontends"]) != {"native"}
            or data["schema_version"] != 1 or (source and data["commit"] != source)):
        raise ValueError("Invalid Native Beta catalog identity")
    apps = data["frontends"]["native"]["artifacts"]
    if len(apps) != len(NATIVE) or {app["chip"] for app in apps} != NATIVE:
        raise ValueError("Incomplete Native Beta catalog")
    for app in apps:
        if app["build_type"] != "ota" or app["url"] != build_artifact_url(app["filename"], TAG, None):
            raise ValueError("Invalid Beta application URL or type")
    return data


def digest(file: Path) -> str:
    return "sha256:" + hashlib.sha256(file.read_bytes()).hexdigest()


def verified_assets(files: list[Path]) -> dict:
    assets = {asset["name"]: asset for asset in api(f"releases/tags/{TAG}")["assets"]}
    if any(assets.get(f.name, {}).get("digest") != digest(f) for f in files):
        raise ValueError("Incomplete or corrupt Beta upload")
    return assets


def rename(asset: dict, name: str) -> None:
    api(f"releases/assets/{asset['id']}", "--method", "PATCH", "-f", f"name={name}")


def rotate_catalog(release: dict, files: list[Path], catalog: Path, data: dict, sha: str) -> None:
    previous = catalog.parent.parent / "previous-beta.json"
    gh("release", "download", TAG, "--repo", REPOSITORY, "--pattern", CATALOG, "--output", str(previous))
    old = check_catalog(previous)
    if manifest_claims(data) == manifest_claims(old):
        # RSA-PSS signatures and generation times can differ on a retry after publication.
        verified_assets(files)
        return
    subprocess.run(["./check-ota-upgrade", data["version"], old["version"]], check=True)

    # Keep every versioned image available to devices still using the previous catalog.
    staged = previous.with_name(f"candidate-{digest(catalog)[7:]}.json")
    shutil.copyfile(catalog, staged)
    upload = [*files, staged]
    existing = {a["name"]: a["digest"] for a in release["assets"]}
    if any(existing[f.name] != digest(f) for f in upload if f.name in existing):
        raise ValueError("Beta asset name already belongs to different content")
    pending = [str(f) for f in upload if f.name not in existing]
    if pending:
        gh("release", "upload", TAG, "--repo", REPOSITORY, *pending)
    assets = verified_assets(upload)
    if assets[CATALOG]["digest"] != digest(previous):
        raise ValueError("Beta catalog changed during promotion")
    require_current(sha)

    # Rename only after the new catalog and all its assets have been verified.
    # Preserve the last signed catalog for recovery even if the runner stops.
    rename(assets[CATALOG], f"firmware-manifest-beta-{old['commit']}.json")
    try:
        rename(assets[staged.name], CATALOG)
    except Exception:
        rename(assets[CATALOG], CATALOG)
        raise


def publish(output: Path, sha: str) -> None:
    catalog = output / CATALOG
    data = check_catalog(catalog, source=sha)
    version = data["version"]
    subprocess.run(["./check-ota-upgrade", version, "unknown"], check=True)
    files = [output / app["filename"] for app in data["frontends"]["native"]["artifacts"]]
    files.append(output / f"firmware-compliance-native-beta-{version}.zip")
    require_current(sha)
    release = beta_release()
    if release is None:
        # gh ignores --target for an existing tag. Never adopt an unrelated tag.
        if lookup(f"git/ref/tags/{TAG}") is not None:
            raise ValueError("Beta tag already exists without a public prerelease")
        gh("release", "create", TAG, "--repo", REPOSITORY, "--prerelease", "--latest=false",
           "--title", "Native Beta", "--notes", "Opt-in Native OTA updates for all six ESP32 targets.",
           "--target", sha, *map(str, files), str(catalog))
    else:
        rotate_catalog(release, files, catalog, data, sha)
        require_current(sha)
        api(f"git/refs/tags/{TAG}", "--method", "PATCH", "-f", f"sha={sha}", "-F", "force=true")

    confirmed = output.parent / "published-beta.json"
    gh("release", "download", TAG, "--repo", REPOSITORY, "--pattern", CATALOG, "--output", str(confirmed))
    verified_assets(files)
    if (manifest_claims(check_catalog(confirmed)) != manifest_claims(data)
            or api(f"git/ref/tags/{TAG}")["object"]["sha"] != sha):
        raise ValueError("Published Beta catalog or tag does not match the signed source")
    print(f"Published Native Beta {version} from {sha}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "publish"))
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(Path("beta-input"), Path("beta-output"), os.environ["GITHUB_SHA"])
    else:
        publish(Path("beta-output"), os.environ["GITHUB_SHA"])

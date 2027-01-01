#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Verify the complete generated GitHub Pages tree before upload."""

from __future__ import annotations

import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlparse

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from detect_git_version import detect_git_version, parse_version_core
from generate_sdk_api import expected_header_paths
from web_changelog import render_changelog
from web_detectors import render_detectors
from web_html_security import validate_passive_api_fragment
from web_routes import SITEMAP_NAMESPACE, load_manifest, staged_sdk_channels


REPO_ROOT = Path(__file__).resolve().parents[2]
WEB_ROOT = REPO_ROOT / "docs" / "web"
EXPECTED_FRONTENDS = {"esphome", "matter", "native"}
EXPECTED_CHIPS_BY_FRONTEND = {
    "esphome": {"esp32", "esp32s2", "esp32s3", "esp32c3", "esp32c5", "esp32c6"},
    "matter": {"esp32", "esp32s3", "esp32c3", "esp32c5", "esp32c6"},
    "native": {"esp32", "esp32s2", "esp32s3", "esp32c3", "esp32c5", "esp32c6"},
}
ROUTE_MANIFEST = load_manifest()
SITE_HOST = urlparse(ROUTE_MANIFEST["siteOrigin"]).hostname or ""
SDK_CHANNEL_PATHS = {
    sdk_channel["sdkChannel"]: sdk_channel["path"]
    for sdk_channel in ROUTE_MANIFEST["sdkChannels"]
}
SPA_PAGE_ROUTE_RE = re.compile(r'<main\b[^>]*\bdata-page="([^"]+)"')


def expected_sitemap_paths() -> set[str]:
    return {
        *(route["staticPath"] for route in ROUTE_MANIFEST["routes"]),
        *(sdk_channel["path"] for sdk_channel in staged_sdk_channels(WEB_ROOT, ROUTE_MANIFEST)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify the generated ESPectre Pages tree.")
    parser.add_argument("--require-preview", action="store_true")
    parser.add_argument("--require-release", action="store_true")
    parser.add_argument("--require-develop", action="store_true")
    return parser.parse_args()


def require_file(relative_path: str) -> Path:
    path = (WEB_ROOT / relative_path).resolve()
    try:
        path.relative_to(WEB_ROOT.resolve())
    except ValueError as error:
        raise ValueError(f"Website path escapes the generated tree: {relative_path}") from error
    if not path.is_file():
        raise FileNotFoundError(f"Missing generated website file: {relative_path}")
    return path


def registered_spa_routes() -> list[str]:
    return [route["name"] for route in ROUTE_MANIFEST["routes"]]


class StaticPageMetadataParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.in_title = False
        self.title_parts: list[str] = []
        self.canonical = ""
        self.refresh = ""
        self.links: set[str] = set()
        self.meta: dict[str, str] = {}
        self.static_page = False
        self.main_content = False
        self.ids: set[str] = set()
        self.toc_targets: list[str] = []
        self.section_paths: set[str] = set()
        self.nav_kind = ''
        self.has_article_navigation = False
        self.article_tag = ''
        self.article_depth = 0
        self.h2_ids: set[str] = set()
        self.has_toc = False

    @property
    def title(self) -> str:
        return "".join(self.title_parts)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if tag == "a" and values.get("href"):
            self.links.add(values["href"])
        if tag == "meta" and values.get("http-equiv", "").lower() == "refresh":
            self.refresh = values.get("content") or ""
        if values.get('id'):
            self.ids.add(values['id'])
        if self.article_depth and tag == self.article_tag:
            self.article_depth += 1
        elif 'data-page-toc' in values and not self.article_depth:
            self.has_article_navigation = True
            self.article_tag = tag
            self.article_depth = 1
        # Only article sections belong in the generated section index.
        if self.article_depth and tag == 'h2' and 'data-toc-exclude' not in values:
            self.h2_ids.add(values.get('id') or '')
        if tag == 'details':
            classes = (values.get('class') or '').split()
            if 'page-toc' in classes:
                self.nav_kind = 'toc'
                self.has_toc = True
            elif 'page-path' in classes:
                self.nav_kind = 'path'
        if tag == 'a' and self.nav_kind == 'toc':
            self.toc_targets.append((values.get('href') or '').removeprefix('#'))
        elif tag == 'a' and self.nav_kind == 'path':
            self.section_paths.add(values.get('href') or '')
        if tag == "html":
            self.static_page = "data-static-page" in values
        elif tag == "title":
            self.in_title = True
        elif tag == "link" and values.get("rel") == "canonical":
            self.canonical = values.get("href") or ""
        elif tag == "meta":
            key = values.get("name") or values.get("property")
            if key:
                self.meta[key] = values.get("content") or ""
        elif tag == "main" and values.get("id") == "main-content":
            self.main_content = True

    def handle_endtag(self, tag: str) -> None:
        if self.article_depth and tag == self.article_tag:
            self.article_depth -= 1
        if tag == 'details':
            self.nav_kind = ''
        if tag == "title":
            self.in_title = False

    def handle_data(self, data: str) -> None:
        if self.in_title:
            self.title_parts.append(data)


def verify_spa_routes() -> None:
    index = require_file("index.html").read_text(encoding="utf-8")
    expected = registered_spa_routes()
    found = SPA_PAGE_ROUTE_RE.findall(index)
    missing = sorted(set(expected) - set(found))
    unexpected = sorted(set(found) - set(expected))
    if missing or unexpected or sorted(expected) != sorted(found):
        raise ValueError(
            "Invalid SPA route inventory: "
            f"missing={missing}, unexpected={unexpected}"
        )


def verify_generated_pages() -> None:
    routes = [route for route in ROUTE_MANIFEST["routes"] if route["staticPath"] != "/"]
    pages = []
    for route in routes:
        static_path = route["staticPath"]
        relative_path = static_path.strip("/")
        pages.append((route, require_file(f"{relative_path}/index.html")))

    for route, page in pages:
        static_path = route["staticPath"]
        parser = StaticPageMetadataParser()
        parser.feed(page.read_text(encoding="utf-8"))
        canonical = f'{ROUTE_MANIFEST["siteOrigin"]}{static_path}'
        expected_meta = {
            "description": route["description"],
            "og:url": canonical,
            "og:title": route["title"],
            "og:description": route["description"],
            "twitter:title": route["title"],
            "twitter:description": route["description"],
        }
        if parser.has_article_navigation and len(parser.h2_ids) >= 2:
            if not parser.has_toc or not parser.h2_ids.issubset(parser.toc_targets):
                raise ValueError(f"Missing initial section navigation: {static_path}")
            if any(target not in parser.ids for target in parser.toc_targets):
                raise ValueError(f"Broken section navigation: {static_path}")
        group = route.get('group') or route['name']
        if route.get('pathLabel') and parser.has_article_navigation:
            members = {r['staticPath'] for r in ROUTE_MANIFEST['routes']
                       if r.get('pathLabel') and (r.get('group') == group or r['name'] == group)}
            if len(members) >= 2 and parser.section_paths != members:
                raise ValueError(f"Incomplete initial related-page navigation: {static_path}")
        if not parser.static_page or not parser.main_content:
            raise ValueError(f"Generated page has no static shell: {static_path}")
        if parser.title != route["title"] or parser.canonical != canonical:
            raise ValueError(
                f"Generated page metadata mismatch for {static_path}: "
                f"title={parser.title!r}, canonical={parser.canonical!r}"
            )
        mismatched_meta = {
            key: parser.meta.get(key)
            for key, expected in expected_meta.items()
            if parser.meta.get(key) != expected
        }
        if mismatched_meta:
            raise ValueError(
                f"Generated page metadata mismatch for {static_path}: {mismatched_meta}"
            )


def verify_legacy_redirects() -> None:
    for retired in ROUTE_MANIFEST["legacyNotFound"]:
        path = WEB_ROOT / retired["path"].strip("/")
        if path.exists():
            raise ValueError(f"Retired path must remain missing for HTTP 404: {retired['path']}")
    for redirect in ROUTE_MANIFEST["legacyRedirects"]:
        href = redirect["href"]
        target = urlparse(href)
        page = require_file(f"{target.path.lstrip('/')}index.html")
        if target.fragment:
            destination = StaticPageMetadataParser()
            destination.feed(page.read_text(encoding="utf-8"))
            if target.fragment not in destination.ids:
                raise ValueError(f"Missing legacy redirect anchor: {href}")
        if not redirect.get("path"):
            continue
        source = require_file(f"{redirect['path'].strip('/')}/index.html")
        parser = StaticPageMetadataParser()
        parser.feed(source.read_text(encoding="utf-8"))
        canonical = f"{ROUTE_MANIFEST['siteOrigin']}{href}".split("#", 1)[0]
        if (parser.refresh != f"0; url={href}" or parser.canonical != canonical
                or href not in parser.links or "noindex" in parser.meta.get("robots", "").lower()):
            raise ValueError(f"Invalid generated legacy redirect: {redirect['path']}")


def verify_sitemap(*, require_preview: bool, require_release: bool, require_develop: bool) -> None:
    sitemap_path = require_file("sitemap.xml")
    root = ET.parse(sitemap_path).getroot()
    expected_root = f"{{{SITEMAP_NAMESPACE}}}urlset"
    if root.tag != expected_root:
        raise ValueError(f"Unexpected sitemap root: {root.tag}")

    paths: set[str] = set()
    today = datetime.now(timezone.utc).date()
    for entry in root.findall(f"{{{SITEMAP_NAMESPACE}}}url"):
        location = entry.find(f"{{{SITEMAP_NAMESPACE}}}loc")
        if location is None or not (location.text or "").strip():
            raise ValueError("Sitemap entry has no loc")
        url = (location.text or "").strip()
        parsed = urlparse(url)
        if parsed.scheme != "https" or parsed.hostname != SITE_HOST:
            raise ValueError(f"Sitemap URL must use https://{SITE_HOST}: {url}")
        if parsed.path in paths:
            raise ValueError(f"Duplicate sitemap path: {parsed.path}")
        paths.add(parsed.path)

        if entry.find(f"{{{SITEMAP_NAMESPACE}}}changefreq") is not None:
            raise ValueError(f"Sitemap must not contain changefreq: {url}")
        lastmod = entry.find(f"{{{SITEMAP_NAMESPACE}}}lastmod")
        if lastmod is None or not (lastmod.text or "").strip():
            raise ValueError(f"Sitemap entry is missing lastmod: {parsed.path}")
        value = (lastmod.text or "").strip()
        try:
            parsed_date = datetime.strptime(value, "%Y-%m-%d").date()
        except ValueError as error:
            raise ValueError(f"Invalid sitemap lastmod for {url}: {value!r}") from error
        if parsed_date > today:
            raise ValueError(f"Sitemap lastmod is in the future for {url}: {value}")

    expected_paths = expected_sitemap_paths()
    if paths != expected_paths:
        raise ValueError(
            "Invalid sitemap URL inventory: "
            f"missing={sorted(expected_paths - paths)}, "
            f"unexpected={sorted(paths - expected_paths)}"
        )
    required_channels = {
        channel
        for channel, required in (
            ("preview", require_preview),
            ("release", require_release),
            ("develop", require_develop),
        )
        if required
    }
    missing_required = sorted(
        SDK_CHANNEL_PATHS[channel]
        for channel in required_channels
        if SDK_CHANNEL_PATHS[channel] not in paths
    )
    if missing_required:
        raise ValueError(f"Sitemap is missing required SDK channels: {missing_required}")


def verify_channel_version(manifest: dict) -> None:
    if parse_version_core(manifest.get("version", ""))[0] < 3:
        raise ValueError("Website channels require ESPectre version 3 or newer")


def verify_firmware_channel(channel: str) -> dict:
    channel_dir = WEB_ROOT / "artifacts" / "firmware" / channel
    manifest_path = require_file(f"artifacts/firmware/{channel}/firmware-manifest-{channel}.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    verify_channel_version(manifest)
    if manifest.get("channel") != channel:
        raise ValueError(
            f"Firmware manifest channel mismatch: expected {channel!r}, "
            f"found {manifest.get('channel')!r}"
        )
    if channel == "release" and manifest.get("version") != manifest.get("release_tag"):
        raise ValueError("Release firmware version and release tag do not match")

    frontends = manifest.get("frontends", {})
    if set(frontends) != EXPECTED_FRONTENDS:
        raise ValueError(
            f"Invalid {channel} website frontends: "
            f"expected={sorted(EXPECTED_FRONTENDS)}, found={sorted(frontends)}"
        )

    seen = set()
    artifact_count = 0
    for frontend, metadata in frontends.items():
        for artifact in metadata.get("artifacts", []):
            artifact_count += 1
            if artifact.get("build_type") != "factory":
                raise ValueError(f"Website manifest contains non-factory firmware: {artifact}")
            key = (frontend, artifact.get("chip"))
            if key in seen:
                raise ValueError(f"Website manifest contains duplicate firmware: {key}")
            seen.add(key)
            filename = artifact.get("filename", "")
            if not filename or Path(filename).name != filename:
                raise ValueError(f"Invalid firmware artifact filename: {filename!r}")
            require_file(f"artifacts/firmware/{channel}/{filename}")

    expected = {
        (frontend, chip)
        for frontend, chips in EXPECTED_CHIPS_BY_FRONTEND.items()
        for chip in chips
    }
    if seen != expected:
        raise ValueError(
            f"Invalid {channel} website firmware matrix: "
            f"missing={sorted(expected - seen)}, unexpected={sorted(seen - expected)}"
        )
    binaries = sorted(channel_dir.glob("*.bin"))
    if artifact_count != len(expected) or len(binaries) != len(expected):
        raise ValueError(
            f"Expected {len(expected)} {channel} firmware artifacts and images, "
            f"found {artifact_count} manifest entries and {len(binaries)} images"
        )
    from firmware_signing import verify_manifest

    verify_manifest(manifest, firmware_dir=channel_dir)
    return manifest


def verify_sdk_api_version() -> None:
    version = detect_git_version()
    manifest_path = require_file("artifacts/sdk/api/api-index.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("sdk_version") != version:
        raise ValueError(f"Generated SDK API reference does not show version {version!r}")
    if manifest.get("renderer") != "m.css" or not manifest.get("renderer_revision"):
        raise ValueError("Generated SDK API reference has no pinned m.css renderer identity")
    if set(manifest.get("public_headers", [])) != expected_header_paths():
        raise ValueError("Generated SDK API reference does not cover the public headers")
    if not re.fullmatch(r"[0-9a-f]{40}", manifest.get("source_commit", "")):
        raise ValueError("Generated SDK API reference has no full source commit")
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported SDK API reference schema")
    entries = manifest.get("entries", [])
    if not entries or any(not isinstance(entry.get("discoverable"), bool) for entry in entries):
        raise ValueError("Generated SDK API reference has no picker discoverability metadata")
    required = {
        "classespectre_1_1_runtime_frontend_controller",
        "structespectre_1_1_runtime_config",
        "classespectre_1_1_i_runtime_listener",
    }
    available = {entry.get("refid") for entry in entries}
    if len(available) != len(entries) or manifest.get("default") not in available:
        raise ValueError("Generated SDK API reference has duplicate identifiers or no default page")
    fragments = [entry.get("fragment", "") for entry in entries]
    if len(set(fragments)) != len(fragments) or any(
        not re.fullmatch(r"fragments/[A-Za-z0-9_.-]+\.html", name) for name in fragments
    ):
        raise ValueError("Generated SDK API reference has invalid or duplicate fragment paths")
    files = {path.relative_to(manifest_path.parent).as_posix()
             for path in manifest_path.parent.rglob("*") if path.is_file()}
    if files != {"api-index.json", *fragments}:
        raise ValueError("Generated SDK API files do not match the current page inventory")
    if not required <= available:
        raise ValueError(f"Generated SDK API reference is missing public types: {sorted(required - available)}")
    discoverable = {entry.get("refid") for entry in entries if entry["discoverable"]}
    if not required <= discoverable:
        raise ValueError(f"Generated SDK API picker is missing public types: {sorted(required - discoverable)}")
    for entry in entries:
        fragment = require_file(f"artifacts/sdk/api/{entry.get('fragment', '')}")
        source = fragment.read_text(encoding="utf-8")
        validate_passive_api_fragment(source)
        if "<html" in source.lower() or "<iframe" in source.lower():
            raise ValueError(f"Generated SDK API fragment is not portal-native: {fragment}")
        if re.search(r'<nav\b[^>]*class="[^"]*\bm-block\b', source):
            raise ValueError(f"Generated SDK API fragment still contains duplicate local navigation: {fragment}")


def verify_sdk_channel(channel: str) -> dict:
    require_file(f"artifacts/sdk/{channel}/index.html")
    manifest_path = require_file(f"artifacts/sdk/{channel}/sdk-manifest-{channel}.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    verify_channel_version(manifest)
    if manifest.get("channel") != channel:
        raise ValueError(
            f"SDK manifest channel mismatch: expected {channel!r}, found {manifest.get('channel')!r}"
        )
    if manifest.get("schema_version") != 2:
        raise ValueError(f"Invalid {channel} SDK manifest schema")
    redundant = {"package_version", "sdk_version"}.intersection(manifest)
    if redundant:
        raise ValueError(f"Redundant {channel} SDK version fields: {sorted(redundant)}")
    if channel == "release" and manifest.get("version") != manifest.get("release_tag"):
        raise ValueError("Release SDK version and release tag do not match")
    artifacts = manifest.get("artifacts", [])
    if {artifact.get("format") for artifact in artifacts} != {"tar.gz", "zip"}:
        raise ValueError(f"Invalid {channel} SDK artifact formats")
    for artifact in artifacts:
        if not re.fullmatch(r"[0-9a-f]{64}", artifact.get("sha256", "")):
            raise ValueError(f"Invalid SDK SHA-256 metadata: {artifact}")
    return manifest


def verify_published_channel(channel: str) -> None:
    firmware = verify_firmware_channel(channel)
    sdk = verify_sdk_channel(channel)
    # Rolling builds can use different versions for firmware and the SDK.
    # Both sets of artifacts must still come from the same publication.
    for field in ("release_tag", "commit"):
        if not firmware.get(field) or firmware[field] != sdk.get(field):
            raise ValueError(f"{channel} firmware and SDK {field} mismatch")


def verify(args: argparse.Namespace) -> None:
    for path in (
        "sitemap.xml",
        "index.html",
        "404.html",
        "routes.json",
        "assets/js/app.js",
        "assets/js/flash-tool.js",
        "assets/js/firmware-auth.mjs",
        "assets/firmware-signing-keys.json",
        "assets/js/route-registry.js",
        "assets/js/espectre-direct.js",
        "assets/css/styles.css",
        "vendor/qrcodejs-1.0.0/qrcode.min.js",
        "vendor/qrcodejs-1.0.0/LICENSE",
        "vendor/ansi_up-6.0.6/ansi_up.js",
        "vendor/ansi_up-6.0.6/LICENSE",
        "vendor/espectre-web-serial-0.7.1-3.1.1/headless.js",
        "vendor/espectre-web-serial-0.7.1-3.1.1/LICENSE.esptool-js",
        "vendor/espectre-web-serial-0.7.1-3.1.1/LICENSE.atob-lite",
        "vendor/espectre-web-serial-0.7.1-3.1.1/LICENSE.improv-wifi-serial-sdk",
        "vendor/espectre-web-serial-0.7.1-3.1.1/LICENSE.pako",
        "artifacts/sdk/api/api-index.json",
    ):
        require_file(path)
    verify_spa_routes()
    if require_file("content/changelog.html").read_text(encoding="utf-8") != render_changelog():
        raise ValueError("Website changelog is stale; rebuild from docs/CHANGELOG.md")
    if require_file("content/sdk/detectors.html").read_text(encoding="utf-8") != render_detectors():
        raise ValueError("SDK detector measurements are stale; rebuild from the firmware reports")
    verify_generated_pages()
    verify_legacy_redirects()
    verify_sdk_api_version()
    verify_sitemap(
        require_preview=args.require_preview,
        require_release=args.require_release,
        require_develop=args.require_develop,
    )
    if args.require_preview:
        verify_published_channel("preview")
    if args.require_release:
        verify_published_channel("release")
    if args.require_develop:
        verify_published_channel("develop")


def main() -> int:
    verify(parse_args())
    print("Website build verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

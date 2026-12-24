# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Exercise the local Monitor against an emulated ESP32-S3 over Direct HTTP."""
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
from urllib.parse import unquote, urlsplit


WEB = Path(__file__).resolve().parents[2] / "docs" / "web"
PORTAL = "https://test.espectre.dev"
INPUTS = {
    "threshold": "#sense-threshold",
    "detector": "#sense-detector",
    "motion_on_hits": "#sense-motion-on",
    "motion_off_hits": "#sense-motion-off",
    "traffic_generator_mode": "#sense-generator-mode",
    "csi_sample_spacing": "#sense-sample-spacing",
}


def _serve_site(route):
    """Serve the staged website at the origin allowed by release images."""
    relative = unquote(urlsplit(route.request.url).path).lstrip("/") or "index.html"
    path = (WEB / relative).resolve()
    if path.is_relative_to(WEB) and path.is_file():
        route.fulfill(path=path)
    else:
        route.fulfill(status=404)


@contextmanager
def _patch(page, api, client, **fields):
    with page.expect_response(lambda r: r.url == f"{api}/sensing" and r.request.method == "PATCH") as pending:
        yield
    response = pending.value
    if response.request.post_data_json != fields:
        raise AssertionError(f"expected PATCH {fields}, got {response.request.post_data_json}")
    if response.status != 200 or response.json().get("accepted") is not True:
        raise AssertionError(f"PATCH {fields} failed: HTTP {response.status} {response.text()}")

    # Check the effective state independently of the browser's optimistic edits.
    deadline = time.monotonic() + 10
    while True:
        sensing = client.request("get", "sensing")
        if all(sensing.get(key) == value for key, value in fields.items()):
            return
        if time.monotonic() >= deadline:
            raise AssertionError(f"accepted PATCH {fields} did not take effect: {sensing}")
        time.sleep(0.25)


@contextmanager
def _monitor(browser, api, client, *, enable=False):
    # A new context discards storage, cookies, and any previous Direct session.
    with browser.new_context() as context:
        context.route(f"{PORTAL}/**", _serve_site)
        context.grant_permissions(["local-network-access"], origin=PORTAL)
        page = context.new_page()
        # Enabling Lightweight and changing traffic sources both start calibration.
        dismiss = page.locator("#calibration-dialog .js-calibration-hide")
        page.add_locator_handler(dismiss, lambda: dismiss.click())
        page.goto(f"{PORTAL}/#tool-monitor", wait_until="domcontentloaded")
        endpoint = page.locator("#monitor-direct-endpoint")
        endpoint.wait_for()
        reject = page.locator(".js-consent-reject")
        if reject.is_visible():
            reject.click()
        endpoint.fill(api)
        activation = _patch(page, api, client, enabled=True) if enable else nullcontext()
        with page.expect_response(f"{api}/events") as events, activation:
            page.locator(".js-monitor-onboarding .js-connect-direct").click()
        stream = events.value
        if stream.status != 200 or not stream.headers.get("content-type", "").startswith("text/event-stream"):
            raise AssertionError(f"expected a Direct event stream, got HTTP {stream.status} {stream.headers}")
        page.locator(".js-monitor-workspace").wait_for()
        page.locator(".live-sensing-controls details.config-advanced > summary").click()
        yield page


def _check_controls(page, capabilities):
    operations = {op["name"]: op for op in capabilities["operations"]}
    fields = set(operations["update_sensing"]["fields"])
    missing = (set(INPUTS) | {"enabled"}) - fields
    if "recalibrate" not in operations:
        missing.add("recalibrate")
    if missing:
        raise AssertionError(f"missing Monitor controls: {sorted(missing)}")
    controls = set(INPUTS) | {"enabled", "recalibrate"}
    if "traffic_generator_target_mac" in fields:
        controls.add("traffic_generator_target_mac")
    for selector in INPUTS.values():
        page.locator(f"{selector}:enabled").wait_for()
    limits = capabilities.get("limits", {}).get("motion_hits", {"min": 1, "max": 20})
    for name in ("motion_on_hits", "motion_off_hits"):
        control = page.locator(INPUTS[name])
        for bound in ("min", "max"):
            if control.get_attribute(bound) != str(limits[bound]):
                raise AssertionError(f"{name} {bound} disagrees with device limits {limits}")
    return sorted(controls), limits


def _motion_score(page, *, motion):
    # A disconnected monitor also loses its motion class, but clears the score.
    return page.wait_for_function(
        """motion => {
            const state = document.querySelector('.js-mon-state');
            const score = document.querySelector('.js-mon-move').textContent.trim();
            return state.classList.contains('motion') === motion && score && Number.isFinite(Number(score))
                ? {score: Number(score)} : false;
        }""", arg=motion, timeout=300_000,
    ).json_value()["score"]


def check_browser(client, direct_port: int, *, executable: str | None = None) -> dict:
    """Enable sensing from the Monitor, edit settings, and verify a fresh browser session."""
    from playwright.sync_api import expect, sync_playwright

    api = f"http://localhost:{direct_port}/espectre/v1"
    capabilities = client.request("get", "capabilities")
    initial = client.request("get", "sensing")
    counts = {key: initial[key] for key in ("motion_on_hits", "motion_off_hits")}
    with sync_playwright() as playwright, playwright.chromium.launch(executable_path=executable) as browser:
        with _monitor(browser, api, client, enable=True) as page:
            controls, limits = _check_controls(page, capabilities)

            def select(field, value):
                with _patch(page, api, client, **{field: value}):
                    page.locator(INPUTS[field]).select_option(value)

            expect(page.locator(INPUTS["traffic_generator_mode"])).to_have_value("external")
            select("detector", "high_accuracy")
            with _patch(page, api, client, threshold=0.25):
                threshold = page.locator(INPUTS["threshold"])
                threshold.fill("0.25")
                threshold.press("Tab")
            select("csi_sample_spacing", "distinct")
            select("csi_sample_spacing", "half_slot")
            if "traffic_generator_target_mac" in controls:
                select("traffic_generator_mode", "wifi_raw")
                target = page.locator("#sense-raw-target")
                target.select_option("manual")
                mac = "02:00:00:00:00:24"
                with _patch(page, api, client, traffic_generator_target_mac=mac):
                    manual = page.locator("#sense-raw-target-manual")
                    manual.fill(mac)
                    manual.press("Tab")
                with _patch(page, api, client, traffic_generator_target_mac="auto"):
                    target.select_option("auto")
            select("traffic_generator_mode", "ping")
            select("detector", "lightweight")

            # Editing either count must preserve the most recent value of the other.
            for name, value in counts.items():
                control = page.locator(INPUTS[name])
                expect(control).to_have_value(str(value))
                counts[name] = value + 1 if value < limits["max"] else value - 1
                with _patch(page, api, client, **counts):
                    control.fill(str(counts[name]))
                    control.press("Tab")
            edited_at = client.request("get", "health")["uptime_s"]

        with _monitor(browser, api, client) as page:
            for name, value in counts.items():
                expect(page.locator(INPUTS[name])).to_have_value(str(value))
            expect(page.locator(INPUTS["traffic_generator_mode"])).to_have_value("ping")
            motion = _motion_score(page, motion=True)
            idle = _motion_score(page, motion=False)
            with page.expect_response(f"{api}/sensing/calibrations") as calibration:
                page.locator(".js-sense-recalibrate:enabled").click()
            response = calibration.value
            if response.status != 202 or response.json().get("accepted") is not True:
                raise AssertionError(f"manual calibration failed: HTTP {response.status} {response.text()}")
        return {"chromium": browser.version, "controls": controls, "motion_hits_limits": limits,
                **counts, "traffic_generator_mode": "ping", "edited_at_uptime_s": edited_at,
                "events": f"{api}/events", "motion_score": motion, "idle_score": idle}

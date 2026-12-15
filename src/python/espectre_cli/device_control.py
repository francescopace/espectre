# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""CLI handlers for Improv Serial provisioning and Direct requests."""

from __future__ import annotations

import getpass
import json
import math
import os
import sys
import time
from contextlib import nullcontext, redirect_stdout

from .common import resolve_serial_candidate, usb_reenumeration_timeout
from .device_discovery import discover_devices, select_discovered_device
from .device_transport import (
    DEFAULT_DIRECT_ORIGIN,
    DirectClient,
    ImprovSerialClient,
    direct_endpoint_from_device_url,
    verify_direct_device_id,
)


def run_improv_provision_command(args) -> int:
    json_output = bool(getattr(args, "json", False))
    diagnostic_stream = sys.stderr if json_output else sys.stdout
    chip = getattr(args, "chip", None)
    frontend = getattr(args, "frontend", "native")
    try:
        timeout = float(args.timeout)
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("--timeout must be a positive, finite number of seconds")
        deadline = time.monotonic() + timeout
        output_context = redirect_stdout(diagnostic_stream) if json_output else nullcontext()
        with output_context:
            # Give an available ESPHome UART time to complete provisioning.
            # Keep looking for the full USB interval if no port is present.
            selected = resolve_serial_candidate(
                args.port,
                chip=chip,
                frontend=frontend,
                purpose="improv",
                wait_timeout_s=min(timeout, usb_reenumeration_timeout(chip)),
                uart_fallback_after_s=timeout / 2 if frontend == "esphome" and args.port is None else None,
            )
        if time.monotonic() >= deadline:
            raise TimeoutError("timed out waiting for the serial port")
        password = os.environ.get(args.password_env)
        if password is None:
            password = getpass.getpass(f"Wi-Fi password ({args.password_env} is unset): ")
            if time.monotonic() >= deadline:
                raise TimeoutError("timed out waiting for the Wi-Fi password")
        with ImprovSerialClient(selected.device, usb_cdc=selected.console == "usb_cdc") as client:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("timed out opening the serial port")
            result = client.provision(args.ssid, password, timeout=remaining)
    except (OSError, RuntimeError, TimeoutError, ValueError) as exc:
        print(f"Improv provisioning failed: {exc}", file=diagnostic_stream)
        return 1
    try:
        endpoint = direct_endpoint_from_device_url(result.endpoint) if result.endpoint else None
    except ValueError:
        endpoint = None  # Provisioning succeeded, but the supplied address is unusable.
    if json_output:
        print(
            json.dumps(
                {
                    "chip": chip,
                    "device_info": list(result.device_info),
                    "endpoint": endpoint,
                    "frontend": frontend,
                    "port": selected.device,
                    "states": list(result.states),
                },
                sort_keys=True,
            )
        )
        return 0
    print("Improv provisioning completed.")
    if endpoint:
        print(f"Device endpoint: {endpoint}")
    else:
        print("The device did not return its address. Use ./espectre devices to find it.")
    return 0


def _resolve_direct_endpoint(args) -> tuple[str, str | None]:
    if args.endpoint:
        if getattr(args, "chip", None):
            raise ValueError("--chip requires --frontend discovery")
        return direct_endpoint_from_device_url(args.endpoint), None
    records = discover_devices(frontend=args.frontend, timeout_s=args.discovery_timeout)
    selected = select_discovered_device(
        records,
        frontend_label=args.frontend,
        chip=getattr(args, "chip", None),
    )
    return selected.endpoint, selected.device_id_text


def run_direct_request_command(args) -> int:
    try:
        params = json.loads(args.data)
        if not isinstance(params, dict):
            raise ValueError("--data must decode to a JSON object")
        endpoint, expected_id = _resolve_direct_endpoint(args)
        with DirectClient(endpoint, origin=args.origin, timeout=args.timeout) as client:
            if args.http_method != "get" or args.resource.strip("/") != "capabilities":
                client.negotiate()
            if expected_id is not None and args.http_method.lower() != "get":
                verify_direct_device_id(client.request("get", "device"), expected_id)
            if args.http_method.lower() == "get" and args.resource.strip("/") == "diagnostics" and "fields" not in params:
                params["fields"] = ["*"]
            result = client.request(args.http_method, args.resource, params)
    except (OSError, RuntimeError, TimeoutError, ValueError, json.JSONDecodeError) as exc:
        print(f"Direct request failed: {exc}")
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


__all__ = [
    "DEFAULT_DIRECT_ORIGIN",
    "run_direct_request_command",
    "run_improv_provision_command",
]

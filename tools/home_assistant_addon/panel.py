#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Ingress-only panel; traffic pacing runs independently in the shared generator."""

import asyncio
import hmac
import json
import logging
import os
from pathlib import Path
import secrets
import signal
import time

from aiohttp import web

if __package__:
    from .dashboard import create_dashboard
    from .espectre_traffic_generator import ExternalTrafficGenerator
    from .ha_client import HomeAssistant, HomeAssistantError, HomeAssistantFeed
    from .manager import Manager, MapActionError
    from .map_settings import read_state
    from .network_discovery import NetworkDiscovery
    from .traffic import validate_options
else:
    from dashboard import create_dashboard
    from espectre_traffic_generator import ExternalTrafficGenerator
    from ha_client import HomeAssistant, HomeAssistantError, HomeAssistantFeed
    from manager import Manager, MapActionError
    from map_settings import read_state
    from network_discovery import NetworkDiscovery
    from traffic import validate_options


INGRESS_ADDRESS = "172.30.32.2"
STATIC = Path(__file__).with_name("static")
GENERATOR = web.AppKey("generator", ExternalTrafficGenerator)
CSRF = web.AppKey("csrf", str)
MANAGER = web.AppKey("manager", Manager)
ACTION_LOCK = web.AppKey("action_lock", asyncio.Lock)
ALLOWED_PEER = web.AppKey("allowed_peer", str)
FEED = web.AppKey("feed", HomeAssistantFeed)
STREAMS = web.AppKey("streams", set)

@web.middleware
async def protect_ingress(request, handler):
    # Inspect the socket peer, never a browser-supplied X-Forwarded-For header.
    if request.remote != request.app[ALLOWED_PEER]:
        raise web.HTTPForbidden(text="Home Assistant Ingress is required.")
    if request.method not in {"GET", "HEAD"}:
        if (request.content_type != "application/json" or
                not hmac.compare_digest(request.headers.get("X-ESPectre-CSRF", ""), request.app[CSRF])):
            raise web.HTTPForbidden(text="Invalid request token.")
    try:
        response = await handler(request)
    except HomeAssistantError as error:
        response = web.json_response({"error": str(error)}, status=503)
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; script-src 'self'; style-src 'self'; "
        "img-src 'self'; connect-src 'self'; object-src 'none'; "
        "base-uri 'none'; form-action 'none'; frame-ancestors 'self'"
    )
    return response


def generator_status(generator):
    status = {"running": generator.running, "has_recipients": bool(generator.targets)}
    if (status["has_recipients"] and not status["running"] and generator.protocol == "icmp"
            and generator.icmp_socket_unavailable):
        status["error"] = ("Traffic is stopped because this host cannot open an ICMP socket. "
                           "Select Home Assistant on the map and choose a UDP protocol.")
    return status


async def status(request):
    return web.json_response({"generator": generator_status(request.app[GENERATOR]),
                              "csrf": request.app[CSRF]})


async def stream(request):
    websocket = web.WebSocketResponse(heartbeat=20, max_msg_size=1024)
    await websocket.prepare(request)
    try:
        async with asyncio.timeout(5):
            auth = await websocket.receive_json()
        if (not isinstance(auth, dict) or not isinstance(auth.get("csrf"), str)
                or not hmac.compare_digest(auth["csrf"], request.app[CSRF])):
            await websocket.close(code=1008)
            return websocket
    except (TimeoutError, ValueError, TypeError):
        await websocket.close(code=1008)
        return websocket

    request.app[STREAMS].add(websocket)
    async with request.app[FEED].subscribe() as queue:
        async def send_updates():
            try:
                while not websocket.closed:
                    try:
                        payload = dict(await asyncio.wait_for(queue.get(), timeout=1))
                    except TimeoutError:
                        payload = {}
                    payload["generator"] = generator_status(request.app[GENERATOR])
                    await websocket.send_json(payload)
            except Exception:
                await websocket.close()
                raise

        sender = asyncio.create_task(send_updates())
        try:
            async for _message in websocket:
                # Commands use the bounded, CSRF-protected HTTP endpoints only.
                await websocket.close(code=1008)
        finally:
            request.app[STREAMS].discard(websocket)
            sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)
    return websocket


async def close_feed(app):
    sockets = list(app[STREAMS])
    await asyncio.gather(*(socket.close(code=1001) for socket in sockets), return_exceptions=True)
    app[STREAMS].difference_update(sockets)
    await app[FEED].close()
    await app[MANAGER].close()


async def topology(request):
    return web.json_response(await request.app[MANAGER].map_view())


async def map_action(request):
    try:
        payload = await request.json()
    except (ValueError, UnicodeDecodeError):
        raise web.HTTPBadRequest(text="Expected a map action.") from None

    lock = request.app[ACTION_LOCK]
    if lock.locked():
        raise web.HTTPConflict(text="Another action is in progress. Try again when it finishes.")
    async with lock:
        try:
            manager = request.app[MANAGER]
            if isinstance(payload, dict) and payload.get("action") == "create_dashboard":
                if set(payload) != {"action", "id"}:
                    raise MapActionError("Select one ESPectre sensor for the dashboard.")
                dashboard = await create_dashboard(manager.ha, payload["id"])
                return web.json_response({"ok": True, "dashboard": dashboard})
            result = await manager.edit_map(payload)
        except MapActionError as error:
            return web.json_response({"error": error.public_message}, status=400)
        except TimeoutError:
            return web.json_response({"error": "The operation timed out."}, status=400)
        except (ValueError, OSError):
            logging.exception("Could not apply the map action")
            return web.json_response({"error": "Could not apply the change. Check the app log."}, status=400)
        return web.json_response({"ok": True, "topology": result})


async def index(_request):
    return web.FileResponse(STATIC / "index.html")


async def logo(_request):
    return web.FileResponse(Path(__file__).with_name("icon.png"))


def generator_failed(app):
    generator = app[GENERATOR]
    return (bool(generator.targets) and not app[ACTION_LOCK].locked() and not generator.running
            and not (generator.protocol == "icmp" and generator.icmp_socket_unavailable))


def create_app(ha, generator, *, allowed_peer=INGRESS_ADDRESS, state_path=None, discovery=None):
    app = web.Application(middlewares=[protect_ingress], client_max_size=16 * 1024)
    app[GENERATOR] = generator
    app[CSRF], app[ACTION_LOCK] = secrets.token_urlsafe(32), asyncio.Lock()
    app[ALLOWED_PEER] = allowed_peer
    app[FEED] = HomeAssistantFeed(ha)
    app[MANAGER] = Manager(ha, generator, state_path, discovery=discovery)
    app[STREAMS] = set()
    app.on_shutdown.append(close_feed)
    app.router.add_get("/", index)
    app.router.add_get("/logo.png", logo)
    app.router.add_get("/api/topology", topology)
    app.router.add_post("/api/map", map_action)
    app.router.add_get("/api/status", status)
    app.router.add_get("/api/stream", stream)
    # Serve only public assets, not configuration, sources, or /data.
    app.router.add_static("/static/", STATIC, show_index=False, follow_symlinks=False)
    return app


async def serve():
    state_path = Path("/data/manager.json")
    routing = read_state(state_path)["generator"]
    network = json.loads(Path("/data/options.json").read_text())
    options = validate_options({**network, "protocol": routing["protocol"], "targets": routing["targets"]},
                               allow_empty=True)
    ingress_port = int(os.environ["ESPECTRE_INGRESS_PORT"])
    if not 1 <= ingress_port <= 65535:
        raise ValueError("Supervisor did not assign a valid Ingress port")
    generator = ExternalTrafficGenerator(**options)
    ha = HomeAssistant(os.environ.get("SUPERVISOR_TOKEN", ""))
    app = create_app(ha, generator, state_path=state_path, discovery=NetworkDiscovery())
    runner = web.AppRunner(app, access_log=None, shutdown_timeout=10)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)
    try:
        await runner.setup()
        await web.TCPSite(runner, "0.0.0.0", ingress_port).start()
        if generator.targets:
            generator.start()
        logging.info("Traffic generator settings: %s", json.dumps(options))
        logging.info("Panel ready through Home Assistant Ingress on port %s", ingress_port)
        next_report = time.monotonic() + 60
        reported_errors = 0
        while not stop.is_set():
            try:
                await asyncio.wait_for(stop.wait(), timeout=1)
            except TimeoutError:
                pass
            if generator_failed(app):
                raise RuntimeError("Traffic generator stopped unexpectedly")
            if time.monotonic() >= next_report:
                # The panel shows live counters; the log reports only new send errors.
                send_errors = generator.send_errors
                if send_errors > reported_errors:
                    logging.warning("Send errors: %s in the last minute, %s in total",
                                    send_errors - reported_errors, send_errors)
                    reported_errors = send_errors
                next_report = time.monotonic() + 60
    finally:
        await runner.cleanup()
        generator.stop()
        logging.info("External CSI traffic generator stopped after %s packets; send errors: %s",
                     generator.sent_packets, generator.send_errors)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    asyncio.run(serve())


if __name__ == "__main__":
    main()

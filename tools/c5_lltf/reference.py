# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Read a stock Native C5's eight-bit ACK reference without changing its settings."""

from contextlib import contextmanager
import http.client
import socket
import threading

from src.python.espectre_cli.device_transport import DirectClient
from tools.lib.csi_io import (
    CSIPacket,
    DirectRawCSIReceiver,
    NOISE_FLOOR_INVALID_DBM,
)

from .inspect_capture import SAMPLE


def _settings(endpoint: str, sender_mac: bytes) -> tuple[int, int, bytes, bytes]:
    with DirectClient(endpoint, timeout=4) as client:
        info = client.request("get", "device")
        sensing = client.request("get", "sensing")
        wifi = client.request("get", "wifi")
    if (info.get("frontend"), info.get("chip"), info.get("csi_profile")) != (
        "native", "esp32c5", "lltf20"
    ):
        raise ValueError("Reference must be a Native C5 using lltf20")
    if sensing.get("traffic_generator_mode") != "wifi_raw" or not sensing.get("enabled"):
        raise ValueError("Reference must already be running Wi-Fi Raw")
    if sensing.get("mode") == "csi_collection":
        raise ConnectionError("Reference is still collecting CSI")
    channel = wifi.get("channel")
    if not wifi.get("connected") or not isinstance(channel, int) or not channel:
        raise ValueError("Reference must be associated on a known Wi-Fi channel")
    try:
        device_id = int(str(info.get("device_id")), 16)
        target = bytes.fromhex(str(sensing.get("traffic_generator_target_mac")).replace(":", ""))
        bssid = bytes.fromhex(str(wifi.get("bssid")).replace(":", ""))
    except ValueError as exc:
        raise ValueError("Reference needs a device ID, associated BSSID, and explicit peer MAC") from exc
    if (any(len(mac) != 6 or not any(mac) or mac[0] & 1 for mac in (target, bssid, sender_mac))
            or len({sender_mac, target, bssid}) != 3):
        raise ValueError("Reference needs distinct sender, peer, and access point addresses")
    return device_id, channel, target, bssid


def _sample(packet: CSIPacket, device_id: int, channel: int) -> bytes:
    if packet.device_id != device_id or packet.channel != channel:
        raise ValueError("Reference identity or channel changed")
    if (packet.chip, packet.phy_mode, packet.ltf_type, packet.channel_width) != (
        "C5", "legacy", "lltf", "20"
    ) or not packet.csi_fresh:
        raise ValueError("Expected fresh legacy LLTF on a 20 MHz C5 link")
    # Reverse only the six left and five right padding pairs in the V8 view.
    raw = packet.iq_raw.tobytes()
    if len(raw) != 128 or any(raw[:12]) or any(raw[118:]):
        raise ValueError("Unexpected C5 LLTF length or nonzero padding")
    if packet.device_ticks_us is None or packet.rssi_dbm is None or packet.raw_drop_total is None:
        raise ValueError("Reference is missing clock, signal, or drop metadata")
    noise = NOISE_FLOOR_INVALID_DBM if packet.noise_floor_dbm is None else packet.noise_floor_dbm
    # V8 starts at one, carries no PHY rate, and uses zero for unavailable RX time.
    return SAMPLE.pack(
        b"CSI1", 2, 8, channel, 0, packet.rssi_dbm, noise, 106, 0,
        packet.seq_num - 1, packet.wifi_rx_ts_us or 0, packet.device_ticks_us,
        packet.raw_drop_total, raw[12:118],
    )


@contextmanager
def reference(host: str, sender_mac: bytes):
    """Yield the CSI1 socket and link identity. Send K locally once USB is ready."""
    receiver = DirectRawCSIReceiver(host, derive_complex=False, timeout=4)
    try:
        device_id, channel, target, bssid = _settings(receiver.control_endpoint, sender_mac)
        receiver.start_session()  # Negotiate capabilities without opening /csi.
    except (RuntimeError, http.client.HTTPException, OSError) as exc:
        raise ConnectionError(f"Cannot prepare Native reference: {exc}") from exc
    reader, writer = socket.socketpair()
    with reader, writer:
        done = threading.Event()
        failures = []

        def pump():
            try:
                # Direct sends HTTP headers with the first ACK. Opening it before
                # peer association could time out while the USB board is offline.
                writer.settimeout(35)
                if writer.recv(1) != b"K":
                    raise ValueError("Missing USB readiness signal")
                writer.settimeout(2)
                while not done.is_set():
                    receiver.run(timeout=0.25)
            except Exception as exc:
                if not done.is_set():
                    failures.append(exc)
            finally:
                writer.close()
                receiver.stop()

        def forward(packet: CSIPacket):
            writer.sendall(_sample(packet, device_id, channel))

        receiver.add_callback(forward)
        worker = threading.Thread(target=pump, name="c5-lltf-reference", daemon=True)
        worker.start()
        try:
            yield reader, sender_mac, channel, target, bssid
        finally:
            done.set()
            reader.close()
            worker.join(timeout=8)
            if worker.is_alive():
                raise TimeoutError("Native reference failed to stop")
            if failures:
                error = failures[0]
                if isinstance(error, ValueError):
                    raise error
                raise ConnectionError(f"Native reference failed: {error}") from error

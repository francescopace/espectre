# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Read native USB Serial/JTAG without toggling the ESP reset lines."""

import errno
import os
import select
import sys
import time


def _recover_macos_port(path, device_id):
    """Return the verified serial port to rediscover after resetting a stalled receiver."""
    import libusb_package
    import usb.control
    import usb.core
    import usb.util
    from serial.tools import list_ports
    from espectre_cli.common import ESPRESSIF_USB_VENDOR_ID
    from src.python.micro_espectre.protocol import _derive_device_id_from_mac

    callout = os.path.realpath(path).replace("/dev/tty.", "/dev/cu.", 1)
    port = next((item for item in list_ports.comports() if item.device == callout), None)
    if not port or (port.vid, port.pid) != (ESPRESSIF_USB_VENDOR_ID, 0x1001) or not port.location:
        return None
    try:
        mac = bytes.fromhex((port.serial_number or "").replace(":", ""))
    except ValueError:
        return None
    if len(mac) != 6 or _derive_device_id_from_mac(mac) != device_id:
        return None

    def same_port(device):
        return bool(device.port_numbers) and port.location == (
            f"{device.bus}-" + ".".join(map(str, device.port_numbers))
        )

    try:
        device = libusb_package.find(idVendor=port.vid, idProduct=port.pid, custom_match=same_port)
    except (usb.core.NoBackendError, usb.core.USBError):
        return None
    if device is None:
        return None
    try:
        try:
            usb.control.get_configuration(device)
        except usb.core.USBError as exc:
            if exc.errno != errno.EPIPE:
                return None
        else:
            return None
        # macOS can retain the old TTY after EN resets the USB controller.
        # Check the serial descriptor on this handle before resetting it.
        try:
            serial = usb.util.get_string(device, device.iSerialNumber, langid=0x0409)
        except usb.core.USBError:
            return None
        if not serial or serial.casefold() != port.serial_number.casefold():
            return None
        try:
            device.reset()
        except usb.core.USBError as exc:
            # libusb reports NOT_FOUND when re-enumeration invalidates the old handle.
            if exc.errno != errno.ENOENT:
                raise
        return port
    finally:
        usb.util.dispose_resources(device)


def _open_locked(path):
    import fcntl

    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOCTTY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        os.close(fd)
        raise
    return fd


def _reopen_macos_port(selected):
    from serial.tools import list_ports

    location = (selected.vid, selected.pid, selected.location)
    serial = selected.serial_number.casefold()
    deadline = time.monotonic() + 3.0
    while True:
        for port in list_ports.comports():
            if (port.vid, port.pid, port.location) != location or (port.serial_number or "").casefold() != serial:
                continue
            try:
                return port.device, _open_locked(port.device)
            except OSError as exc:
                if exc.errno not in (errno.ENOENT, errno.ENXIO):
                    raise
        if time.monotonic() >= deadline:
            raise TimeoutError(f"USB CSI receiver on {selected.device} did not re-enumerate")
        time.sleep(0.05)


class UsbCsiInput:
    def __init__(self, path):
        self.path = path
        self._fd = None
        self._serial = None
        self._settings = None

    def open(self, device_id=None):
        if os.name == "posix":
            import termios
            import tty

            self._fd = _open_locked(self.path)
            try:
                if sys.platform == "darwin" and device_id:
                    selected = _recover_macos_port(self.path, device_id)
                    if selected is not None:
                        self.close()
                        self.path, self._fd = _reopen_macos_port(selected)
                self._settings = termios.tcgetattr(self._fd)
                tty.setraw(self._fd)
                termios.tcflush(self._fd, termios.TCIFLUSH)
            except BaseException:
                self.close()
                raise
        else:
            import serial

            self._serial = serial.Serial(port=None, timeout=0.1)
            self._serial.dtr = False
            self._serial.rts = False
            self._serial.port = self.path
            self._serial.open()

    def read(self, stop):
        while not stop.is_set():
            if self._fd is not None:
                if select.select([self._fd], [], [], 0.1)[0]:
                    chunk = os.read(self._fd, 65536)
                    if not chunk:
                        raise OSError("USB CSI port disconnected")
                    return chunk
            else:
                chunk = self._serial.read(max(1, self._serial.in_waiting))
                if chunk:
                    return chunk
        return b""

    def close(self):
        if self._fd is not None:
            import termios

            try:
                if self._settings is not None:
                    termios.tcsetattr(self._fd, termios.TCSANOW, self._settings)
            except (OSError, termios.error):
                pass  # A disconnected device cannot restore its TTY settings.
            finally:
                os.close(self._fd)
                self._fd = None
                self._settings = None
        if self._serial is not None:
            self._serial.close()
            self._serial = None

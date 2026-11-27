# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Read native USB Serial/JTAG without toggling the ESP reset lines."""

import os
import select


class UsbCsiInput:
    def __init__(self, path):
        self.path = path
        self._fd = None
        self._serial = None
        self._settings = None

    def open(self):
        if os.name == "posix":
            import fcntl
            import termios
            import tty

            self._fd = os.open(self.path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOCTTY)
            try:
                fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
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
        if self._serial is not None:
            self._serial.close()
            self._serial = None

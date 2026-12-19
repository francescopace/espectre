# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Pace collection markers independently of the live detector and CSI decoder."""

import multiprocessing
import socket
import sys
import time

from tools.home_assistant_addon.espectre_traffic_generator import (
    ExternalTrafficGenerator,
    configure_socket,
)


def _deadline_waiter():
    """Wait for an absolute monotonic deadline without accumulating sleep jitter."""
    if sys.platform != "darwin":
        def wait(deadline):
            remaining = deadline - time.monotonic_ns()
            if remaining > 0:
                time.sleep(remaining / 1_000_000_000)
        return wait

    import ctypes

    class Timebase(ctypes.Structure):
        _fields_ = [("numer", ctypes.c_uint32), ("denom", ctypes.c_uint32)]

    system = ctypes.CDLL(None)
    # An interactive collection should not inherit background timer coalescing.
    # This hint applies only to the sender thread; pacing still uses deadlines.
    qos_class_user_initiated = 0x19  # Darwin sys/qos.h
    system.pthread_set_qos_class_self_np(qos_class_user_initiated, 0)
    system.mach_absolute_time.restype = ctypes.c_uint64
    system.mach_wait_until.argtypes = [ctypes.c_uint64]
    tb = Timebase()
    if system.mach_timebase_info(ctypes.byref(tb)) != 0:
        raise RuntimeError("Cannot read the macOS monotonic timebase")
    start_ticks = system.mach_absolute_time()
    start_ns = time.monotonic_ns()

    def wait(deadline):
        ticks = start_ticks + (deadline - start_ns) * tb.denom // tb.numer
        system.mach_wait_until(ticks)
    return wait


def _send_markers(target, port, source_ip, rate, stop, sent, errors, ready):
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            configure_socket(sock, [target], source_ip)
            sock.connect((target, port))
            sock.setblocking(False)
            wait_until = _deadline_waiter()
            interval = max(1, round(1_000_000_000 / rate))
            deadline = time.monotonic_ns()
            ready.send(None)
            parent = multiprocessing.parent_process()
            next_parent_check = deadline
            while not stop.is_set():
                if deadline >= next_parent_check:
                    if not parent.is_alive():
                        break
                    next_parent_check = deadline + 1_000_000_000
                try:
                    sock.send(ExternalTrafficGenerator.PAYLOAD)
                    sent.value += 1
                except OSError:
                    errors.value += 1
                deadline += interval
                now = time.monotonic_ns()
                # Preserve absolute phase across ordinary timer jitter, but
                # skip missed periods after a long scheduling suspension.
                if now - deadline > max(20_000_000, 4 * interval):
                    deadline = now + interval
                if deadline > now:
                    if interval > 100_000_000:
                        stop.wait((deadline - now) / 1_000_000_000)
                    else:
                        wait_until(deadline)
    except (OSError, ValueError) as exc:
        ready.send(str(exc))
    finally:
        ready.close()


class CollectTrafficGenerator:
    TRAFFIC_MARKER = ExternalTrafficGenerator.TRAFFIC_MARKER

    def __init__(self, targets, *, port, rate_pps, source_ip):
        self._args = (targets[0], port, source_ip, rate_pps)
        self._ctx = multiprocessing.get_context("spawn")
        self._stop = self._ctx.Event()
        self._sent = self._ctx.Value("Q", 0)
        self._errors = self._ctx.Value("Q", 0)
        self._process = None

    @property
    def sent_packets(self):
        return self._sent.value

    @property
    def send_errors(self):
        return self._errors.value

    def start(self):
        if self._process is not None:
            return
        self._stop.clear()
        receive, ready = self._ctx.Pipe(duplex=False)
        try:
            self._process = self._ctx.Process(
                target=_send_markers, daemon=True,
                args=(*self._args, self._stop, self._sent, self._errors, ready),
            )
            self._process.start()
            ready.close()
            if not receive.poll(8):
                raise TimeoutError("UDP marker sender did not start")
            error = receive.recv()
            if error:
                raise OSError(error)
        except BaseException:
            self.stop()
            raise
        finally:
            ready.close()
            receive.close()

    def stop(self):
        self._stop.set()
        process = self._process
        if process is not None and process.pid is not None:
            process.join(timeout=2)
            if process.is_alive():
                process.terminate()
                process.join()
            process.close()
        self._process = None

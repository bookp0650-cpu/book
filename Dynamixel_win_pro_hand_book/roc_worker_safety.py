"""Opt-in ROC control channel independent of blocking motion RPCs.

Imports no motor driver. The worker remains the sole serial-port owner. Torque
off is a stop request, never itself proof that an axis has stopped moving.
"""
from __future__ import annotations

import json
import socket
import threading
import time


class GuardedBus:
    def __init__(self, bus, io_lock):
        self.bus, self.lock = bus, io_lock
        self.stopped = threading.Event()
        self.goals = {}

    def __getattr__(self, name):
        value = getattr(self.bus, name)
        if not callable(value):
            return value

        def call(*args, **kwargs):
            with self.lock:
                if name == "reopen_port":
                    raise RuntimeError("ROC serial reopen/retry prohibited")
                if self.stopped.is_set() and not (name.startswith("read_") or name == "disable_torque"):
                    raise RuntimeError("ROC stop latched; motor writes prohibited")
                try:
                    result = value(*args, **kwargs)
                    if name == "write_position":
                        self.goals[int(args[0])] = int(args[1])
                    return result
                except BaseException:
                    # Suppress the legacy helper's replay after an I/O error.
                    self.stopped.set()
                    raise
        return call


class RocSafetyServer:
    def __init__(self, path, bus: GuardedBus, axes: dict[str, int], configuration: dict):
        self.bus, self.axes = bus, axes
        self.configuration = configuration
        self.socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            self.socket.bind(path)
        except BaseException:
            self.socket.close()
            raise
        self.socket.listen(4)
        self.socket.settimeout(.2)
        self.closed = threading.Event()
        self.thread = threading.Thread(target=self._serve, daemon=True,
                                       name="dxl-roc-safety")

    def start(self):
        self.thread.start()

    def snapshot(self):
        result = {"observed_at_monotonic": time.monotonic(),
                  "stop_latched": self.bus.stopped.is_set(),
                  "configuration": self.configuration}
        with self.bus.lock:
            for name, axis in self.axes.items():
                result[name] = {
                    "position": int(self.bus.read_position(axis)),
                    "velocity": int(self.bus.read_velocity(axis)),
                    "torque_enabled": bool(self.bus.read_torque_enable(axis)),
                    "last_command_target": self.bus.goals.get(axis),
                }
        return result

    def stop(self):
        self.bus.stopped.set()  # latch before waiting for an in-flight serial read
        errors = []
        with self.bus.lock:
            for name in ("sp_rot", "sp_lin"):
                try:
                    self.bus.disable_torque(self.axes[name])
                    if self.bus.read_torque_enable(self.axes[name]) != 0:
                        raise RuntimeError(f"{name} torque remains enabled")
                except BaseException as exc:
                    errors.append(f"{name}: {exc}")
        return {"acknowledged": not errors, "errors": errors}

    def _serve(self):
        while not self.closed.is_set():
            try:
                conn, _ = self.socket.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            # A blocked snapshot cannot prevent accepting a stop request.
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def close(self):
        self.closed.set()
        self.socket.close()
        self.thread.join(timeout=1.)

    def _handle(self, conn):
        with conn:
            conn.settimeout(2.0)
            try:
                request = b""
                while not request.endswith(b"\n"):
                    chunk = conn.recv(1024)
                    if not chunk or len(request) + len(chunk) > 4096:
                        raise ValueError("invalid safety request")
                    request += chunk
                command = json.loads(request)["command"]
                if command == "stop":
                    data = self.stop()
                elif command == "snapshot":
                    data = self.snapshot()
                else:
                    raise ValueError("unknown safety request")
                response = {"ok": True, "data": data}
            except BaseException as exc:
                response = {"ok": False, "error": str(exc)}
            try:
                conn.sendall(json.dumps(response).encode() + b"\n")
            except OSError:
                pass


def request_safety(path, command, timeout_sec=2.0):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(timeout_sec)
        conn.connect(path)
        conn.sendall(json.dumps({"command": command}).encode() + b"\n")
        response = b""
        while not response.endswith(b"\n"):
            chunk = conn.recv(4096)
            if not chunk or len(response) + len(chunk) > 65536:
                raise RuntimeError("invalid worker safety response")
            response += chunk
    value = json.loads(response)
    if value.get("ok") is not True:
        raise RuntimeError(value.get("error", "worker safety request failed"))
    return value["data"]

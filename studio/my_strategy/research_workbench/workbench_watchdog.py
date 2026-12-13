"""Run the official local listener with a bounded restart budget, independent of its threads."""

from __future__ import annotations

import argparse
from http.client import HTTPConnection, HTTPException
import json
import logging
import os
import signal
import socket
import subprocess
import sys
import time
from uuid import uuid4


LOG = logging.getLogger(__name__)
HOST = "127.0.0.1"
INTERVAL_SECONDS = 15
FAILURE_LIMIT = 3


def _probe(port: int) -> dict:
    connection = HTTPConnection(HOST, port, timeout=5)
    try:
        connection.request("GET", "/api/health")
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError(f"HTTP {response.status}")
        result = json.loads(response.read(65536))
        if not isinstance(result, dict) or result.get("status") != "ready":
            raise ValueError("invalid health response")
        return result
    finally:
        connection.close()


def _stop(child: subprocess.Popen, identity: tuple[int, str] | None) -> None:
    """A Windows venv launcher may differ from the PID serving our per-launch nonce."""
    if identity and identity[0] != child.pid:
        from .latent_api import _process_token

        pid, token = identity
        if token and _process_token(pid) == token:
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                LOG.info("Listener already stopped")
    if child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=5)


def _run_once(port: int, options: list[str]) -> int:
    from .latent_api import _process_token

    # Refuse to adopt or terminate a service already present on the official port.
    with socket.socket() as check:
        if check.connect_ex((HOST, port)) == 0:
            LOG.error("Port %s already in use, refusing to take ownership", port)
            return 2
    instance = uuid4().hex
    command = [sys.executable, "-B", "-m", "my_strategy.research_workbench.cli",
               "serve", "--port", str(port), *options]
    child = subprocess.Popen(command, env={**os.environ, "KHQUANT_WATCHDOG_INSTANCE": instance},
                             stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    identity = None
    failures = 0
    LOG.info("Started launcher pid=%d port=%d", child.pid, port)
    try:
        while True:
            try:
                code = child.wait(timeout=INTERVAL_SECONDS)
                LOG.error("Workbench launcher exited with code %d", code)
                return 1
            except subprocess.TimeoutExpired:
                pass
            try:
                health = _probe(port)
                if health.get("instance_id") != instance or health.get("role") != "production":
                    LOG.error("Listener identity mismatch, stopping supervision")
                    return 2
                pid = health.get("pid")
                if type(pid) is not int or pid < 1 or not (token := _process_token(pid)):
                    raise ValueError("unknown listener process")
                if identity is None:
                    identity = (pid, token)
                    LOG.info("Verified listener pid=%d revision=%s", pid, health.get("revision"))
                if identity != (pid, token):
                    LOG.error("Listener PID changed unexpectedly")
                    return 2
                failures = 0
            except (OSError, ValueError, HTTPException) as error:
                failures += 1
                LOG.warning("Probe %d/%d failed: %s", failures, FAILURE_LIMIT, error)
                if failures >= FAILURE_LIMIT:
                    return 1
    finally:
        _stop(child, identity)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--port", type=int, choices=[8124], default=8124)
    parser.add_argument("--max-restarts", type=int, choices=range(11), default=3)
    args, options = parser.parse_known_args(argv)
    if "--no-scheduler" in options:
        parser.error("Read-only previews must use cli serve directly")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        for attempt in range(args.max_restarts + 1):
            if attempt:
                LOG.warning("Restart %d/%d", attempt, args.max_restarts)
                time.sleep(min(5 * attempt, 30))
            result = _run_once(args.port, options)
            if result != 1:
                return result
    except KeyboardInterrupt:
        return 0
    LOG.error("Restart budget exhausted, manual inspection required")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

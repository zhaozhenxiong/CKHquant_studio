from hashlib import sha256
from contextlib import ExitStack
import json
from socket import create_connection
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from my_strategy.research_workbench import cli


def test_release_serves_one_asset_snapshot_and_reports_checksums(tmp_path, monkeypatch):
    index = tmp_path / "index.html"
    index.write_bytes(b"first revision __KHQUANT_RELEASE__")
    raw_db = tmp_path / "raw.db"
    raw_db.touch()
    monkeypatch.setattr(cli, "WEB_ROOT", tmp_path)
    monkeypatch.setattr(cli, "STATIC", {"/": ("index.html", "text/html; charset=utf-8")})
    monkeypatch.setattr(cli, "raw_db_path", lambda: raw_db)
    assets, release = cli._release_snapshot()
    index.write_bytes(b"next revision")

    with cli.WorkbenchHTTPServer(("127.0.0.1", 0), cli.WorkbenchHandler) as server:
        server.assets = assets
        server.release = release
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            address = f"http://127.0.0.1:{server.server_port}"
            with urlopen(f"{address}/api/health", timeout=5) as response:
                health = json.load(response)
                assert response.headers["X-KHQuant-Release"] == health["release_id"]
            with urlopen(f"{address}/", timeout=5) as response:
                content = response.read()
                assert response.headers["X-KHQuant-Release"] == health["release_id"]
                assert content == b"first revision " + health["release_id"].encode("ascii")
                assert sha256(content).hexdigest() == health["assets"]["/"]
            assert health["raw_db"] == str(raw_db)
            stale = Request(f"{address}/api/data/updates", method="POST", data=b"{}",
                            headers={"X-KHQuant-Release": "older-page", "Content-Type": "application/json"})
            with pytest.raises(HTTPError) as denied:
                urlopen(stale, timeout=5)
            assert denied.value.code == 409
            assert json.load(denied.value)["code"] == "stale_release"
        finally:
            server.shutdown()
            worker.join(timeout=5)


def test_browser_asset_burst_is_accepted_while_listener_is_busy():
    with cli.WorkbenchHTTPServer(("127.0.0.1", 0), cli.WorkbenchHandler) as server, ExitStack() as pending:
        for _ in range(16):
            pending.enter_context(create_connection(server.server_address, timeout=1))

"""Atomic content writes remain valid when two workers publish the same artifact."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from threading import Barrier

import pytest

from my_strategy.storage.artifact_store import _write_content_addressed


def test_same_content_can_be_published_concurrently_without_shared_temporary_files(tmp_path, monkeypatch):
    payload = b"identical bytes from separate research workers"
    digest = sha256(payload).hexdigest()
    ready = Barrier(2)
    replace = Path.replace

    def simultaneous_replace(path, target):
        if path.suffix == ".tmp":
            ready.wait(timeout=5)
        return replace(path, target)

    monkeypatch.setattr(Path, "replace", simultaneous_replace)
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(_write_content_addressed, tmp_path, payload, digest, "json") for _ in range(2)]
        paths = [future.result(timeout=10) for future in futures]
    assert paths[0] == paths[1] and paths[0].read_bytes() == payload
    assert not list(tmp_path.rglob("*.tmp"))


@pytest.mark.parametrize("other", [b"same", b"different", None])
def test_concurrent_publication_checks_delayed_destination(tmp_path, monkeypatch, other):
    payload = b"same"
    digest = sha256(payload).hexdigest()
    reads = []
    read = Path.read_bytes

    def conflict(path, target):
        if other is not None:
            target.write_bytes(other)
        raise PermissionError("rename conflict")

    def delay(path):
        if path.suffix == ".json" and not reads:
            reads.append(path)
            raise FileNotFoundError("concurrent rename not yet visible")
        return read(path)

    monkeypatch.setattr(Path, "replace", conflict)
    monkeypatch.setattr(Path, "read_bytes", delay)
    if other == payload:
        assert _write_content_addressed(tmp_path, payload, digest, "json").read_bytes() == payload
    else:
        with pytest.raises(PermissionError, match="rename conflict"):
            _write_content_addressed(tmp_path, payload, digest, "json")
        if other is not None:
            assert read(reads[0]) == other
    assert not list(tmp_path.rglob("*.tmp"))

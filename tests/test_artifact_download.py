"""Per-file data download, manifest integrity and existing-user-file protection."""
import copy
import hashlib
import io
import json

import pytest

from mace.cli import download_artifacts as download


CONTENT = b"synthetic fixture"


def manifest():
    return {
        "schema_version": 1, "repo_id": download.REPO_ID,
        "files": [{"group": "paper", "path": "results/example.csv",
                   "local_path": "results/paper/example.csv", "bytes": len(CONTENT),
                   "sha256": hashlib.sha256(CONTENT).hexdigest()}],
    }


def test_manifest_integrity():
    raw = json.dumps(manifest()).encode()
    assert download.load_manifest(raw, hashlib.sha256(raw).hexdigest()) == manifest()
    with pytest.raises(ValueError, match="manifest SHA"):
        download.load_manifest(raw, "0" * 64)


def test_download_and_verified_reuse(tmp_path, monkeypatch):
    monkeypatch.setattr(download, "get_manifest", manifest)
    calls = []
    def open_url(url, timeout):
        calls.append(url)
        return io.BytesIO(CONTENT)
    monkeypatch.setattr(download.urllib.request, "urlopen", open_url)
    report = download.fetch("paper", tmp_path)
    assert report["verified_files"] == 1 and report["downloaded_files"] == 1
    assert (tmp_path / "results/paper/example.csv").read_bytes() == CONTENT
    assert calls == [download.BASE_URL + "/results/example.csv"]
    report = download.fetch("paper", tmp_path)
    assert report["reused_files"] == 1 and len(calls) == 1
    assert not list(tmp_path.rglob("*.zip"))


@pytest.mark.parametrize("path", ["../outside", "/absolute", "C:/outside", "data\\escape", "", "./file"])
def test_manifest_path_safety(tmp_path, path):
    value = manifest()
    value["files"][0]["local_path"] = path
    with pytest.raises(ValueError, match="Unsafe"):
        download.plan_download(value, "paper", tmp_path)


def test_remote_path_and_duplicate_destinations(tmp_path):
    value = manifest()
    value["files"][0]["path"] = "../outside"
    with pytest.raises(ValueError, match="Unsafe"):
        download.plan_download(value, "paper", tmp_path)
    value = manifest()
    value["files"].append(copy.deepcopy(value["files"][0]))
    with pytest.raises(ValueError, match="Duplicate"):
        download.plan_download(value, "paper", tmp_path)


def test_corruption_and_existing_data_are_rejected(tmp_path, monkeypatch):
    plan = download.plan_download(manifest(), "paper", tmp_path)
    monkeypatch.setattr(download.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(b"corrupt"))
    with pytest.raises(ValueError, match="checksum"):
        download.download_one(plan[0])
    assert not plan[0][1].exists()
    assert not list(tmp_path.rglob("*.partial"))
    plan[0][1].write_bytes(b"user changes")
    with pytest.raises(FileExistsError):
        download.plan_download(manifest(), "paper", tmp_path)


def test_unknown_artifact_group(tmp_path):
    with pytest.raises(ValueError, match="Unknown"):
        download.plan_download(manifest(), "invalid", tmp_path)

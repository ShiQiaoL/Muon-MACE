import hashlib
from pathlib import Path
import zipfile

import pytest

from mace.cli.download_artifacts import extract_verified


def bundle(path, name="data/example.txt", content=b"synthetic fixture"):
    with zipfile.ZipFile(path, "w") as stream:
        # ZipInfo normalizes backslashes on Windows; explicitly retain the
        # malicious member name so the same security test runs on both OSes.
        info = zipfile.ZipInfo()
        info.filename = name
        stream.writestr(info, content)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_verified_extraction_and_idempotence(tmp_path):
    archive, output = tmp_path / "test.zip", tmp_path / "out"
    digest = bundle(archive)
    assert extract_verified(archive, output, digest) == 1
    assert extract_verified(archive, output, digest) == 1
    assert (output / "data/example.txt").read_bytes() == b"synthetic fixture"


@pytest.mark.parametrize("name", ["../outside", "/absolute", "C:/outside", "data\\escape"])
def test_archive_path_safety(tmp_path, name):
    archive = tmp_path / "test.zip"
    digest = bundle(archive, name=name)
    with pytest.raises(ValueError, match="Unsafe"):
        extract_verified(archive, tmp_path / "out", digest)


def test_bad_hash_and_existing_data_are_rejected(tmp_path):
    archive, output = tmp_path / "test.zip", tmp_path / "out"
    digest = bundle(archive)
    with pytest.raises(ValueError, match="SHA-256"):
        extract_verified(archive, output, "0" * 64)
    extract_verified(archive, output, digest)
    (output / "data/example.txt").write_text("user changes")
    with pytest.raises(FileExistsError):
        extract_verified(archive, output, digest)

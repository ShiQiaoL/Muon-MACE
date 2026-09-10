"""Download, verify, and safely extract the public OFF training/test archives."""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
import urllib.request
from pathlib import Path


FILES = {
    "train": {
        "url": "https://api.repository.cam.ac.uk/server/api/core/bitstreams/b185b5ab-91cf-489a-9302-63bfac42824a/content",
        "archive": "train_large_neut_no_bad_clean.tar.gz",
        "archive_md5": "882f32ecdfaf0065025f0f3cd8010d86",
        "member": "train_large_neut_no_bad_clean.xyz",
        "member_sha256": "a51e4980b4996d26b4470739ea03938a0498a814975021450b703d51e1c3bc08",
    },
    "test": {
        "url": "https://api.repository.cam.ac.uk/server/api/core/bitstreams/cb8351dd-f09c-413f-921c-67a702a7f0c5/content",
        "archive": "test_large_neut_all.tar.gz",
        "archive_md5": "bf1f7c7ff1714e6ac6af2cdc642a130a",
        "member": "test_large_neut_all.xyz",
        "member_sha256": "c65a7fcf9140fb127ccc6cc7fce243ab5052665a8741516cde143592a319745e",
    },
}


def digest(path: Path, algorithm: str) -> str:
    value = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def fetch_one(name: str, output_dir: Path) -> dict[str, object]:
    spec = FILES[name]
    output_dir.mkdir(parents=True, exist_ok=True)
    archive = output_dir / str(spec["archive"])
    if not archive.is_file():
        partial = archive.with_suffix(archive.suffix + ".partial")
        urllib.request.urlretrieve(str(spec["url"]), partial)
        partial.replace(archive)
    if digest(archive, "md5") != spec["archive_md5"]:
        raise ValueError(f"MD5 mismatch for {archive.name}")
    output = output_dir / str(spec["member"])
    with tarfile.open(archive, "r:gz") as bundle:
        member = bundle.getmember(str(spec["member"]))
        if not member.isfile() or Path(member.name).name != member.name:
            raise ValueError(f"unsafe or unexpected archive member: {member.name}")
        source = bundle.extractfile(member)
        if source is None:
            raise ValueError(f"cannot read archive member: {member.name}")
        with output.open("wb") as target:
            for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
                target.write(chunk)
    if digest(output, "sha256") != spec["member_sha256"]:
        output.unlink(missing_ok=True)
        raise ValueError(f"SHA-256 mismatch for extracted {output.name}")
    return {"dataset": name, "archive": archive.name, "output": output.name, "verified": True}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["train", "test", "both"], default="both")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    names = list(FILES) if args.dataset == "both" else [args.dataset]
    print(json.dumps([fetch_one(name, args.output_dir) for name in names], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

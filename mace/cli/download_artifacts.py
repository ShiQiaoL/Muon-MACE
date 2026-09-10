"""Download versioned scientific artifacts from Hugging Face, with SHA-256 checks."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import urllib.request
import zipfile


REPO_ID = "shiqiao123/Muon-MACE-data"
REVISION = "c10dd8e36c6cc6040d90ef0636c2c459a4ef1ff8"
ARTIFACTS = {
    "paper": {
        "filename": "paper-artifacts-v0.2.0.zip",
        "sha256": "36306d30ff653ffd5a1c08104fe68d4958857eceeabb4806bcbeef1203886170",
    },
    "selector": {
        "filename": "muon-mace-selector-cache-v0.1.0.zip",
        "sha256": "7aea8e19c79c13955957eee48d35f2fc18701cfc81b792a6fbe40c17ae638bf7",
    },
}


def sha256(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def extract_verified(archive: Path, output_dir: Path, expected: str) -> int:
    """Reject corruption, path traversal, symlinks and conflicting existing files."""
    if sha256(archive) != expected:
        raise ValueError(f"SHA-256 mismatch: {archive.name}")
    root = output_dir.resolve()
    with zipfile.ZipFile(archive) as bundle:
        planned = []
        seen = set()
        for member in bundle.infolist():
            path = PurePosixPath(member.filename)
            if (path.is_absolute() or ".." in path.parts or "\\" in member.orig_filename
                    or ":" in member.filename or (member.external_attr >> 16) & 0o170000 == 0o120000):
                raise ValueError(f"Unsafe archive member: {member.filename}")
            target = (root / member.filename).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"Archive member escapes destination: {member.filename}")
            if member.is_dir():
                continue
            if target in seen:
                raise ValueError(f"Duplicate archive member: {member.filename}")
            seen.add(target)
            if target.exists() and hashlib.sha256(bundle.read(member)).hexdigest() != sha256(target):
                raise FileExistsError(f"Refusing to overwrite different content: {target}")
            planned.append((member, target))
        for member, target in planned:
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(member) as source, target.open("xb") as dest:
                for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
                    dest.write(chunk)
    return len(planned)


def fetch(kind: str, output_dir: Path) -> dict:
    spec = ARTIFACTS[kind]
    output_dir.mkdir(parents=True, exist_ok=True)
    archive = output_dir / spec["filename"]
    url = f"https://huggingface.co/datasets/{REPO_ID}/resolve/{REVISION}/{spec['filename']}"
    if not archive.exists():
        partial = archive.with_suffix(".zip.partial")
        urllib.request.urlretrieve(url, partial)
        if sha256(partial) != spec["sha256"]:
            raise ValueError(f"Downloaded archive checksum mismatch: {partial}")
        partial.replace(archive)
    count = extract_verified(archive, output_dir, spec["sha256"])
    report = {"artifact": kind, "repo_id": REPO_ID, "revision": REVISION,
              "sha256": spec["sha256"], "extracted_files": count, "output_dir": str(output_dir.resolve())}
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", choices=ARTIFACTS, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    fetch(args.artifact, args.output_dir)


if __name__ == "__main__":
    main()

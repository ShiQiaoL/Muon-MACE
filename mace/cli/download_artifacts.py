"""Download individual versioned dataset files from Hugging Face with checksums."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path, PurePosixPath
import tempfile
import urllib.parse
import urllib.request


REPO_ID = "shiqiao123/Muon-MACE-data"
REVISION = "095d9c3cb34dd033f34f55726a7094a45e0e2d4c"
MANIFEST_SHA256 = "86907c98d5e99d707e01e3eed38f8d91ba3292b253fd53515498c0424c8d5843"
ARTIFACTS = ("paper", "selector")
BASE_URL = f"https://huggingface.co/datasets/{REPO_ID}/resolve/{REVISION}"


def sha256(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def load_manifest(content: bytes, expected: str = MANIFEST_SHA256) -> dict:
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError("Dataset manifest SHA-256 mismatch")
    manifest = json.loads(content)
    if manifest.get("schema_version") != 1 or manifest.get("repo_id") != REPO_ID:
        raise ValueError("Unsupported dataset manifest")
    return manifest


def get_manifest() -> dict:
    with urllib.request.urlopen(BASE_URL + "/manifest.json", timeout=60) as response:
        return load_manifest(response.read())


def safe_relative_path(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if (not value or path.is_absolute() or ".." in path.parts or "\\" in value
            or ":" in value or str(path) == "." or str(path) != value):
        raise ValueError(f"Unsafe manifest path: {value}")
    return path


def plan_download(manifest: dict, kind: str, output_dir: Path) -> list[tuple[dict, Path]]:
    if kind not in ARTIFACTS:
        raise ValueError(f"Unknown artifact group: {kind}")
    root = output_dir.resolve()
    plan, seen = [], set()
    for item in manifest["files"]:
        if item["group"] != kind:
            continue
        safe_relative_path(item["path"])
        local = safe_relative_path(item["local_path"])
        target = (root / str(local)).resolve()
        if not target.is_relative_to(root):
            raise ValueError(f"Manifest target escapes destination: {item['local_path']}")
        if target in seen:
            raise ValueError(f"Duplicate manifest target: {item['local_path']}")
        seen.add(target)
        if not isinstance(item["bytes"], int) or item["bytes"] < 0:
            raise ValueError("Invalid manifest file size")
        if (not isinstance(item["sha256"], str) or len(item["sha256"]) != 64
                or any(c not in "0123456789abcdef" for c in item["sha256"])):
            raise ValueError("Invalid manifest file hash")
        if target.exists() and (target.stat().st_size != item["bytes"] or sha256(target) != item["sha256"]):
            raise FileExistsError(f"Refusing to overwrite different content: {target}")
        plan.append((item, target))
    if not plan:
        raise ValueError(f"No files for artifact group: {kind}")
    return plan


def download_one(entry: tuple[dict, Path]) -> bool:
    """Return True for a downloaded file, False for a verified cached file."""
    item, target = entry
    if target.exists():
        if target.stat().st_size == item["bytes"] and sha256(target) == item["sha256"]:
            return False
        raise FileExistsError(f"Refusing to overwrite different content: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    url = BASE_URL + "/" + urllib.parse.quote(item["path"], safe="/")
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix="." + target.name,
                                     suffix=".partial", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with urllib.request.urlopen(url, timeout=60) as response, temporary.open("wb") as dest:
            for chunk in iter(lambda: response.read(8 * 1024 * 1024), b""):
                dest.write(chunk)
        if temporary.stat().st_size != item["bytes"] or sha256(temporary) != item["sha256"]:
            raise ValueError(f"Downloaded file checksum mismatch: {item['path']}")
        if target.exists():
            if sha256(target) != item["sha256"]:
                raise FileExistsError(f"Destination changed during download: {target}")
            return False
        temporary.replace(target)
        return True
    finally:
        temporary.unlink(missing_ok=True)


def fetch(kind: str, output_dir: Path) -> dict:
    manifest = get_manifest()
    plan = plan_download(manifest, kind, output_dir)
    with ThreadPoolExecutor(max_workers=4) as pool:
        downloaded = sum(pool.map(download_one, plan))
    report = {
        "artifact": kind, "repo_id": REPO_ID, "revision": REVISION,
        "manifest_sha256": MANIFEST_SHA256, "verified_files": len(plan),
        "downloaded_files": downloaded, "reused_files": len(plan) - downloaded,
        "total_bytes": sum(item["bytes"] for item, _ in plan),
        "output_dir": str(output_dir.resolve()),
    }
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

"""Check tracked files: scientific arrays, tables and model weights belong on HF."""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
files = subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True).splitlines()
forbidden_extensions = {".npy", ".npz", ".csv", ".h5", ".hdf5", ".xyz", ".extxyz", ".model", ".pt", ".pth", ".safetensors", ".zip"}
bad = [name for name in files if Path(name).suffix.lower() in forbidden_extensions
       or name.startswith(("results/paper/", "tests/data/")) or "/data/" in name and name.startswith("figures/")]
if bad:
    raise SystemExit("Scientific artifacts must be hosted on Hugging Face:\n" + "\n".join(bad))
print(f"PASS: {len(files)} tracked paths; no dataset arrays, result tables or model weights")

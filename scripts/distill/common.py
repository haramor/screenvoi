"""Shared helpers for the Tinker distillation pilot: credentials, clients, hashing, run records.

Credentials: the Tinker key is read from ~/.config/tinker/api_key (or $TINKER_API_KEY_FILE) and
passed to the client directly; it is never printed, logged or written to a record.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
os.environ.setdefault("TINKER_TELEMETRY", "0")


def api_key():
    path = Path(os.environ.get("TINKER_API_KEY_FILE", "~/.config/tinker/api_key")).expanduser()
    if not path.exists():
        raise SystemExit(f"Tinker key file missing: {path}")
    return path.read_text().strip()


def service_client(purpose):
    import tinker
    return tinker.ServiceClient(api_key=api_key(), user_metadata={"project": "voi-distill-pilot", "purpose": purpose})


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode()).hexdigest()


def versions():
    out = {"python": sys.version.split()[0]}
    for p in ("tinker", "tml-renderers", "torch", "numpy", "scipy"):
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            out[p] = None
    return out


def git_commit():
    try:
        sha = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", "voi_bench", "scripts"],
                               capture_output=True, text=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except OSError:
        return None


def source_sha256():
    files = sorted((REPO / "voi_bench").rglob("*.py")) + sorted((REPO / "scripts" / "distill").rglob("*.py"))
    return hashlib.sha256(b"".join(p.read_bytes() for p in files)).hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def append_status(run_dir, line):
    """Append a timestamped line to <run_dir>/STATUS.md (a resumable progress log)."""
    with open(Path(run_dir) / "STATUS.md", "a") as f:
        f.write(f"- {time.strftime('%Y-%m-%d %H:%M')} {line}\n")


def cost_usd(tokens, prices):
    """tokens: {prefill, sample, train}; prices: USD per million tokens (same keys)."""
    return sum(tokens.get(k, 0) * prices.get(k, 0) for k in tokens) / 1e6

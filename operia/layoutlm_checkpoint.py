"""Pin and verify public Microsoft LayoutLM files without executing remote code."""
import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from operia.dataset import write_json

REPO = "microsoft/layoutlm-base-uncased"
ORIGIN = "https://huggingface.co"
OUT = Path("reports/session09")
PIN = OUT / "checkpoint.json"
MODEL_DIR = Path("data/layoutlm-checkpoint")
WEIGHTS = ("model.safetensors", "pytorch_model.bin")
OPTIONAL = ("README.md", "LICENSE", "LICENSE.txt", "tokenizer_config.json", "special_tokens_map.json", "tokenizer.json")


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_url(url):
    with urlopen(url, timeout=35) as response:
        return json.load(response)


def download(url, path, expected=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        pending = Path(temporary.name)
        try:
            with urlopen(url, timeout=120) as response:
                shutil.copyfileobj(response, temporary, length=1024*1024)
            temporary.flush()
            actual = checksum(pending)
            if expected and actual != expected:
                raise ValueError(f"Checkpoint checksum mismatch for {path.name}")
            os.replace(pending, path)
        finally:
            pending.unlink(missing_ok=True)
    return actual


def pin(revision="main"):
    info = read_url(f"{ORIGIN}/api/models/{REPO}/revision/{revision}?blobs=true")
    sha = info.get("sha", "")
    if not re.fullmatch(r"[a-f0-9]{40}", sha):
        raise ValueError("Model Hub did not return a full immutable revision")
    if revision != "main" and sha != revision:
        raise ValueError("Checkpoint resolver returned a different revision")
    files = {item["rfilename"]: item for item in info["siblings"]}
    weight = next((name for name in WEIGHTS if name in files), None)
    if not weight:
        raise ValueError("No supported single-file weight artifact")
    selected = [weight, "config.json", "vocab.txt", *(name for name in OPTIONAL if name in files)]
    lock = dict(repository=REPO, revision=sha, weight=weight,
                card_license=(info.get("cardData") or {}).get("license"),
                card_datasets=(info.get("cardData") or {}).get("datasets"), files={})
    for name in selected:
        url = f"{ORIGIN}/{REPO}/resolve/{sha}/{name}"
        entry = files[name]
        object_sha = (entry.get("lfs") or {}).get("sha256")
        if name == weight and not object_sha:
            raise ValueError("The Model Hub did not provide an upstream SHA-256 for the weight file")
        dest = MODEL_DIR / sha / name
        if name == weight:
            acquired, size = object_sha, entry["size"]
        else:
            acquired = download(url, dest, object_sha)
            size = dest.stat().st_size
        lock["files"][name] = dict(url=url, sha256=acquired, bytes=size, upstream_lfs_sha256=object_sha)
    write_json(PIN, lock)
    return lock


def restore(*, include_weights=True):
    if not PIN.is_file():
        raise FileNotFoundError("Checkpoint is unpinned. Run python -m operia.layoutlm_checkpoint pin first.")
    locked = json.loads(PIN.read_text())
    revision = locked["revision"]
    if locked["repository"] != REPO or not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("Unexpected checkpoint identity")
    if locked["weight"] not in WEIGHTS:
        raise ValueError("Unsupported weight type")
    directory = MODEL_DIR / revision
    if not {"config.json", "vocab.txt", locked["weight"]} <= locked["files"].keys():
        raise ValueError("Incomplete checkpoint pin")
    for name, entry in locked["files"].items():
        if name == locked["weight"] and not include_weights:
            continue
        if name not in (*WEIGHTS, "config.json", "vocab.txt", *OPTIONAL):
            raise ValueError("Unexpected checkpoint artifact")
        expected_url = f"{ORIGIN}/{REPO}/resolve/{revision}/{name}"
        dest = directory / name
        if not dest.exists():
            download(expected_url, dest, entry["sha256"])
        if dest.stat().st_size != entry["bytes"] or checksum(dest) != entry["sha256"]:
            raise ValueError(f"Checkpoint size or digest mismatch for {name}")
    return locked, directory


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("pin", "download"))
    parser.add_argument("--revision", default="main")
    args = parser.parse_args()
    try:
        if args.command == "pin":
            lock = pin(args.revision)
        else:
            lock, _ = restore()
    except URLError as exc:
        parser.exit(1, f"Checkpoint download failed: {exc.reason}\n")
    print(lock["repository"], lock["revision"], lock["weight"])


if __name__ == "__main__":
    main()

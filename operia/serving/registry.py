"""Verify trusted local serving releases before deserializing model artifacts."""
import argparse
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / "reports/session13/registry"
ARTIFACTS = (
    "reports/session11/frozen_models/logistic.joblib",
    "reports/session11/frozen_models/logistic_transform.json",
    "reports/session11/frozen_models/policies.json",
    "reports/session13/ocr.json",
)


def release(version=None):
    version = version or os.getenv("OPERIA_MODEL_VERSION") or (REGISTRY / "active").read_text().strip()
    if not re.fullmatch(r"[a-z0-9][a-z0-9.-]{0,63}", version):
        raise ValueError("Invalid release identifier")
    manifest = json.loads((REGISTRY / f"{version}.json").read_text())
    if (manifest["version"] != version or manifest["contract_version"] != 1
            or manifest["artifact_model"] != "logistic" or set(manifest["sha256"]) != set(ARTIFACTS)
            or manifest["review_required"] is not True):
        raise ValueError("Incompatible release")
    for filename, expected in manifest["sha256"].items():
        if hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() != expected:
            raise ValueError("Serving artifact integrity check failed")
    return manifest


def activate(version):
    manifest = release(version)
    with tempfile.NamedTemporaryFile(mode="w", dir=REGISTRY, delete=False) as pointer:
        pointer.write(manifest["version"] + "\n")
    os.replace(pointer.name, REGISTRY / "active")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("verify", "activate"))
    parser.add_argument("version", nargs="?")
    args = parser.parse_args()
    if args.action == "activate":
        if args.version is None:
            parser.error("activate requires a version")
        activate(args.version)
    else:
        print(release(args.version)["version"])

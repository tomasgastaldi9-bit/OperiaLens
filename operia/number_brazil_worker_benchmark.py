"""Replay the opt-in Brazil pilot through real HTTP and forked OCR workers."""
import argparse
import hashlib
import json
import os
import secrets
import socket
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryFile
from time import perf_counter, sleep

import httpx
from PIL import Image

from operia.number_brazil_benchmark import PROFILES, ROOT, TYPES, fixture, result
from operia.number_locale_benchmark import png
from operia.number_pilot_cases import SCENARIOS, make_image

LIMIT_MS = 25000


def extra_jpeg(data, *, scale=.53, quality=32):
    with Image.open(BytesIO(data)) as image:
        small = image.resize(tuple(round(edge * scale) for edge in image.size), Image.Resampling.LANCZOS)
        output = BytesIO()
        small.save(output, format="JPEG", quality=quality)
        return output.getvalue()


def samples(public_root, layouts):
    tasks = []
    for kind in TYPES:
        for layout in layouts:
            for profile in (*PROFILES, "jpeg_heavy"):
                image, truth = fixture(kind, layout, "clean" if profile == "jpeg_heavy" else profile)
                if profile == "jpeg_heavy":
                    image = extra_jpeg(image)
                    truth.update(id=f"{kind}-{layout}-{profile}", profile=profile)
                tasks.append((image, truth))
    manifest = json.loads((ROOT / "reports/ml_v4/invoice_number_locale_public.json").read_text())
    for kind in TYPES:
        truth = next(item for item in manifest if item["id"] == f"sped-da-{kind}")
        image = (public_root / truth["path"]).read_bytes()
        if hashlib.sha256(image).hexdigest() != truth["sha256"]:
            raise ValueError(f"Unexpected public fixture {truth['id']}")
        tasks.append((image, dict(truth, kind=kind, profile="public", access=[])))
    for serial, scenario in enumerate(SCENARIOS):
        image = png(make_image(f"INV-{91320+serial}", scenario, serial))
        tasks.append((image, dict(id=f"en-{scenario}", kind="control", profile="english",
                                  layout="english_pilot", number=None, box=None, access=[])))
    if len({hashlib.sha256(image).hexdigest() for image, _ in tasks}) != len(tasks):
        raise ValueError("Repeated benchmark input")
    return tasks


@contextmanager
def server(enabled, *, jpeg_confirmation=False, root=ROOT):
    token = secrets.token_urlsafe(24)
    env = {
        **os.environ, "OPERIA_API_TOKEN": token, "OPERIA_WORKERS": "2", "OPERIA_SHADOW": "0",
        "OPERIA_REVIEW_DATE_REREAD": "0", "OPERIA_REVIEW_NUMBER_AGREEMENT": "0",
        "OPERIA_REVIEW_NUMBER_LABEL": "1", "OPERIA_REVIEW_NUMBER_HEADER": "1",
        "OPERIA_REVIEW_NUMBER_BRAZIL": str(int(enabled)),
        "OPERIA_REVIEW_NUMBER_BRAZIL_JPEG": str(int(jpeg_confirmation)),
    }
    with socket.socket() as listener, TemporaryFile(mode="w+t") as log:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        fd = listener.fileno()
        process = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "operia.serving.api:app", "--fd", str(fd),
             "--log-level", "warning", "--no-access-log"],
            cwd=root, env=env, pass_fds=(fd,), stdout=log, stderr=log,
        )
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=28, trust_env=False,
                              headers={"Authorization": f"Bearer {token}"}) as client:
                deadline = perf_counter() + 25
                while perf_counter() < deadline and process.poll() is None:
                    try:
                        response = client.get("/ready", timeout=.5)
                        if response.is_success:
                            config = response.json()
                            if config["workers"] != 2 or config["number_brazil_recovery"] is not enabled:
                                raise RuntimeError("Unexpected worker configuration")
                            break
                    except httpx.TransportError:
                        pass
                    sleep(.1)
                else:
                    log.seek(0)
                    raise RuntimeError("Serving process did not become ready\n" + log.read()[-2000:])
                yield client
        finally:
            process.terminate()
            try:
                process.wait(timeout=6)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def request(task, *, client):
    content, _ = task
    start = perf_counter()
    try:
        response = client.post("/v1/extract?route=ocr", content=content,
                               headers={"Content-Type": "application/octet-stream"})
        fields = response.json()["fields"] if response.status_code == 200 else None
        status = response.status_code
    except httpx.TransportError:
        fields, status = None, "transport_error"
    return dict(status=status, wall_ms=round((perf_counter() - start)*1000, 2), fields=fields)


def measure(task, before, after):
    data, truth = task
    rows = {}
    other_changed = False
    existing_changed = False
    previously_blank = False
    for stage, response in (("before", before), ("after", after)):
        fields = response["fields"]
        rows[stage] = {key: response[key] for key in ("status", "wall_ms")}
        if fields is None:
            continue
        item = fields["invoice_number"]
        candidate = {"value": item["value"], "box": item["evidence_box"]} if item["value"] is not None else None
        rows[stage].update(result(candidate, truth))
    if before["fields"] is not None and after["fields"] is not None:
        a, b = before["fields"], after["fields"]
        previously_blank = a["invoice_number"]["value"] is None
        existing_changed = not previously_blank and a["invoice_number"] != b["invoice_number"]
        other_changed = any(a[field] != b[field] for field in a if field != "invoice_number")
    return dict(id=truth["id"], kind=truth["kind"], profile=truth["profile"], layout=truth["layout"],
                sha256=hashlib.sha256(data).hexdigest(), expected=truth["number"] is not None, **rows,
                new=previously_blank and rows["after"].get("suggested", False),
                existing_changed=existing_changed, other_changed=other_changed)


def summarize(rows):
    totals = dict(
        documents=len(rows), expected=sum(row["expected"] for row in rows),
        gained=sum(row["new"] and row["after"]["correct"] for row in rows),
        wrong_new=sum(row["new"] and not row["after"]["correct"] for row in rows),
        access_keys_new=sum(row["new"] and row["after"]["access_key"] for row in rows),
        cuts_new=sum(row["new"] and row["profile"].endswith("_cut") for row in rows),
        existing_changed=sum(row["existing_changed"] for row in rows),
        other_changed=sum(row["other_changed"] for row in rows),
    )
    for stage in ("before", "after"):
        timings = sorted(row[stage]["wall_ms"] for row in rows)
        totals[stage] = dict(
            p95_ms=timings[(95 * len(timings) + 99)//100 - 1], max_ms=timings[-1],
            failed_requests=sum(row[stage]["status"] != 200 for row in rows),
            over_limit=sum(time > LIMIT_MS for time in timings),
            correct_numbers=sum(row["expected"] and row[stage].get("correct", False) for row in rows),
        )
    return totals


def run(public_root, smoke=False):
    tasks = samples(public_root, (0,) if smoke else (4, 5, 6))
    runs = []
    for enabled in (False, True):
        with server(enabled) as client, ThreadPoolExecutor(max_workers=2) as pool:
            runs.append(list(pool.map(partial(request, client=client), tasks)))
    rows = [measure(*record) for record in zip(tasks, *runs, strict=True)]
    profiles = {profile: summarize([row for row in rows if row["profile"] == profile])
                for profile in dict.fromkeys(row["profile"] for row in rows)}
    kinds = {kind: summarize([row for row in rows if row["kind"] == kind]) for kind in (*TYPES, "control")}
    total = summarize(rows)
    gate_failures = [key for key in ("wrong_new", "access_keys_new", "cuts_new", "existing_changed", "other_changed")
                     if total[key]]
    gate_failures.extend(f"{stage}_{key}" for stage in ("before", "after") for key in ("failed_requests", "over_limit")
                         if total[stage][key])
    if profiles["public"]["after"]["correct_numbers"] != 2:
        gate_failures.append("public_recovery")
    if any(kinds[kind]["gained"] < 3 for kind in TYPES):
        gate_failures.append("synthetic_recovery")
    if total["after"]["p95_ms"] > 5000:
        gate_failures.append("pilot_latency")
    return dict(total=total, by_kind=kinds, by_profile=profiles, documents=rows, gate_failures=gate_failures)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = run(args.public_root, args.smoke)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if args.check and report["gate_failures"]:
        raise SystemExit(", ".join(report["gate_failures"]))

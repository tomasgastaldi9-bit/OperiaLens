"""Bounded CPU load test for a dedicated local Operia API instance."""
import argparse
import json
import math
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from operia.session12_fixtures import digital, scanned


def measurements(base, headers, corpus, clients, count):
    def extract(i):
        start = perf_counter()
        try:
            request = Request(f"{base}/v1/extract", data=corpus[i % len(corpus)], headers=headers)
            with urlopen(request, timeout=30) as result:
                status = result.status
                assert json.load(result)["review_required"] is True
        except HTTPError as error:
            status = error.code
            error.close()
        return status, (perf_counter() - start) * 1000

    beginning = perf_counter()
    with ThreadPoolExecutor(max_workers=clients) as pool:
        results = list(pool.map(extract, range(count)))
    duration = perf_counter() - beginning
    statuses = Counter(status for status, _ in results)
    ok = sorted(ms for status, ms in results if status == 200)
    return dict(clients=clients, requests=count, statuses=statuses, elapsed_s=round(duration, 3),
                accepted_per_second=round(len(ok) / duration, 3),
                successful_client_ms={f"p{p}": round(ok[math.ceil(len(ok) * p / 100)-1], 2)
                                      for p in (50, 95, 99)} if ok else {})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:3000")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    headers = {"Authorization": "Bearer " + os.environ["OPERIA_API_TOKEN"], "Content-Type": "application/pdf"}
    invoice = digital()
    corpus = (invoice, scanned(invoice))
    measurements(args.url, headers, corpus, 1, 2)
    rows = [measurements(args.url, headers, corpus, clients, 12) for clients in (1, 2, 4)]
    with urlopen(Request(f"{args.url}/metrics", headers=headers), timeout=5) as response:
        metrics = json.load(response)
    data = dict(scope="Synthetic Session 12 original, digital and scanned PDF, CPU",
                baseline="logistic-v3.1", warmup_requests=2, runs=rows, server_metrics=metrics)
    args.output.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()

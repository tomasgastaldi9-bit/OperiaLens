"""Bounded in-process diagnostics. No labels or document contents are collected."""
from collections import Counter, deque
from math import ceil


class Metrics:
    def __init__(self):
        self.requests = Counter()
        self.shadow = Counter()
        self.samples = {key: deque(maxlen=2048) for key in ("request_ms", "ocr_ms", "inference_ms")}
        self.scores = [0] * 10
        self.fields = Counter()
        self.active = self.peak_active = self.peak_rss_kib = 0

    def observe(self, extraction, event):
        for kind in ("ocr_ms", "inference_ms"):
            if event[kind] is not None:
                self.samples[kind].append(event[kind])
        self.peak_rss_kib = max(self.peak_rss_kib, event["rss_kib"])
        for field in type(extraction.fields).model_fields:
            result = getattr(extraction.fields, field)
            self.fields["abstentions" if result.value is None else "covered"] += 1
            if result.confidence is not None:
                self.scores[min(9, int(result.confidence * 10))] += 1

    def snapshot(self):
        latency = {}
        for key, window in self.samples.items():
            if window:
                ordered = sorted(window)
                latency[key] = {f"p{p}": round(ordered[ceil(len(ordered) * p / 100) - 1], 3)
                                for p in (50, 95, 99)}
        return dict(requests=self.requests, latency=latency, field_counts=self.fields,
                    score_bins=self.scores, peak_worker_rss_kib=self.peak_rss_kib,
                    active=self.active, peak_active=self.peak_active, shadow=self.shadow)

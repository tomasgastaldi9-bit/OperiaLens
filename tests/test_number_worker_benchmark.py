import sys

from operia import number_worker_benchmark as benchmark


def test_bounded_runner_applies_limits_before_starting_model(tmp_path, monkeypatch):
    helper = tmp_path / "probe.py"
    helper.write_text(
        "import json, resource, sys\n"
        "assert resource.getrlimit(resource.RLIMIT_AS) == (1610612736, 1610612736)\n"
        "assert resource.getrlimit(resource.RLIMIT_CPU) == (20, 22)\n"
        "with open(sys.argv[2], 'w') as response:\n"
        "    json.dump({'rows': [{'id': 'probe'}]}, response)\n"
    )
    monkeypatch.setattr(benchmark, "PADDLE", sys.executable)
    monkeypatch.setattr(benchmark, "WORKER", helper)
    runtime, reading = benchmark.bounded((tmp_path, {"id": "probe", "profile": "degraded"}))
    assert runtime["status"] == "ok"
    assert reading == {"id": "probe"}


def test_bounded_runner_classifies_memory_failure(tmp_path, monkeypatch):
    helper = tmp_path / "probe.py"
    helper.write_text("raise MemoryError('simulated allocator failure')\n")
    monkeypatch.setattr(benchmark, "PADDLE", sys.executable)
    monkeypatch.setattr(benchmark, "WORKER", helper)
    runtime, reading = benchmark.bounded((tmp_path, {"id": "probe", "profile": "degraded"}))
    assert runtime["status"] == "allocation_failure"
    assert reading is None

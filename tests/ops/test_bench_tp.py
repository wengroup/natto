import importlib.util
import json
from pathlib import Path

DEV = Path(__file__).resolve().parents[2] / "dev" / "ops"


def load_bench_tp(monkeypatch):
    # bench_tp imports harness as its sibling, as when it runs as a script
    monkeypatch.syspath_prepend(str(DEV))
    spec = importlib.util.spec_from_file_location("ops_bench_tp", DEV / "bench_tp.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def test_tp_sweep_records_failures(tmp_path, monkeypatch):
    # a strategy that cannot be built is recorded, and the sweep goes on: the
    # records before and after it are written
    bench_tp = load_bench_tp(monkeypatch)
    out = tmp_path / "tp.jsonl"
    args = "--tp atom --L 1 --F 2 --rows 4 --device cpu --steps forward"
    args += " --strategies shared,missing,folded --warmup 0 --repeats 1"
    status = bench_tp.main(args.split() + ["--out", str(out)])
    records = [json.loads(line) for line in out.read_text().splitlines()]
    assert status == 1
    assert [(r["strategy"], r["status"]) for r in records] == [
        ("shared", "ok"),
        ("missing", "failed"),
        ("folded", "ok"),
    ]
    assert records[0]["check_error"] < 1e-5

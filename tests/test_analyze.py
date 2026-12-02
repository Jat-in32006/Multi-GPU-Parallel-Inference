"""analyze.py must match single-GPU baselines to grid runs of the same workload even when their labels differ.
Records here are hand-built TEST FIXTURES for the arithmetic only; they are not measurements."""
import json
import subprocess
import sys

import pytest

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
pytest.importorskip("matplotlib")


def rec(system, tp, pp, tps, label, micro=1):
    return {"system": system, "label": label,
            "config": {"preset": "m", "batch": 8, "seq": 16, "new_tokens": 0, "dtype": "fp16", "tp": tp, "pp": pp,
                       "gpus": tp * pp, "micro_batches": micro, "mode": "prefill"},
            "metrics": {"tokens_per_s": tps, "latency_s_mean": 1.0, "weight_bytes_per_gpu": [1e9] * (tp * pp),
                        "peak_mem_bytes_per_gpu": [], "comm_fraction_mean": 0.1, "bubble_theoretical": 0.0,
                        "bubble_measured_idle_frac": None}, "env": {}}


def test_scaling_efficiency_across_labels(tmp_path):
    f = tmp_path / "r.jsonl"
    rows = [rec("hf-single", 1, 1, 100.0, "baseline"), rec("own-parallel", 2, 1, 160.0, "grid"),
            rec("own-parallel", 1, 2, 120.0, "grid", micro=4)]
    f.write_text("\n".join(json.dumps(r) for r in rows))
    out = subprocess.run([sys.executable, "bench/analyze.py", str(f), "--out", str(tmp_path / "p")], cwd=ROOT,
                         capture_output=True, text=True, check=True).stdout
    line_tp2 = next(l for l in out.splitlines() if "TP2xPP1" in l)
    line_pp2 = next(l for l in out.splitlines() if "TP1xPP2" in l)
    assert "| 0.80 |" in line_tp2   # (160/100)/2
    assert "| 0.60 |" in line_pp2   # (120/100)/2

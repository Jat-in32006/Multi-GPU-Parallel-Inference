"""Dress rehearsal: the WHOLE experiment programme (bench/run_all.py) executed end to end on CPU with a tiny model.
It checks orchestration, not performance: stages run, outputs are consistent, analysis and report are produced.
On GPUs the same script runs with NCCL; this test is what makes a first-day orchestration bug unlikely."""
import json
import subprocess
import sys

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


def test_whole_programme_runs_end_to_end_on_cpu(tmp_path):
    out = tmp_path / "prog"
    cmd = [sys.executable, "bench/run_all.py", "--gpus", "2", "--arch", "llama", "--preset", "llama-tiny", "--backend", "gloo",
           "--dtype", "fp32", "--batch", "2", "--seq", "8", "--new-tokens", "2", "--micro", "1", "2", "--batch-sweep", "1", "2",
           "--seq-sweep", "8", "16", "--skip", "env", "tests", "libs", "--label", "rehearsal", "--out", str(out)]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=285)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "!! failed" not in r.stderr, [l for l in r.stderr.splitlines() if "!! failed" in l]

    raw = [json.loads(l) for l in (out / "raw.jsonl").read_text().splitlines()]
    assert {x["label"] for x in raw} == {"rehearsal"}, "one label per programme run so a workload's baseline and sweeps group together"
    assert {"hf-single", "own-parallel"} <= {x["system"] for x in raw}
    groups = {}
    for x in raw:
        c = x["config"]
        groups.setdefault((c["preset"], c["batch"], c["seq"], c["new_tokens"], c["dtype"]), []).append(x)
    for k, xs in groups.items():
        if any(x["config"]["gpus"] > 1 for x in xs):
            assert any(x["system"] == "hf-single" for x in xs), f"workload {k} has multi-GPU runs but no single-GPU baseline"
    own = [x for x in raw if x["system"] == "own-parallel"]
    assert {(2, 1), (1, 2)} <= {(x["config"]["tp"], x["config"]["pp"]) for x in own}
    assert any(x["metrics"]["pipeline_timeline"] for x in own if x["config"]["pp"] > 1)
    assert any(x["metrics"]["ttft_s"] is not None for x in own if x["config"]["new_tokens"])  # generation mode measured

    comm = [json.loads(l) for l in (out / "comm.jsonl").read_text().splitlines()]
    assert len(comm) == 1 and comm[0]["system"] == "comm-microbench"
    plots = out / "plots"
    assert (plots / "summary.md").exists() and list(plots.glob("*.png")) and (out / "report_draft.md").exists()
    assert "n/a" not in "".join(l.split("|")[5] for l in (plots / "summary.md").read_text().splitlines()
                                if "TP2xPP1" in l or "TP1xPP2" in l), "scaling efficiency must exist for every multi-GPU row"

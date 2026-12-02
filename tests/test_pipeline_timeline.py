"""Per-stage metrics and pipeline timeline are recorded (structure only; timings on a shared CPU are not performance)."""
import json
import subprocess
import sys

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


def test_timeline_and_per_rank_in_record(tmp_path):
    out = tmp_path / "r.jsonl"
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=4", "bench/run_bench.py",
           "--tp", "2", "--pp", "2", "--micro-batches", "3", "--preset", "tiny", "--batch", "6", "--seq", "8",
           "--iters", "1", "--warmup", "1", "--instr-iters", "1", "--backend", "gloo", "--out", str(out)]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=240)
    assert r.returncode == 0, r.stderr[-1500:]
    m = json.loads(out.read_text())["metrics"]
    assert len(m["per_rank"]) == 4
    assert {(p["pp_rank"], p["tp_rank"]) for p in m["per_rank"]} == {(0, 0), (0, 1), (1, 0), (1, 1)}
    assert all(p["layers"] == 2 and p["weight_bytes"] > 0 and p["idle_frac"] is not None for p in m["per_rank"])
    tl = m["pipeline_timeline"]
    assert tl["n_stages"] == 2 and tl["n_micro"] == 3 and tl["wall_s"] > 0
    assert len(tl["intervals"]) == 2 * 3  # one entry per (stage, micro-batch), taken from tp_rank 0
    for stage in (0, 1):
        ivs = sorted((i for i in tl["intervals"] if i["stage"] == stage), key=lambda i: i["mb"])
        assert [i["mb"] for i in ivs] == [0, 1, 2]
        assert all(i["end"] > i["start"] >= 0 for i in ivs)
        assert all(a["end"] <= b["start"] + 1e-6 for a, b in zip(ivs, ivs[1:])), "a stage processes micro-batches in order"

    # causality on the shared clock: stage 1 cannot start micro-batch i before stage 0 has finished it
    by = {(i["stage"], i["mb"]): i for i in tl["intervals"]}
    for mb in range(3):
        assert by[(1, mb)]["start"] >= by[(0, mb)]["end"], f"stage 1 started micro-batch {mb} before stage 0 finished it: timeline not aligned"
    assert min(i["start"] for i in tl["intervals"]) >= 0 and max(i["end"] for i in tl["intervals"]) <= tl["wall_s"] + 1e-9

"""Autopilot: decisions on hypothetical machines (pure function), the stage flow with a fake command runner (gate, failures, resume, blocking),
and one real end-to-end CPU rehearsal. None of this proves GPU behaviour; it proves the automatic logic does what it says."""
import json
import subprocess
import sys

import pytest

from bench import autopilot as ap
from bench.autopilot import assumed_hardware, decide, gpu_sets_from_topology, parse, run, synthetic_topology

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------------------------- decisions
def test_premise_and_scaling_tiers_on_two_16gb_gpus():
    d = decide(assumed_hardware("2x16:pcie"))
    assert d["ok"] and d["dtype"] == "fp16"  # < 24 GiB assumed no native bf16
    assert d["scaling"]["preset"] == "llama-3b" and d["premise"]["preset"] == "llama-8b"
    assert d["premise"]["one_gpu_gib"] > 12 > d["premise"]["best_split"]["gib_per_gpu"]  # does not fit one GPU (25% headroom), fits split


def test_big_gpu_boxes_get_a_bigger_premise_model_so_the_premise_is_still_demonstrated():
    d = decide(assumed_hardware("4x80:nvlink"))
    assert d["scaling"]["preset"] == "llama-13b" and d["premise"]["preset"] == "llama-34b" and d["dtype"] == "bf16"
    assert d["premise"]["one_gpu_gib"] > 60 > d["premise"]["best_split"]["gib_per_gpu"]  # 34B: not on one 80 GB card (25% headroom), fine across four
    assert decide(assumed_hardware("4x40:nvlink"))["premise"]["preset"] == "llama-34b"  # the gap that 13B (fits one 40 GB card) and 70B (too big for 4x40) left
    assert d["gpu_sets"] == ""  # every pair is NVLink: nothing to compare
    d24 = decide(assumed_hardware("4x24:mixed"))
    assert d24["scaling"]["preset"] == "llama-8b" and d24["premise"]["preset"] == "llama-13b"


def test_when_even_the_largest_candidate_fits_one_gpu_the_premise_is_reported_as_not_demonstrated():
    d = decide(assumed_hardware("2x256:nvlink"))
    assert d["scaling"]["preset"] == "llama-70b" and d["premise"] is None
    assert any("premise NOT demonstrated" in n for n in d["notes"])


def test_when_nothing_fits_one_gpu_there_is_no_baseline_but_the_premise_runs():
    d = decide(assumed_hardware("2x3:pcie"))
    assert d["ok"] and d["scaling"] is None and d["premise"]["preset"] == "llama-1b"
    assert any("no single-GPU baseline" in n for n in d["notes"])


@pytest.mark.parametrize("spec,fragment", [("2x1:pcie", "no candidate model fits"), ("1x40:pcie", "at least 2 GPUs")])
def test_blocked_decisions_say_why(spec, fragment):
    d = decide(assumed_hardware(spec))
    assert not d["ok"] and fragment in d["errors"][0]


def test_interconnect_pairs_are_the_fastest_and_slowest_link():
    assert gpu_sets_from_topology(synthetic_topology(4, "mixed")) == "0,1;0,2"   # NVLink pair vs across-socket pair
    assert gpu_sets_from_topology(synthetic_topology(4, "pcie")) == "0,1;0,2"    # PHB pair vs SYS pair
    assert gpu_sets_from_topology(synthetic_topology(4, "nvlink")) == ""
    assert gpu_sets_from_topology(None) == "" and gpu_sets_from_topology(synthetic_topology(2, "pcie")) == ""


def test_batch_shrinks_until_the_kv_cache_fits_and_sweeps_are_filtered():
    d = decide(assumed_hardware("2x16:pcie"), batch=4096, seq=2048, new_tokens=256)
    for tier in (d["scaling"], d["premise"]):
        assert tier and tier["batch"] < 4096
        assert all(b <= 64 for b in tier["batch_sweep"]) and all(s <= 2048 for s in tier["seq_sweep"])
    one = decide(assumed_hardware("2x16:pcie"))
    assert one["scaling"]["micro"] == [1, 2, 4, 8]


def test_real_model_overrides_the_candidate_presets():
    from models.llama_parallel import LLAMA_PRESETS
    d = decide(assumed_hardware("2x16:pcie"), real_model=("/data/my-model", LLAMA_PRESETS["llama-8b"]))
    assert d["premise"]["preset"] == "/data/my-model" and d["scaling"] is None


def test_assume_spec_parsing():
    with pytest.raises(ValueError):
        assumed_hardware("lots of GPUs")
    hw = assumed_hardware("8x40:nvlink")
    assert hw["n"] == 8 and hw["mem_gib"] == 40 and hw["bf16"] and hw["topology"]["nvlink_pairs"]


# ---------------------------------------------------------------------------------------------- flow with a fake runner
GPU_HW = lambda: dict(assumed_hardware("2x16:pcie"), source="test")  # noqa: E731


class Fake:
    def __init__(self, fail=lambda cmd: 0, log_lines=None):
        self.cmds, self.fail, self.log_lines = [], fail, log_lines or {}

    def __call__(self, cmd, log, env=None):
        s = " ".join(str(c) for c in cmd)
        self.cmds.append(s)
        for key, text in self.log_lines.items():
            if key in s:
                with open(log, "ab") as f:
                    f.write(text.encode())
        return self.fail(s)

    def has(self, needle):
        return any(needle in c for c in self.cmds)


def go(tmp_path, *argv, hw=None, runner=None):
    args = parse(["--out", str(tmp_path / "ap"), *argv])
    code = run(args, hw=hw, runner=runner)
    return code, json.loads((tmp_path / "ap" / "status.json").read_text())


def states(st):
    return {s["id"]: s["state"] for s in st["stages"]}


def test_full_flow_order_and_arguments(tmp_path):
    fake = Fake()
    code, st = go(tmp_path, hw=GPU_HW(), runner=fake)
    assert code == 0 and st["state"] == "done"
    gate, scaling, premise = fake.cmds  # gate first, then the tiers
    assert "-m pytest" in gate
    assert "test_gpu_nccl.py" in gate
    assert "--preset llama-3b" in scaling and "--gpus 2" in scaling and "--dtype fp16" in scaling and "--label scaling" in scaling
    assert "--skip env tests libs" in scaling and "baseline" not in scaling.split("--skip")[1]
    assert "--preset llama-8b" in premise and "--label premise" in premise
    skip = premise.split("--skip")[1]
    assert "baseline" in skip and "comm" in skip  # no single-GPU baseline for the premise tier; the interconnect test runs once
    assert states(st) == {"readiness": "done", "decide": "done", "checkpoint": "skipped", "gate": "done", "tier-scaling": "done", "tier-premise": "done", "summary": "done"}
    assert (tmp_path / "ap" / "AUTOPILOT_SUMMARY.md").read_text().count("Decisions and why") == 1


def test_gate_failure_stops_everything_before_any_benchmark(tmp_path):
    fake = Fake(fail=lambda c: 1 if "-m pytest" in c else 0)
    code, st = go(tmp_path, hw=GPU_HW(), runner=fake)
    assert code == 4 and st["state"] == "failed" and "not run" in st["message"]
    assert not fake.has("run_all.py") and states(st)["gate"] == "failed" and states(st)["tier-scaling"] == "skipped"


def test_continue_on_test_failure_is_an_explicit_opt_in(tmp_path):
    fake = Fake(fail=lambda c: 1 if "-m pytest" in c else 0)
    code, st = go(tmp_path, "--continue-on-test-failure", hw=GPU_HW(), runner=fake)
    assert fake.has("run_all.py") and states(st)["gate"] == "failed" and states(st)["tier-scaling"] == "done"


def test_a_failing_tier_does_not_stop_the_other_and_the_run_is_partial(tmp_path):
    fake = Fake(fail=lambda c: 1 if "--label scaling" in c else 0)
    code, st = go(tmp_path, hw=GPU_HW(), runner=fake)
    assert code == 1 and st["state"] == "partial"
    assert states(st)["tier-scaling"] == "failed" and states(st)["tier-premise"] == "done"


def test_failed_substeps_inside_a_tier_become_a_warning(tmp_path):
    fake = Fake(log_lines={"--label scaling": "+ python bench/run_bench.py --tp 4 --pp 1\n!! failed (rc=1), continuing\n"})
    code, st = go(tmp_path, hw=GPU_HW(), runner=fake)
    sc = next(s for s in st["stages"] if s["id"] == "tier-scaling")
    assert code == 0 and sc["state"] == "warn" and "--tp 4" in sc["detail"]


def test_resume_skips_stages_that_already_finished(tmp_path):
    first = Fake()
    go(tmp_path, hw=GPU_HW(), runner=first)
    second = Fake()
    code, st = go(tmp_path, "--resume", hw=GPU_HW(), runner=second)
    assert code == 0 and second.cmds == [] and states(st)["gate"] == "done" and "resumed" in next(s for s in st["stages"] if s["id"] == "gate")["detail"]
    st0 = json.loads((tmp_path / "ap" / "status.json").read_text())
    (tmp_path / "ap" / "status.json").write_text(json.dumps({**st0, "stages": [dict(s, state="failed") if s["id"] == "tier-premise" else s for s in st0["stages"]]}))
    third = Fake()
    go(tmp_path, "--resume", hw=GPU_HW(), runner=third)
    assert len(third.cmds) == 1 and "--label premise" in third.cmds[0]


def test_no_cuda_means_blocked_with_the_one_thing_missing(tmp_path):
    hw = dict(GPU_HW(), cuda=False)
    fake = Fake()
    code, st = go(tmp_path, hw=hw, runner=fake)
    assert code == 3 and st["state"] == "blocked" and "GPU access" in st["message"] and fake.cmds == []


def test_assume_is_only_for_previews(tmp_path):
    code, st = go(tmp_path, "--assume", "4x24:nvlink")
    assert code == 2 and st["state"] == "blocked"


def test_dry_run_with_assumed_hardware_plans_without_executing_anything(tmp_path):
    fake = Fake()
    code, st = go(tmp_path, "--dry-run", "--assume", "4x24:mixed", runner=fake)
    assert code == 0 and fake.cmds == [] and st["mode"] == "preview" and len(st["commands"]) == 3  # gate + both tiers
    assert "--gpu-sets 0,1;0,2" in st["commands"][1] and "--gpu-sets" not in st["commands"][2] and st["hardware"]["link_classes"]
    # a preview must never claim it ran or passed anything
    assert states(st)["gate"] == "skipped" and states(st)["tier-scaling"] == "skipped" and states(st)["tier-premise"] == "skipped"
    for sid in ("gate", "tier-scaling"):
        assert "dry run" in next(x for x in st["stages"] if x["id"] == sid)["detail"] and "nothing was executed" in next(x for x in st["stages"] if x["id"] == sid)["detail"]


def test_libraries_trigger_checkpoint_generation_and_a_shared_model_path(tmp_path, monkeypatch):
    import collections
    usage = collections.namedtuple("usage", "total used free")
    monkeypatch.setattr(ap.shutil, "disk_usage", lambda p: usage(10 ** 14, 0, 10 ** 14))  # plenty of disk: the test must not depend on this machine
    hw = dict(GPU_HW(), libs={"deepspeed": True, "vllm": False})
    fake = Fake()
    code, st = go(tmp_path, hw=hw, runner=fake)
    assert states(st)["checkpoint"] == "done" and fake.has("models.make_checkpoint --preset llama-3b") and fake.has("models.make_checkpoint --preset llama-8b")
    scaling = next(c for c in fake.cmds if "--label scaling" in c)
    assert "--model-path" in scaling and "libs" not in scaling.split("--skip")[1]
    code, st = go(tmp_path / "x", "--no-libs", hw=hw, runner=Fake())
    assert states(st)["checkpoint"] == "skipped"


# ---------------------------------------------------------------------------------------------- the real thing, on CPU
def test_cpu_rehearsal_runs_the_whole_autopilot_end_to_end(tmp_path):
    out = tmp_path / "ap"
    r = subprocess.run([sys.executable, "bench/autopilot.py", "--rehearsal", "--out", str(out)], cwd=ROOT, capture_output=True, text=True, timeout=290)
    assert r.returncode == 0, (r.stdout + r.stderr)[-2500:]
    st = json.loads((out / "status.json").read_text())
    assert st["state"] == "done" and st["mode"] == "rehearsal", st["message"]
    s = states(st)
    assert s["readiness"] == "done" and s["gate"] == "done" and s["tier-scaling"] in ("done", "warn") and s["tier-premise"] == "skipped"
    raw = [json.loads(l) for l in (out / "scaling" / "raw.jsonl").read_text().splitlines()]
    assert {"hf-single", "own-parallel"} <= {x["system"] for x in raw} and {x["label"] for x in raw} == {"scaling"}
    assert (out / "scaling" / "report_draft.md").exists() and (out / "AUTOPILOT_SUMMARY.md").exists()
    assert "test_tp_layers.py" in (out / "autopilot.log").read_text()  # the gate really ran


def test_a_machine_with_little_memory_still_runs_with_a_smaller_batch():
    d = decide(assumed_hardware("2x2:pcie"))
    assert d["ok"] and d["scaling"] is None and d["premise"]["preset"] == "llama-1b" and d["premise"]["batch"] <= 16
    assert any("batch reduced" in n or d["premise"]["batch"] == 16 for n in d["notes"])


def test_a_fresh_run_archives_earlier_results_out_of_the_dashboards_sight(tmp_path):
    old = tmp_path / "ap" / "scaling"
    old.mkdir(parents=True)
    (old / "raw.jsonl").write_text("{}\n")
    go(tmp_path, hw=GPU_HW(), runner=Fake())
    assert not (old / "raw.jsonl").exists()
    arch = [p for p in (tmp_path / "ap").iterdir() if p.name.startswith(".archive-")]
    assert len(arch) == 1 and (arch[0] / "scaling" / "raw.jsonl").exists()
    # resume must NOT archive
    (tmp_path / "ap" / "scaling").mkdir(exist_ok=True)
    (tmp_path / "ap" / "scaling" / "raw.jsonl").write_text("{}\n")
    go(tmp_path, "--resume", hw=GPU_HW(), runner=Fake())
    assert (tmp_path / "ap" / "scaling" / "raw.jsonl").exists()


def test_library_comparison_is_skipped_when_the_generated_weights_would_not_fit_on_disk(tmp_path, monkeypatch):
    import collections
    usage = collections.namedtuple("usage", "total used free")
    monkeypatch.setattr(ap.shutil, "disk_usage", lambda p: usage(10 ** 12, 10 ** 12 - 10 ** 9, 10 ** 9))  # 1 GB free
    hw = dict(GPU_HW(), libs={"deepspeed": True, "vllm": False})
    fake = Fake()
    code, st = go(tmp_path, hw=hw, runner=fake)
    assert code == 0 and states(st)["checkpoint"] == "skipped" and not fake.has("models.make_checkpoint")
    assert any("only 1 GB of disk is free" in n for n in st["decisions"]["notes"])
    scaling = next(c for c in fake.cmds if "--label scaling" in c)
    assert "--model-path" not in scaling and "libs" in scaling.split("--skip")[1]

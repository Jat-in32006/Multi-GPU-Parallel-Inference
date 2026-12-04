"""Backend tests: results access (incl. traversal attempts), job validation (incl. argument injection), auth,
and one real end-to-end job on CPU/gloo. Result records in fixtures are hand-built; they test plumbing, not performance."""
import json
import time

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("MGPU_RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.delenv("MGPU_TOKEN", raising=False)
    monkeypatch.setenv("MGPU_MAX_CPU_PROCS", "2")
    (tmp_path / "results" / "full").mkdir(parents=True)
    from server.app import app
    return TestClient(app), tmp_path / "results"


def bench_rec():
    return {"system": "own-parallel", "label": "t", "config": {"preset": "tiny", "batch": 4, "seq": 8, "new_tokens": 0,
            "dtype": "fp32", "tp": 1, "pp": 1, "gpus": 1, "micro_batches": 1}, "metrics": {"tokens_per_s": 1.0}, "env": {}}


def comm_rec():
    return {"system": "comm-microbench", "label": "c", "world": 2, "allreduce": [{"bytes": 1024, "latency_s": 1e-5,
            "algbw_GBps": 0.1, "busbw_GBps": 0.1}], "p2p_GBps": {"0->1": 1.0}, "env": {}}


def test_health_and_capabilities(client):
    c, _ = client
    assert c.get("/api/health").json() == {"ok": True}
    caps = c.get("/api/capabilities").json()
    assert caps["max_procs"] >= 1 and "tiny" in caps["presets"]["gpt"] and "llama-1b" in caps["presets"]["llama"]
    assert caps["cuda"] is False and caps["backend"] == "gloo"  # this test box has no GPU


def test_results_listing_reading_and_records(client):
    c, d = client
    (d / "full" / "raw.jsonl").write_text(json.dumps(bench_rec()) + "\nnot json\n")
    (d / "comm.jsonl").write_text(json.dumps(comm_rec()) + "\n")
    (d / "notes.txt").write_text("ignored")
    names = {f["name"] for f in c.get("/api/results").json()}
    assert names == {"full/raw.jsonl", "comm.jsonl"}
    assert c.get("/api/results/full/raw.jsonl").status_code == 200
    rec = c.get("/api/records").json()
    assert len(rec["bench"]) == 1 and len(rec["comm"]) == 1 and rec["skipped"] == 1
    assert rec["bench"][0]["source"] == "full/raw.jsonl"


@pytest.mark.parametrize("bad", ["../secret.jsonl", "..%2fsecret.jsonl", "full/../../x.jsonl", "%2fetc%2fpasswd", "notes.txt", ".hidden.jsonl", "a%5cb.jsonl"])
def test_result_path_traversal_and_types_rejected(client, bad):
    c, d = client
    (d.parent / "secret.jsonl").write_text("{}")
    (d / "notes.txt").write_text("x")
    assert c.get(f"/api/results/{bad}").status_code in (404, 400, 422)


import sys as _sys

@pytest.mark.skipif(_sys.platform == "win32", reason="creating symlinks requires privileges on Windows")
def test_symlink_escape_rejected(client):
    c, d = client
    outside = d.parent / "outside.jsonl"
    outside.write_text("{}")
    (d / "link.jsonl").symlink_to(outside)
    assert c.get("/api/results/link.jsonl").status_code == 404


@pytest.mark.parametrize("patch", [
    {"tp": 0}, {"tp": 9}, {"batch": 100000}, {"seq": 0}, {"dtype": "fp64"}, {"preset": "nope"},
    {"label": "--out"}, {"label": "a;rm -rf /"}, {"label": "$(id)"},
    {"model_path": "--out=/tmp/x"}, {"arch": "llama", "preset": "llama-tiny", "model_path": "../../etc"},
    {"model_path": "some/dir"},                       # model_path needs arch=llama
    {"impl": "reference", "tp": 2},                    # baselines are single-GPU
    {"micro_batches": 8, "batch": 4},
    {"seq": 60, "new_tokens": 10},                     # exceeds max_seq 64 of tiny
    {"unknown_field": 1},
])
def test_job_validation_rejects(client, patch):
    c, _ = client
    r = c.post("/api/jobs", json={**{"arch": "gpt", "preset": "tiny"}, **patch})
    assert r.status_code == 422, r.text


def test_job_rejects_too_many_processes(client):
    c, _ = client
    r = c.post("/api/jobs", json={"tp": 2, "pp": 2, "batch": 4, "micro_batches": 1})
    assert r.status_code == 422 and "exceeds" in r.json()["detail"]


def test_token_required_when_set(client, monkeypatch):
    c, _ = client
    monkeypatch.setenv("MGPU_TOKEN", "s3cret")
    assert c.get("/api/health").status_code == 401
    assert c.get("/api/health", headers={"X-Token": "wrong"}).status_code == 401
    assert c.get("/api/health", headers={"X-Token": "s3cret"}).status_code == 200
    assert c.post("/api/jobs", json={}).status_code == 401


def test_end_to_end_job_on_cpu_and_single_job_rule(client):
    c, d = client
    body = {"arch": "gpt", "preset": "tiny", "impl": "parallel", "tp": 1, "pp": 2, "micro_batches": 2, "batch": 4, "seq": 8,
            "new_tokens": 2, "dtype": "fp32", "iters": 1, "warmup": 1, "label": "e2e"}
    r = c.post("/api/jobs", json=body)
    assert r.status_code == 202, r.text
    jid = r.json()["id"]
    assert c.post("/api/jobs", json=body).status_code == 409  # one job at a time
    for _ in range(150):
        j = c.get(f"/api/jobs/{jid}").json()
        if j["status"] != "running":
            break
        time.sleep(1)
    assert j["status"] == "done", j["log_tail"][-1500:]
    recs = [json.loads(l) for l in (d / "nvidia_lab" / "ui_runs.jsonl").read_text().splitlines()]
    assert len(recs) == 1 and recs[0]["label"] == "e2e" and recs[0]["config"]["pp"] == 2
    assert recs[0]["env"]["cuda_available"] is False  # recorded honestly
    assert c.get("/api/records").json()["bench"][0]["label"] == "e2e"
    assert c.get("/api/jobs").json()[0]["id"] == jid


# ---- readiness, programme and gpu-tests endpoints ----
def test_readiness_and_gpus_endpoints(client):
    c, _ = client
    r = c.get("/api/readiness").json()
    assert "checks" in r and isinstance(r["ready"], bool)
    assert isinstance(c.get("/api/gpus").json(), list)
    assert c.get("/api/readiness", params={"model_path": "--evil"}).status_code == 422
    assert c.get("/api/readiness", params={"model_path": "a/../b"}).status_code == 422


@pytest.mark.parametrize("patch", [
    {"gpus": 0}, {"gpus": 9}, {"skip": ["rm -rf"]}, {"gpu_sets": "0,1;a"}, {"gpu_sets": "0,1; rm"}, {"out_name": "../x"},
    {"out_name": "--out"}, {"model_path": "--x"}, {"arch": "gpt", "model_path": "some/dir"}, {"preset": "nope"},
    {"seq": 5000, "arch": "llama", "preset": "llama-1b"}, {"unknown": 1},
])
def test_programme_validation_rejects(client, patch):
    c, _ = client
    assert c.post("/api/jobs/programme", json={"dry_run": True, **patch}).status_code == 422


def test_programme_needs_gpu_unless_dry_run(client):
    c, _ = client
    r = c.post("/api/jobs/programme", json={"gpus": 2})
    assert r.status_code == 422 and "no CUDA" in r.json()["detail"]


def wait(c, jid, tries=90):
    for _ in range(tries):
        j = c.get(f"/api/jobs/{jid}", params={"tail": 200000}).json()
        if j["status"] != "running":
            return j
        time.sleep(1)
    return j


def test_programme_dry_run_lists_every_stage_command(client):
    c, d = client
    r = c.post("/api/jobs/programme", json={"gpus": 4, "arch": "llama", "preset": "llama-1b", "skip": ["tests", "libs"], "dry_run": True})
    assert r.status_code == 202, r.text
    j = wait(c, r.json()["id"])
    assert j["status"] == "done", j["log_tail"][-800:]
    log = j["log_tail"]
    for needle in ["bench/run_bench.py", "bench/sweep.py", "bench/comm_microbench.py", "bench/analyze.py", "--impl hf"]:
        assert needle in log, needle
    assert "-m pytest" not in log and "compare_vllm" not in log  # skipped stages are not planned
    assert j["kind"] == "programme" and "dry run" in j["summary"]


def test_gpu_tests_job_runs_and_skips_without_gpus(client):
    c, _ = client
    r = c.post("/api/jobs/gpu-tests")
    assert r.status_code == 202
    j = wait(c, r.json()["id"], tries=120)
    assert j["status"] == "done", j["log_tail"][-800:]
    assert "skipped" in j["log_tail"] and j["kind"] == "gpu-tests"


# ---- memory planner endpoint ----
def test_plan_endpoint_fit_verdicts_and_options(client):
    c, _ = client
    r = c.get("/api/plan", params={"arch": "llama", "preset": "llama-8b", "tp": 1, "pp": 1, "batch": 4, "seq": 128, "new_tokens": 8,
                                   "dtype": "fp16", "gpu_mem_gib": 16, "max_gpus": 4}).json()
    assert r["plan"]["fits"] is False and r["model"]["params"] > 7e9
    assert any(o["valid"] and o["fits"] and o["gpus"] == 2 for o in r["options"])
    assert any(not o["valid"] for o in r["options"])  # tp=3 cannot divide 8 KV heads
    assert c.get("/api/plan", params={"preset": "nope"}).status_code == 422
    assert c.get("/api/plan", params={"headroom": 0.95}).status_code == 422
    assert c.get("/api/plan", params={"model_path": "a/../b"}).status_code == 422
    assert c.get("/api/plan", params={"model_path": "does/not/exist"}).status_code == 404


def test_plan_endpoint_reads_a_real_local_checkpoint(client, tmp_path):
    transformers = pytest.importorskip("transformers")
    cfg = transformers.LlamaConfig(hidden_size=64, intermediate_size=176, num_hidden_layers=4, num_attention_heads=8,
                                   num_key_value_heads=4, vocab_size=130)
    transformers.LlamaForCausalLM(cfg).save_pretrained(str(tmp_path / "m"))
    c, _ = client
    r = c.get("/api/plan", params={"model_path": str(tmp_path / "m"), "tp": 2, "pp": 2, "dtype": "fp32", "gpu_mem_gib": 1}).json()
    assert r["plan"]["valid"] and r["plan"]["fits"] is True and len(r["plan"]["stages"]) == 2


# ---- model_path syntax: absolute and relative local paths must work; anything that could be read as an option must not ----
@pytest.mark.parametrize("path,ok", [("/data/models/llama-3.2-1b", True), ("./models/qwen2", True), ("models/qwen2", True),
                                      ("org/model-name", True), ("-x", False), ("--out=/tmp/x", False), ("/../etc", False),
                                      ("a/../b", False), ("/", False), ("bad name", False), ("a;b", False)])
def test_model_path_syntax(path, ok):
    from pydantic import ValidationError
    from server.schemas import JobRequest, ProgrammeRequest
    for build in (lambda: JobRequest(arch="llama", preset="llama-tiny", model_path=path), lambda: ProgrammeRequest(arch="llama", model_path=path)):
        if ok:
            assert build().model_path == path
        else:
            with pytest.raises(ValidationError):
                build()


# ---- autopilot endpoints ----
@pytest.mark.parametrize("patch", [
    {"assume": "4x24:nvlink"}, {"assume": "lots", "dry_run": True}, {"assume": "4x24", "dry_run": True, "rehearsal": True},
    {"max_gpus": 0}, {"headroom": 0.9}, {"model_path": "--x"}, {"model_path": "a/../b"}, {"unknown": 1}, {"batch": 0},
])
def test_autopilot_validation_rejects(client, patch):
    c, _ = client
    assert c.post("/api/autopilot/start", json=patch).status_code == 422


def test_autopilot_real_run_needs_a_gpu_but_preview_and_rehearsal_do_not(client):
    c, _ = client
    r = c.post("/api/autopilot/start", json={})
    assert r.status_code == 422 and "no CUDA GPU" in r.json()["detail"]
    assert c.get("/api/autopilot/status").json()["state"] == "idle"


def test_autopilot_preview_job_writes_a_status_file_the_dashboard_can_read(client):
    c, d = client
    r = c.post("/api/autopilot/start", json={"dry_run": True, "assume": "4x24:mixed"})
    assert r.status_code == 202, r.text
    j = wait(c, r.json()["id"])
    assert j["status"] == "done" and j["kind"] == "autopilot", j["log_tail"][-600:]
    st = c.get("/api/autopilot/status").json()
    assert st["mode"] == "preview" and st["state"] == "done" and st["decisions"]["scaling"]["preset"] == "llama-8b"
    assert [s["id"] for s in st["stages"]][:2] == ["readiness", "decide"] and any("--gpu-sets 0,1;0,2" in cmd for cmd in st["commands"])


def test_autopilot_rehearsal_is_accepted_and_cancellable(client):
    c, _ = client
    r = c.post("/api/autopilot/start", json={"rehearsal": True})
    assert r.status_code == 202
    assert c.post("/api/autopilot/start", json={"rehearsal": True}).status_code == 409  # one job at a time
    c.post(f"/api/jobs/{r.json()['id']}/cancel")
    j = wait(c, r.json()["id"], tries=30)
    assert j["status"] == "cancelled"

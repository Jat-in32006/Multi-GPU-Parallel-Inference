"""Backend for the results dashboard (frontend/). Run:  uvicorn server.app:app --host 127.0.0.1 --port 8000

Endpoints (all under /api, all require header X-Token when MGPU_TOKEN is set):
  GET  /api/health, /api/capabilities, /api/env
  GET  /api/results            list result files          GET /api/results/{path}   raw JSONL text
  GET  /api/records            all benchmark + comm records, merged
  POST /api/jobs               start a benchmark (validated, one at a time)
  POST /api/jobs/programme     run the whole experiment programme (bench/run_all.py); dry_run previews the commands
  POST /api/jobs/gpu-tests     run the GPU/NCCL equivalence tests
  POST /api/autopilot/start    run bench/autopilot.py (hands-free programme); GET /api/autopilot/status = live <results>/autopilot/status.json
  GET  /api/readiness, /api/gpus   is this machine ready for the GPU programme? / live GPU status
  GET  /api/jobs, /api/jobs/{id}   status + log tail      POST /api/jobs/{id}/cancel
Serves the built dashboard (frontend/dist) at / when it exists.

Security: binds to localhost by default (launchers/serve.sh refuses a non-local bind without MGPU_TOKEN). The job endpoint
runs only bench/run_bench.py with whitelisted, bounded arguments (no shell). Do not expose it to untrusted networks."""
import os
import secrets
import time
from pathlib import Path
from typing import Optional

import torch
from typing import Literal
from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from common.envinfo import collect
from bench import plan as planner
from server import readiness as readiness_mod
from server import results
from server.jobs import JobError, JobManager
from server.schemas import MODEL, AutopilotRequest, JobRequest, ProgrammeRequest, presets

ROOT = Path(__file__).resolve().parents[1]
jobs = JobManager()


def require_token(x_token: Optional[str] = Header(default=None)):
    want = os.environ.get("MGPU_TOKEN")
    if want and not (x_token and secrets.compare_digest(x_token, want)):
        raise HTTPException(status_code=401, detail="missing or wrong X-Token")


def capabilities() -> dict:
    cuda = torch.cuda.is_available()
    n = torch.cuda.device_count() if cuda else 0
    max_procs = n if cuda else int(os.environ.get("MGPU_MAX_CPU_PROCS", "4"))
    return {"cuda": cuda, "gpu_count": n, "max_procs": max_procs, "backend": "nccl" if cuda else "gloo",
            "presets": presets(), "results_dir": str(results.results_dir())}


api = APIRouter(prefix="/api", dependencies=[Depends(require_token)])
_env_cache = {"t": 0.0, "v": None}


@api.get("/health")
def health():
    return {"ok": True}


@api.get("/capabilities")
def get_capabilities():
    return capabilities()


@api.get("/env")
def env():
    if time.time() - _env_cache["t"] > 60:
        _env_cache.update(t=time.time(), v=collect(include_topology=True))
    return _env_cache["v"]


@api.get("/results")
def list_results():
    return results.list_files()


@api.get("/results/{name:path}", response_class=PlainTextResponse)
def get_result(name: str):
    text = results.read_text(name)
    if text is None:
        raise HTTPException(status_code=404, detail="no such result file")
    return text


@api.get("/records")
def get_records(source: Literal["all", "kaggle", "nvidia_lab"] = "all"):
    return results.records(source)


@api.get("/record-sources")
def get_record_sources():
    return results.record_sources()


@api.post("/jobs", status_code=202)
def start_job(req: JobRequest):
    try:
        return jobs.start(req, capabilities()).to_dict()
    except JobError as e:
        raise HTTPException(status_code=e.status, detail=str(e))


@api.post("/jobs/programme", status_code=202)
def start_programme(req: ProgrammeRequest):
    try:
        return jobs.start_programme(req, capabilities()).to_dict()
    except JobError as e:
        raise HTTPException(status_code=e.status, detail=str(e))


@api.post("/autopilot/start", status_code=202)
def start_autopilot(req: AutopilotRequest):
    try:
        return jobs.start_autopilot(req, capabilities()).to_dict()
    except JobError as e:
        raise HTTPException(status_code=e.status, detail=str(e))


@api.get("/autopilot/status")
def autopilot_status():
    p = results.lab_results_dir() / "autopilot" / "status.json"
    if not p.is_file():
        return {"state": "idle", "stages": [], "message": "The autopilot has not run on this machine yet."}
    import json
    try:
        return json.loads(p.read_text())
    except json.JSONDecodeError:
        return {"state": "running", "stages": [], "message": "status being written"}


@api.post("/jobs/gpu-tests", status_code=202)
def start_gpu_tests():
    try:
        return jobs.start_gpu_tests().to_dict()
    except JobError as e:
        raise HTTPException(status_code=e.status, detail=str(e))


@api.get("/readiness")
def get_readiness(model_path: Optional[str] = Query(None, pattern=MODEL), tp: int = Query(2, ge=1, le=8)):
    if model_path is not None and ".." in model_path:
        raise HTTPException(status_code=422, detail="model_path must not contain '..'")
    return readiness_mod.check(model_path, tp)


@api.get("/plan")
def get_plan(arch: Literal["gpt", "llama"] = "llama", preset: Optional[str] = None, model_path: Optional[str] = Query(None, pattern=MODEL),
             tp: int = Query(1, ge=1, le=8), pp: int = Query(1, ge=1, le=8), batch: int = Query(16, ge=1, le=256),
             seq: int = Query(512, ge=1, le=8192), new_tokens: int = Query(32, ge=0, le=256),
             dtype: Literal["fp32", "fp16", "bf16"] = "fp16", gpu_mem_gib: Optional[float] = Query(None, gt=0, le=1024),
             headroom: float = Query(0.2, ge=0.0, lt=0.9), max_gpus: int = Query(0, ge=0, le=8)):
    """Will it fit? Weights + KV cache per GPU for this model at this TP x PP (see bench/plan.py for what is and is not counted)."""
    if model_path is not None:
        if ".." in model_path or arch != "llama":
            raise HTTPException(status_code=422, detail="model_path must be a local Hugging Face directory (arch llama, no '..')")
        import os
        if not os.path.isdir(model_path):
            raise HTTPException(status_code=404, detail="model_path is not a local directory (hub ids are not downloaded for planning)")
        try:
            from transformers import AutoConfig
            from models.llama_parallel import from_hf_config
            cfg, name = from_hf_config(AutoConfig.from_pretrained(model_path)), model_path
        except NotImplementedError as e:
            raise HTTPException(status_code=422, detail=f"unsupported architecture: {e}")
    else:
        name = preset or ("llama-1b" if arch == "llama" else "large")
        try:
            cfg = planner.get_cfg(arch, name)
        except KeyError as e:
            raise HTTPException(status_code=422, detail=str(e))
    res = planner.plan(arch, cfg, tp, pp, batch, seq, new_tokens, dtype, gpu_mem_gib, headroom)
    opts = planner.options(arch, cfg, max_gpus, batch, seq, new_tokens, dtype, gpu_mem_gib, headroom) if max_gpus else []
    return {"model": {"name": name, "params": cfg.n_params(), "layers": cfg.n_layers}, "plan": res, "options": opts}


@api.get("/gpus")
def get_gpus():
    return readiness_mod.gpu_query()


@api.get("/jobs")
def list_jobs():
    return [j.to_dict() for j in jobs.list()]


@api.get("/jobs/{jid}")
def get_job(jid: str, tail: int = Query(8000, ge=1000, le=200000)):
    j = jobs.get(jid)
    if not j:
        raise HTTPException(status_code=404, detail="no such job")
    return j.to_dict(with_log=True, tail=tail)


@api.post("/jobs/{jid}/cancel")
def cancel_job(jid: str):
    j = jobs.cancel(jid)
    if not j:
        raise HTTPException(status_code=404, detail="no such job")
    return j.to_dict()


app = FastAPI(title="Multi-GPU-Parallel-Inference dashboard backend")
app.include_router(api)

DIST = ROOT / "frontend" / "dist"
if DIST.is_dir():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="dashboard")
else:
    @app.get("/")
    def index():
        return JSONResponse({"message": "API is up. Build the dashboard with `cd frontend && npm install && npm run build`, "
                                         "or run `npm run dev` (proxies /api to this server).", "docs": "/docs"})

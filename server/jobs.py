"""Runs bench/run_bench.py as a subprocess (one job at a time, since benchmarks must not compete for GPUs).
No shell is involved; stdout/stderr go to a per-job log file; results are appended to <results>/ui_runs.jsonl."""
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional

from server.results import ROOT, lab_results_dir, results_dir
from server.schemas import AutopilotRequest, JobRequest, ProgrammeRequest


class JobError(Exception):
    def __init__(self, msg: str, status: int = 422):
        super().__init__(msg)
        self.status = status


class Job:
    def __init__(self, req, cmd: List[str], log_path: Path, kind: str = "bench", summary: Optional[str] = None):
        self.id = uuid.uuid4().hex[:8]
        self.kind = kind
        self._summary = summary
        self.params = req.model_dump() if req is not None else {}
        self.cmd = cmd
        self.log_path = log_path
        self.status = "running"
        self.created = time.time()
        self.ended: Optional[float] = None
        self.returncode: Optional[int] = None
        self.proc: Optional[subprocess.Popen] = None
        self.cancelled = False

    def summary(self) -> str:
        if self._summary:
            return self._summary
        p = self.params
        mode = f"{p['new_tokens']} new tokens" if p["new_tokens"] else "prefill"
        sys_ = f"TP{p['tp']}×PP{p['pp']} m={p['micro_batches']}" if p["impl"] == "parallel" else p["impl"]
        return f"{sys_} · {p['arch']}/{p['preset']} · batch {p['batch']} · seq {p['seq']} · {mode} · {p['dtype']}"

    def log_tail(self, n: int = 8000) -> str:
        try:
            with open(self.log_path, "rb") as f:
                f.seek(0, os.SEEK_END)
                f.seek(max(0, f.tell() - n))
                return f.read().decode("utf-8", "replace")
        except OSError:
            return ""

    def to_dict(self, with_log: bool = False, tail: int = 8000) -> dict:
        d = {"id": self.id, "kind": self.kind, "status": self.status, "summary": self.summary(), "params": self.params,
             "created": self.created, "ended": self.ended, "returncode": self.returncode}
        if with_log:
            d["log_tail"] = self.log_tail(tail)
        return d


class JobManager:
    def __init__(self):
        self._jobs: Dict[str, Job] = {}
        self._lock = threading.Lock()

    @staticmethod
    def build_cmd(req: JobRequest, cuda: bool, out: Path) -> List[str]:
        n = req.tp * req.pp if req.impl == "parallel" else 1
        cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={n}",
               str(ROOT / "bench" / "run_bench.py"), "--arch", req.arch, "--preset", req.preset, "--impl", req.impl,
               "--tp", str(req.tp), "--pp", str(req.pp), "--micro-batches", str(req.micro_batches),
               "--batch", str(req.batch), "--seq", str(req.seq), "--new-tokens", str(req.new_tokens),
               "--dtype", req.dtype, "--iters", str(req.iters), "--warmup", str(req.warmup), "--instr-iters", "1",
               "--label", req.label, "--out", str(out)]
        if req.model_path:
            cmd += ["--model-path", req.model_path]
        if req.pp_scatter:
            cmd += ["--pp-scatter"]
        if not cuda:
            cmd += ["--backend", "gloo"]
        return cmd

    def _launch(self, req, cmd: List[str], kind: str, summary: Optional[str]) -> Job:
        with self._lock:
            if any(j.status == "running" for j in self._jobs.values()):
                raise JobError("another job is still running", 409)
            logdir = results_dir() / ".ui_logs"
            logdir.mkdir(parents=True, exist_ok=True)
            job = Job(req, cmd, logdir / "pending.log", kind, summary)
            job.log_path = logdir / f"{job.id}.log"
            logf = open(job.log_path, "wb")
            job.proc = subprocess.Popen(cmd, cwd=ROOT, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
            logf.close()
            self._jobs[job.id] = job
        threading.Thread(target=self._watch, args=(job,), daemon=True).start()
        return job

    def start(self, req: JobRequest, caps: dict) -> Job:
        n = req.tp * req.pp if req.impl == "parallel" else 1
        if n > caps["max_procs"]:
            raise JobError(f"tp*pp={n} exceeds the {caps['max_procs']} process(es) this machine allows "
                           f"({'GPUs' if caps['cuda'] else 'CPU processes; set MGPU_MAX_CPU_PROCS to change'})")
        cmd = self.build_cmd(req, caps["cuda"], lab_results_dir() / "ui_runs.jsonl")
        return self._launch(req, cmd, "bench", None)

    @staticmethod
    def build_programme_cmd(req: ProgrammeRequest, out_dir: Path) -> List[str]:
        cmd = [sys.executable, str(ROOT / "bench" / "run_all.py"), "--gpus", str(req.gpus), "--arch", req.arch,
               "--dtype", req.dtype, "--batch", str(req.batch), "--seq", str(req.seq), "--new-tokens", str(req.new_tokens),
               "--out", str(out_dir)]
        if req.model_path:
            cmd += ["--model-path", req.model_path]
        elif req.preset:
            cmd += ["--preset", req.preset]
        if req.gpu_sets:
            cmd += ["--gpu-sets", req.gpu_sets]
        if req.dry_run:
            cmd += ["--dry-run"]
        if req.skip:
            cmd += ["--skip", *req.skip]  # last: nargs='*'
        return cmd

    def start_programme(self, req: ProgrammeRequest, caps: dict) -> Job:
        if not req.dry_run:
            if not caps["cuda"]:
                raise JobError("no CUDA GPU on this machine: the programme can only be previewed (dry_run) here")
            if req.gpus > caps["max_procs"]:
                raise JobError(f"gpus={req.gpus} exceeds the {caps['max_procs']} GPU(s) on this machine")
        out_dir = lab_results_dir() / f"{req.out_name}_{time.strftime('%Y%m%d-%H%M%S')}"
        cmd = self.build_programme_cmd(req, out_dir)
        what = "preview of the experiment programme (dry run)" if req.dry_run else "experiment programme"
        stages = [s for s in ["env", "tests", "baseline", "sweep", "comm", "libs", "analyze"] if s not in req.skip]
        return self._launch(req, cmd, "programme", f"{what} · {req.gpus} GPU(s) · {req.arch} · stages: {', '.join(stages) or 'none'}")

    def start_autopilot(self, req: AutopilotRequest, caps: dict) -> Job:
        if not (req.rehearsal or req.dry_run) and not caps["cuda"]:
            raise JobError("no CUDA GPU on this machine: run the autopilot on the GPU machine, or use rehearsal (CPU, tiny model) or a preview (dry run, optionally with an assumed machine)")
        cmd = [sys.executable, str(ROOT / "bench" / "autopilot.py"), "--out", str(lab_results_dir() / "autopilot"), "--max-gpus", str(req.max_gpus),
               "--headroom", str(req.headroom), "--batch", str(req.batch), "--seq", str(req.seq), "--new-tokens", str(req.new_tokens)]
        for flag, on in (("--rehearsal", req.rehearsal), ("--dry-run", req.dry_run), ("--no-libs", req.no_libs), ("--resume", req.resume),
                         ("--continue-on-test-failure", req.continue_on_test_failure)):
            if on:
                cmd.append(flag)
        if req.assume:
            cmd += ["--assume", req.assume]
        if req.model_path:
            cmd += ["--model-path", req.model_path]
        mode = "CPU rehearsal" if req.rehearsal else (f"preview ({req.assume or 'detected hardware'})" if req.dry_run else "run on GPUs")
        return self._launch(req, cmd, "autopilot", f"autopilot: {mode}")

    def start_gpu_tests(self) -> Job:
        cmd = [sys.executable, "-m", "pytest", str(ROOT / "tests" / "test_gpu_nccl.py"), "-q", "-rs", "-p", "no:cacheprovider"]
        return self._launch(None, cmd, "gpu-tests", "GPU/NCCL equivalence tests (fp32/fp16/bf16; skipped without enough GPUs)")

    def _watch(self, job: Job):
        rc = job.proc.wait()
        with self._lock:
            job.returncode, job.ended = rc, time.time()
            job.status = "cancelled" if job.cancelled else ("done" if rc == 0 else "failed")

    def get(self, jid: str) -> Optional[Job]:
        return self._jobs.get(jid)

    def list(self) -> List[Job]:
        return sorted(self._jobs.values(), key=lambda j: j.created, reverse=True)

    def cancel(self, jid: str) -> Optional[Job]:
        job = self._jobs.get(jid)
        if job and job.status == "running" and job.proc:
            job.cancelled = True
            try:
                if hasattr(os, "killpg"):
                    os.killpg(job.proc.pid, signal.SIGTERM)  # whole torchrun process group
                elif sys.platform == "win32":
                    subprocess.run(["taskkill", "/PID", str(job.proc.pid), "/T", "/F"],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                else:
                    job.proc.terminate()
            except (ProcessLookupError, OSError):
                pass
        return job

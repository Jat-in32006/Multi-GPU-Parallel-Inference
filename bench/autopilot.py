"""Autopilot: on a GPU machine, one command does the whole programme with no further input.

  python bench/autopilot.py --serve              # detect hardware, decide, test, benchmark, analyse, serve the live dashboard
  python bench/autopilot.py --assume 4x24:nvlink --dry-run     # preview what it WOULD do on a hypothetical machine (no GPUs needed)
  python bench/autopilot.py --rehearsal          # whole flow on CPU with a tiny model (proves the machinery, not performance)

Stages: readiness -> decide -> [checkpoint] -> correctness gate -> tier "scaling" -> tier "premise" -> summary.
  readiness   needs >= 2 CUDA GPUs; otherwise it stops with state "blocked" and says what is missing (GPU access).
  decide      from the hardware alone (bench/plan.py arithmetic): dtype, GPU count, which model SHAPE to use, batch/seq, sweeps, link pairs.
  checkpoint  random-weight Hugging Face checkpoint of that shape (models/make_checkpoint.py) so ours, HF, DeepSpeed and vLLM load the SAME model.
  gate        GPU/NCCL equivalence tests. If they fail the benchmarks are NOT run (a fast wrong implementation proves nothing).
  tiers       bench/run_all.py per tier: "scaling" = largest model that fits ONE GPU (gives a baseline and scaling efficiency);
              "premise" = smallest model that does NOT fit one GPU but fits across the GPUs (the project's premise; no single-GPU baseline).
  summary     AUTOPILOT_SUMMARY.md: what was decided and why, what ran, what failed, where the results are.
Status is written continuously to <out>/status.json (the dashboard's Autopilot tab reads it). Exit codes: 0 ok, 2 bad usage, 3 blocked (no GPUs / nothing fits), 4 gate failed.

Not automatic: the written analysis of the results (the dashboard's Report tab), and choosing a real, licensed model if the client names one.
Never run on real GPUs by the author: expect first-contact fixes (see docs/autopilot.md).
"""
import argparse
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
from typing import Callable, Dict, List, Optional

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bench import plan as planner  # noqa: E402
from models.llama_parallel import LLAMA_PRESETS  # noqa: E402
from server import readiness  # noqa: E402

CANDIDATES = ["llama-1b", "llama-3b", "llama-8b", "llama-13b", "llama-34b", "llama-70b"]  # ascending size
STAGE_LABELS = {"readiness": "Check hardware", "decide": "Decide what to run", "checkpoint": "Generate model weights", "gate": "GPU correctness tests",
                "tier-scaling": "Scaling programme (model fits one GPU)", "tier-premise": "Premise programme (model needs several GPUs)", "summary": "Write summary"}
EXIT = {"ok": 0, "usage": 2, "blocked": 3, "gate": 4}


# ----------------------------------------------------------------------------------------------- hardware
def hardware_from_readiness(r: dict) -> dict:
    ids = {c["id"]: c["status"] for c in r["checks"]}
    return {"n": r["gpu_count"], "mem_gib": r.get("gpu_mem_gib_min"), "bf16": bool(r.get("bf16_native")), "topology": r["topology"],
            "cuda": ids.get("cuda") in ("ok", "warn"), "names": [g["name"] for g in r["gpus"]],
            "libs": {k: ids.get(k) == "ok" for k in ("deepspeed", "vllm")}, "ready": r["ready"], "blockers": r["blockers"], "source": "detected"}


def synthetic_topology(n: int, link: str) -> Optional[dict]:
    """A `nvidia-smi topo -m`-shaped matrix for a hypothetical box: nvlink = all NV4; pcie = PHB inside pairs, SYS across; mixed = NV4 inside pairs, SYS across."""
    def tok(i, j):
        if i == j:
            return "X"
        same_pair = i // 2 == j // 2
        return {"nvlink": "NV4", "pcie": "PHB" if same_pair else "SYS", "mixed": "NV4" if same_pair else "SYS"}[link]
    text = "        " + "    ".join(f"GPU{i}" for i in range(n)) + "    CPU Affinity\n"
    text += "\n".join(f"GPU{i}    " + "    ".join(tok(i, j) for j in range(n)) + "    0-31" for i in range(n))
    return readiness.parse_topology(text)


def assumed_hardware(spec: str) -> dict:
    m = re.fullmatch(r"(\d+)x(\d+(?:\.\d+)?)(?::(nvlink|pcie|mixed))?", spec)
    if not m:
        raise ValueError(f"--assume expects NxMEM[:link], e.g. 4x24:nvlink (got '{spec}')")
    n, mem, link = int(m.group(1)), float(m.group(2)), m.group(3) or "pcie"
    return {"n": n, "mem_gib": mem, "bf16": mem >= 24, "topology": synthetic_topology(n, link) if n > 1 else None, "cuda": True, "names": [f"assumed {mem:g} GiB GPU"] * n,
            "libs": {"deepspeed": False, "vllm": False}, "ready": True, "blockers": [], "source": f"assumed ({spec}); bf16 assumed iff >= 24 GiB"}


def rehearsal_hardware() -> dict:
    return {"n": 2, "mem_gib": 1.0, "bf16": False, "topology": None, "cuda": False, "names": ["CPU process"] * 2, "libs": {"deepspeed": False, "vllm": False},
            "ready": True, "blockers": [], "source": "CPU rehearsal (2 gloo processes, tiny model)"}


# ----------------------------------------------------------------------------------------------- decisions
LINK_RANK = {"NV": 0, "PIX": 1, "PXB": 2, "PHB": 3, "NODE": 4, "SYS": 5}


def _rank(tok: str) -> int:
    return LINK_RANK["NV"] if tok.startswith("NV") else LINK_RANK.get(tok, 9)


def gpu_sets_from_topology(topo: Optional[dict]) -> str:
    """Fastest and slowest GPU pair, if they differ in link class: the interconnect comparison (PDF: NVLink vs PCIe). '' if every pair is alike."""
    if not topo or topo["n"] < 3:
        return ""
    pairs = [(i, j, topo["matrix"][i][j]) for i in range(topo["n"]) for j in range(i + 1, topo["n"])]
    best = min(pairs, key=lambda p: (_rank(p[2]), p[0], p[1]))
    worst = max(pairs, key=lambda p: (_rank(p[2]), -p[0], -p[1]))
    if _rank(best[2]) == _rank(worst[2]):
        return ""
    return f"{best[0]},{best[1]};{worst[0]},{worst[1]}"


def fmt_params(n: float) -> str:
    return f"{n / 1e6:.2f}M" if n < 1e8 else f"{n / 1e9:.2f}B"


def decide(hw: dict, *, headroom: float = 0.25, batch: int = 16, seq: int = 512, new_tokens: int = 32, max_gpus: int = 8,
           rehearsal: bool = False, real_model=None) -> dict:
    """Pure function: hardware (+ options) -> plan. `real_model` = (name, LlamaCfg) overrides the candidate presets (a client-specified model)."""
    notes: List[str] = []
    n = min(hw["n"], max_gpus)
    mem = hw["mem_gib"]
    if n < 2 and not rehearsal:
        return {"ok": False, "errors": [f"needs at least 2 GPUs in one machine (found {hw['n']}): this is the one thing the project is waiting for"], "notes": notes}
    if not mem:
        return {"ok": False, "errors": ["could not determine GPU memory"], "notes": notes}
    dtype = "fp32" if rehearsal else ("bf16" if hw["bf16"] else "fp16")
    notes.append(f"{n} GPU(s) x {mem:.1f} GiB; dtype {dtype} ({'rehearsal' if rehearsal else 'bf16 natively supported' if hw['bf16'] else 'no native bf16: fp16'}).")
    if rehearsal:
        batch, seq, new_tokens = 4, 8, 4
        cands = [("llama-tiny", LLAMA_PRESETS["llama-tiny"])]
    elif real_model:
        cands = [real_model]
    else:
        cands = [(c, LLAMA_PRESETS[c]) for c in CANDIDATES]

    def fits(cfg, tp, pp, b, s):
        return planner.plan("llama", cfg, tp, pp, b, s, new_tokens, dtype, mem, headroom)["fits"]

    def best_fit(cfg, b, s):
        opts = [o for o in planner.options("llama", cfg, n, b, s, new_tokens, dtype, mem, headroom) if o["valid"] and o["fits"]]
        return opts[0] if opts else None

    info = {}
    for name, cfg in cands:
        # classify by whether the MODEL fits (batch 1): a too-large requested batch must shrink the batch, not disqualify the model
        info[name] = {"cfg": cfg, "one": bool(fits(cfg, 1, 1, 1, min(seq, cfg.max_seq - new_tokens))), "some": best_fit(cfg, 1, min(seq, cfg.max_seq - new_tokens)) is not None}
    fit_one = [nm for nm, _ in cands if info[nm]["one"]]
    scaling_name = fit_one[-1] if fit_one else None
    premise_name = next((nm for nm, _ in cands if not info[nm]["one"] and info[nm]["some"]), None)
    if not rehearsal and not scaling_name and not premise_name:
        return {"ok": False, "errors": [f"no candidate model fits {n} x {mem:.0f} GiB even split across all GPUs with {headroom:.0%} headroom"], "notes": notes}

    def tier(name, kind):
        cfg = info[name]["cfg"]
        b = batch
        sq = min(seq, cfg.max_seq - new_tokens)
        probe = (lambda bb: fits(cfg, 1, 1, bb, sq)) if kind == "scaling" else (lambda bb: best_fit(cfg, bb, sq) is not None)
        while b > 1 and not probe(b):
            b //= 2
        if b != batch:
            notes.append(f"{name}: batch reduced {batch} -> {b} so the KV cache fits.")
        maxs = cfg.max_seq - new_tokens
        seqs = [x for x in ((16,) if rehearsal else (128, 512, 2048)) if x <= maxs]
        batches = [x for x in ((2,) if rehearsal else (1, 4, 16, 64)) if probe(x)]
        seqs = [x for x in seqs if (fits(cfg, 1, 1, b, x) if kind == "scaling" else best_fit(cfg, b, x) is not None)]
        seq_used = min(seq, maxs)
        return {"preset": name, "params_b": round(cfg.n_params() / 1e9, 5), "batch": b, "seq": seq_used, "new_tokens": new_tokens,
                "micro": [m for m in (1, 2, 4, 8) if m <= b][:2 if rehearsal else 4], "batch_sweep": batches, "seq_sweep": seqs,
                "one_gpu_gib": round(planner.plan("llama", cfg, 1, 1, b, seq_used, new_tokens, dtype, mem, headroom)["max_gpu_total_gib"], 4),
                "best_split": (lambda o: {"tp": o["tp"], "pp": o["pp"], "gib_per_gpu": round(o["max_gpu_total_gib"], 4)})(best_fit(cfg, b, seq_used)) if best_fit(cfg, b, seq_used) else None}

    scaling = tier(scaling_name, "scaling") if scaling_name else None
    premise = tier(premise_name, "premise") if premise_name else None
    if scaling:
        notes.append(f"scaling tier: {scaling_name} ({fmt_params(info[scaling_name]['cfg'].n_params())}) is the largest candidate that fits ONE GPU ({scaling['one_gpu_gib']:.3g} GiB of {mem:.3g}): a single-GPU baseline exists, so scaling efficiency can be computed.")
    else:
        notes.append("no candidate fits one GPU: no single-GPU baseline is possible, so scaling efficiency will be unavailable (the PDF says baseline 'if the model fits').")
    if premise:
        notes.append(f"premise tier: {premise_name} ({fmt_params(info[premise_name]['cfg'].n_params())}) does NOT fit one GPU ({premise['one_gpu_gib']:.3g} GiB) but fits split across GPUs (best: TP{premise['best_split']['tp']}xPP{premise['best_split']['pp']}, {premise['best_split']['gib_per_gpu']:.3g} GiB per GPU): the project's premise, demonstrated.")
    elif not rehearsal:
        notes.append("premise NOT demonstrated: every candidate model fits one GPU here. Ask the client for a larger model (a bigger model path via --model-path), or use GPUs with less memory.")
    libs = [k for k in ("deepspeed", "vllm") if hw["libs"].get(k)]
    notes.append(("library comparison with " + " and ".join(libs)) if libs else "library comparison skipped: neither DeepSpeed nor vLLM is installed (see requirements-gpu.txt).")
    gs = gpu_sets_from_topology(hw["topology"])
    notes.append(f"interconnect comparison on GPU pairs '{gs}' (fastest vs slowest link)." if gs else "interconnect comparison pairs: none (all GPU pairs use the same link class, or topology unavailable).")
    return {"ok": True, "errors": [], "notes": notes, "gpus": n, "dtype": dtype, "gpu_mem_gib": mem, "headroom": headroom, "libs": libs, "gpu_sets": gs,
            "scaling": scaling, "premise": premise, "backend": "gloo" if rehearsal else None}


# ----------------------------------------------------------------------------------------------- orchestration
class Status:
    """Continuously written status.json: the dashboard polls it. Atomic replace so readers never see a partial file."""
    def __init__(self, path: pathlib.Path, mode: str):
        self.path = path
        self.d = {"version": 1, "state": "running", "mode": mode, "started": time.time(), "updated": time.time(), "message": "", "hardware": None,
                  "decisions": None, "stages": [], "outputs": {}}

    def add(self, sid: str, label: Optional[str] = None):
        if not any(s["id"] == sid for s in self.d["stages"]):
            self.d["stages"].append({"id": sid, "label": label or STAGE_LABELS.get(sid, sid), "state": "pending", "started": None, "ended": None, "detail": ""})
        self.write()

    def stage(self, sid: str, state: str, detail: Optional[str] = None):
        s = next(x for x in self.d["stages"] if x["id"] == sid)
        s["state"] = state
        if state == "running":
            s["started"] = time.time()
        if state in ("done", "warn", "failed", "skipped"):
            s["ended"] = time.time()
        if detail is not None:
            s["detail"] = detail
        self.write()

    def get(self, sid: str) -> dict:
        return next((x for x in self.d["stages"] if x["id"] == sid), {})

    def overall(self, state: str, message: str = ""):
        self.d["state"], self.d["message"] = state, message
        self.write()

    def write(self):
        self.d["updated"] = time.time()
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.d, indent=2, default=str))
        os.replace(tmp, self.path)


def real_runner(cmd: List[str], log: pathlib.Path, env: Optional[dict] = None) -> int:
    with open(log, "ab") as f:
        f.write(("\n$ " + " ".join(str(c) for c in cmd) + "\n").encode())
        f.flush()
        try:
            return subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, cwd=ROOT, env=env).returncode
        except FileNotFoundError as e:
            f.write(f"command not found: {e.filename}\n".encode())
            return 127


def failures_in_log(log: pathlib.Path, start_offset: int) -> List[str]:
    """run_all prints '+ <cmd>' before each step and '!! failed' after a failing one and keeps going: collect those so the stage can be 'warn'."""
    try:
        text = log.read_bytes()[start_offset:].decode("utf-8", "replace")
    except OSError:
        return []
    out, last = [], ""
    for line in text.splitlines():
        if line.startswith("+ "):
            last = line[2:]
        elif line.startswith("!! failed") or line.startswith("!! command not found"):
            out.append(last[-160:])
    return out


def tier_cmd(name: str, d: dict, t: dict, out_dir: pathlib.Path, model_dir: Optional[pathlib.Path], first_tier: bool) -> List[str]:
    skip = ["env", "tests"] + ([] if d["libs"] else ["libs"]) + (["baseline"] if name == "premise" else []) + ([] if first_tier else ["comm"])
    cmd = [sys.executable, str(ROOT / "bench" / "run_all.py"), "--gpus", str(d["gpus"]), "--arch", "llama", "--dtype", d["dtype"], "--batch", str(t["batch"]),
           "--seq", str(t["seq"]), "--new-tokens", str(t["new_tokens"]), "--micro", *map(str, t["micro"]), "--batch-sweep", *map(str, t["batch_sweep"]),
           "--seq-sweep", *map(str, t["seq_sweep"]), "--label", name, "--out", str(out_dir)]
    cmd += ["--model-path", str(model_dir)] if model_dir else ["--preset", t["preset"]]
    if d["gpu_sets"] and first_tier:
        cmd += ["--gpu-sets", d["gpu_sets"]]
    if d["backend"]:
        cmd += ["--backend", d["backend"]]
    return cmd + ["--skip", *skip]


def run(args, *, hw: Optional[dict] = None, runner: Optional[Callable] = None) -> int:
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = out / "autopilot.log"
    mode = "rehearsal" if args.rehearsal else "preview" if args.dry_run else "gpu"
    prev = None
    if args.resume and (out / "status.json").exists():
        try:
            prev = json.loads((out / "status.json").read_text())
        except json.JSONDecodeError:
            prev = None
    if not args.resume and not args.dry_run:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for sub in ("scaling", "premise"):  # hidden dir: the dashboard ignores it, so earlier runs never mix with this one
            if (out / sub).exists():
                (out / f".archive-{stamp}").mkdir(exist_ok=True)
                os.replace(out / sub, out / f".archive-{stamp}" / sub)
    st = Status(out / "status.json", mode)
    for sid in ("readiness", "decide", "checkpoint", "gate", "tier-scaling", "tier-premise", "summary"):
        st.add(sid)
    run_cmd = runner or real_runner
    dry = args.dry_run
    commands: List[str] = []

    def exec_cmd(cmd, env=None) -> int:
        commands.append(" ".join(str(c) for c in cmd))
        return 0 if dry else run_cmd(cmd, log, env)

    def was_done(sid):
        return bool(prev) and next((s for s in prev["stages"] if s["id"] == sid), {}).get("state") in ("done", "warn")

    def finish(state, message, code):
        st.d["commands"] = commands
        st.overall(state, message)
        if state in ("done", "partial"):
            write_summary(out, st.d)
        return code

    # 1. hardware
    st.stage("readiness", "running")
    if args.assume:
        if not dry:
            st.stage("readiness", "failed", "--assume only makes sense with --dry-run (it simulates hardware)")
            return finish("blocked", "--assume requires --dry-run", EXIT["usage"])
        hw = assumed_hardware(args.assume)
    elif args.rehearsal:
        hw = rehearsal_hardware()
    elif hw is None:
        hw = hardware_from_readiness(readiness.check(args.model_path, 2))
    st.d["hardware"] = {k: v for k, v in hw.items() if k != "topology"} | {"link_classes": sorted({k for row in (hw["topology"] or {"kinds": []})["kinds"] for k in row if k != "self"})}
    if not hw["cuda"] and not (args.rehearsal or args.assume):
        st.stage("readiness", "failed", "no CUDA GPUs visible")
        return finish("blocked", "Waiting for GPU access: no CUDA GPU is visible to PyTorch. Everything else is ready; nothing else is needed.", EXIT["blocked"])
    st.stage("readiness", "done", f"{hw['n']} GPU(s), {hw['mem_gib']:.1f} GiB each [{hw['source']}]")

    # 2. decide
    st.stage("decide", "running")
    real_model = None
    if args.model_path:
        from transformers import AutoConfig
        from models.llama_parallel import from_hf_config
        real_model = (args.model_path, from_hf_config(AutoConfig.from_pretrained(args.model_path)))
    d = decide(hw, headroom=args.headroom, batch=args.batch, seq=args.seq, new_tokens=args.new_tokens, max_gpus=args.max_gpus, rehearsal=args.rehearsal, real_model=real_model)
    st.d["decisions"] = d
    if args.no_libs and d["ok"]:
        d["libs"] = []
    if not d["ok"]:
        st.stage("decide", "failed", "; ".join(d["errors"]))
        return finish("blocked", "; ".join(d["errors"]), EXIT["blocked"])
    st.stage("decide", "done", f"{d['dtype']}, {d['gpus']} GPUs; scaling={d['scaling']['preset'] if d['scaling'] else '-'}; premise={d['premise']['preset'] if d['premise'] else '-'}")
    tiers = [(n_, d[n_]) for n_ in ("scaling", "premise") if d[n_]]
    if d["libs"] and not real_model and not dry:  # a generated checkpoint is as big as the model: never start writing it without room
        need = sum(t["params_b"] * 1e9 * (4 if d["dtype"] == "fp32" else 2) for _, t in tiers)
        free = shutil.disk_usage(out).free
        if need > 0.9 * free:
            d["libs"] = []
            d["notes"].append(f"library comparison skipped: generating the model weights needs {need / 1e9:.0f} GB but only {free / 1e9:.0f} GB of disk is free (use --model-path with an existing checkpoint, or free space).")

    # 3. checkpoints (only when a library comparison needs a real model directory)
    model_dirs: Dict[str, Optional[pathlib.Path]] = {n_: None for n_, _ in tiers}
    if d["libs"] or real_model:
        st.stage("checkpoint", "running")
        for n_, t in tiers:
            if real_model:
                model_dirs[n_] = pathlib.Path(args.model_path)
                continue
            mdir = out / "models" / t["preset"]
            if not dry and not (mdir / "model.safetensors.index.json").exists():
                rc = exec_cmd([sys.executable, "-m", "models.make_checkpoint", "--preset", t["preset"], "--dtype", d["dtype"], "--out", str(mdir)])
                if rc:
                    st.stage("checkpoint", "failed", f"could not generate {t['preset']}")
                    return finish("failed", "checkpoint generation failed", 1)
            else:
                commands.append(f"python -m models.make_checkpoint --preset {t['preset']} --dtype {d['dtype']} --out {mdir}")
            model_dirs[n_] = mdir
        st.stage("checkpoint", "done", "; ".join(f"{t['preset']} -> {model_dirs[n_]}" for n_, t in tiers))
    else:
        st.stage("checkpoint", "skipped", "not needed: no library comparison planned and no external model")

    # 4. correctness gate
    if was_done("gate"):
        st.stage("gate", "done", "resumed: already passed in an earlier run")
    else:
        st.stage("gate", "running")
        gate_cmd = [sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", str(ROOT / "tests" / ("test_tp_layers.py" if args.rehearsal else "test_gpu_nccl.py"))]
        rc = exec_cmd(gate_cmd)
        if dry:
            st.stage("gate", "skipped", f"dry run: would run {pathlib.Path(gate_cmd[-1]).name} (GPU/NCCL equivalence tests); nothing was executed")
        elif rc:
            st.stage("gate", "failed", f"exit code {rc}: see autopilot.log")
            if not args.continue_on_test_failure:
                st.stage("tier-scaling", "skipped", "correctness gate failed")
                st.stage("tier-premise", "skipped", "correctness gate failed")
                return finish("failed", "GPU correctness tests FAILED: benchmarks were not run (a fast wrong implementation proves nothing). Fix the failure in autopilot.log.", EXIT["gate"])
        else:
            st.stage("gate", "done", "GPU/NCCL equivalence tests passed" if not args.rehearsal else "rehearsal gate (CPU tensor-parallel layer tests) passed")

    # 5. tiers
    bad = False
    for idx, sid in enumerate(("scaling", "premise")):
        stage_id = f"tier-{sid}"
        t = d[sid]
        if not t:
            st.stage(stage_id, "skipped", "no model qualifies for this tier on this hardware (see decisions)")
            continue
        if was_done(stage_id):
            st.stage(stage_id, "done", "resumed: already completed in an earlier run")
            continue
        st.stage(stage_id, "running", f"{t['preset']} ({fmt_params(t['params_b'] * 1e9)}), batch {t['batch']}, seq {t['seq']}")
        tdir = out / sid
        offset = log.stat().st_size if log.exists() else 0
        cmd = tier_cmd(sid, d, t, tdir, model_dirs.get(sid), first_tier=(sid == tiers[0][0]))
        rc = exec_cmd(cmd)
        fails = [] if dry else failures_in_log(log, offset)
        st.d["outputs"][sid] = str(tdir)
        if rc:
            bad = True
            st.stage(stage_id, "failed", f"run_all exit code {rc}")
        elif fails:
            st.stage(stage_id, "warn", f"{len(fails)} sub-step(s) failed and were skipped; first: {fails[0]}")
        elif dry:
            st.stage(stage_id, "skipped", f"dry run: would run run_all.py for {t['preset']} (see Commands below); nothing was executed")
        else:
            st.stage(stage_id, "done", f"results in {tdir}")
    st.stage("summary", "running")
    state = "partial" if bad else "done"
    st.stage("summary", "done", "AUTOPILOT_SUMMARY.md")
    msg = "Preview only: nothing was executed." if dry else ("Finished with failures: see the stage list." if bad else "Finished. Next: write the analysis in the dashboard's Report tab.")
    return finish(state, msg, 1 if bad else 0)


def write_summary(out: pathlib.Path, d: dict):
    L = ["# Autopilot summary", "", f"- mode: **{d['mode']}**, state: **{d['state']}**", f"- hardware: {d['hardware']['n']} x {d['hardware'].get('mem_gib')} GiB ({d['hardware'].get('source')})", ""]
    dec = d.get("decisions") or {}
    L += ["## Decisions and why", ""] + [f"- {n}" for n in dec.get("notes", [])] + ["", "## Stages", "", "| stage | state | detail |", "|---|---|---|"]
    L += [f"| {s['label']} | {s['state']} | {str(s['detail']).replace('|', '/')} |" for s in d["stages"]]
    L += ["", "## Planned/executed commands", ""] + [f"    {c}" for c in d.get("commands", [])]
    L += ["", "## Results", ""] + [f"- {k}: `{v}` (raw.jsonl, comm.jsonl, plots/, report_draft.md)" for k, v in d.get("outputs", {}).items()]
    L += ["", "## What is NOT automatic", "", "The written analysis and conclusions (dashboard -> Report tab) and the choice of a real, licensed model if the client names one.", ""]
    (out / "AUTOPILOT_SUMMARY.md").write_text("\n".join(L))


def serve(out: pathlib.Path, host: str, port: int) -> subprocess.Popen:
    if host not in ("127.0.0.1", "localhost", "::1") and not os.environ.get("MGPU_TOKEN"):
        raise SystemExit("refusing to serve on a non-local host without MGPU_TOKEN (the dashboard can start processes)")
    env = dict(os.environ, MGPU_RESULTS_DIR=str(out.parent))
    return subprocess.Popen([sys.executable, "-m", "uvicorn", "server.app:app", "--host", host, "--port", str(port)], cwd=ROOT, env=env)


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "results" / "autopilot"))
    ap.add_argument("--dry-run", action="store_true", help="decide and list every command, execute nothing")
    ap.add_argument("--assume", default=None, help="with --dry-run: pretend the hardware is NxMEM[:nvlink|pcie|mixed], e.g. 4x24:nvlink")
    ap.add_argument("--rehearsal", action="store_true", help="whole flow on CPU with a tiny model (2 gloo processes)")
    ap.add_argument("--resume", action="store_true", help="skip stages already done in <out>/status.json")
    ap.add_argument("--max-gpus", type=int, default=8)
    ap.add_argument("--headroom", type=float, default=0.25, help="memory fraction kept free for activations/CUDA context (assumption; see bench/plan.py)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--new-tokens", type=int, default=32)
    ap.add_argument("--model-path", default=None, help="a real local Hugging Face checkpoint (llama/qwen2 family) instead of generated random-weight models")
    ap.add_argument("--no-libs", action="store_true", help="skip the DeepSpeed/vLLM comparison even if installed")
    ap.add_argument("--continue-on-test-failure", action="store_true", help="run the benchmarks even if the GPU correctness gate fails (not recommended)")
    ap.add_argument("--serve", action="store_true", help="start the live dashboard and keep it up after the run")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse(argv)
    if sum([bool(a.rehearsal), bool(a.assume)]) > 1:
        print("--rehearsal and --assume are mutually exclusive", file=sys.stderr)
        return EXIT["usage"]
    server = serve(pathlib.Path(a.out), a.host, a.port) if a.serve else None
    if server:
        print(f"dashboard: http://{a.host}:{a.port}/  (Autopilot tab shows live progress)", flush=True)
    try:
        code = run(a)
        print(json.loads((pathlib.Path(a.out) / "status.json").read_text())["message"], flush=True)
        if server:
            print("autopilot finished; dashboard stays up (Ctrl-C to stop)", flush=True)
            server.wait()
        return code
    except KeyboardInterrupt:
        return 130
    finally:
        if server and server.poll() is None:
            server.terminate()


if __name__ == "__main__":
    sys.exit(main())

"""Is this machine ready for the GPU programme? Checks hardware, topology, NCCL, libraries and (optionally) a model.
Usable from the dashboard (GET /api/readiness) or the command line:  python -m server.readiness [--model PATH] [--tp N]

Statuses: ok | warn | fail | info.  `ready` is true only if the hard requirements for multi-GPU runs are met."""
import argparse
import importlib.util  # noqa: F401
import json
import os
import re
import shutil
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import List, Optional

LINK_NAMES = {
    "X": "self",
    "PIX": "PCIe (same switch)",
    "PXB": "PCIe (several switches)",
    "PHB": "PCIe (host bridge)",
    "NODE": "PCIe (same NUMA node, across host bridges)",
    "SYS": "across CPU sockets (slowest)",
}


def link_class(tok: str) -> str:
    if tok.startswith("NV"):
        return f"NVLink ({tok[2:] or '?'} link{'s' if tok[2:] not in ('', '1') else ''})"
    return LINK_NAMES.get(tok, tok)


def parse_topology(text: str) -> Optional[dict]:
    """Parse `nvidia-smi topo -m` into {n, matrix[i][j] (raw token), kinds[i][j] (readable), nvlink_pairs, pcie_pairs}.
    Returns None if no GPU matrix is found."""
    lines = [l.rstrip() for l in text.splitlines() if l.strip()]
    hdr_i = next((i for i, l in enumerate(lines) if re.match(r"^\s*GPU0(\s|$)", l) and "GPU1" in l), None)
    if hdr_i is None:
        return None
    hdr = lines[hdr_i].split()
    n = sum(1 for t in hdr if re.fullmatch(r"GPU\d+", t))
    if n == 0:
        return None
    matrix: List[List[str]] = []
    for l in lines[hdr_i + 1:]:
        toks = l.split()
        if toks and re.fullmatch(r"GPU\d+", toks[0]) and len(toks) >= n + 1:
            matrix.append(toks[1:n + 1])
        if len(matrix) == n:
            break
    if len(matrix) != n:
        return None
    nvl, pcie = [], []
    for i in range(n):
        for j in range(i + 1, n):
            (nvl if matrix[i][j].startswith("NV") else pcie).append([i, j, matrix[i][j]])
    return {"n": n, "matrix": matrix, "kinds": [[link_class(t) for t in row] for row in matrix],
            "nvlink_pairs": nvl, "pcie_pairs": pcie}


def _run(cmd, timeout=20) -> Optional[str]:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.stdout if r.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def gpu_query() -> List[dict]:
    out = _run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,utilization.gpu,driver_version",
                "--format=csv,noheader,nounits"])
    gpus = []
    for line in (out or "").splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) == 6:
            gpus.append({"index": int(p[0]), "name": p[1], "mem_total_mib": int(p[2]), "mem_used_mib": int(p[3]),
                         "util_pct": int(p[4]), "driver": p[5]})
    return gpus


def _ver(pkg: str) -> Optional[str]:
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None


def check_model(path: str, tp: int) -> List[dict]:
    """Can our loader run this model at this TP degree? (local directories only; hub ids are reported as info)"""
    c = []
    add = lambda i, l, s, d, fix="": c.append({"id": i, "label": l, "status": s, "detail": d, "fix": fix})  # noqa: E731
    if not os.path.isdir(path):
        add("model", f"Model '{path}'", "info", "Not a local directory: treated as a Hugging Face id; it will be downloaded when a run starts "
            "(needs network access; check the model's licence, PDF p.2).")
        return c
    has_st = any(f.endswith(".safetensors") for f in os.listdir(path))
    add("model_files", "Model weights (.safetensors)", "ok" if has_st else "fail",
        "found" if has_st else "no .safetensors files in the directory", "" if has_st else "Our loader reads safetensors checkpoints only.")
    try:
        from transformers import AutoConfig
        from models.llama_parallel import from_hf_config
        cfg = from_hf_config(AutoConfig.from_pretrained(path))
        add("model_arch", "Architecture supported by our TP loader", "ok", f"{cfg.n_layers} layers, hidden {cfg.hidden}, {cfg.n_heads} heads / {cfg.n_kv_heads} KV heads, "
            f"~{cfg.n_params() / 1e9:.2f}B parameters")
        try:
            cfg.check_tp(tp)
            add("model_tp", f"Divisible by TP={tp}", "ok", "heads, KV heads and FFN size divide evenly")
        except ValueError as e:
            add("model_tp", f"Divisible by TP={tp}", "fail", str(e), "Pick a TP degree that divides the head and KV-head counts.")
    except NotImplementedError as e:
        add("model_arch", "Architecture supported by our TP loader", "fail", str(e), "See docs/architecture.md (known limitations).")
    except Exception as e:  # noqa: BLE001
        add("model_arch", "Architecture supported by our TP loader", "fail", f"{type(e).__name__}: {e}")
    return c


def check(model_path: Optional[str] = None, tp: int = 2) -> dict:
    checks: List[dict] = []
    add = lambda i, l, s, d, fix="": checks.append({"id": i, "label": l, "status": s, "detail": d, "fix": fix})  # noqa: E731
    add("python", "Python", "ok", sys.version.split()[0])
    gpus = gpu_query()
    try:
        import torch
        add("torch", "PyTorch", "ok", f"{torch.__version__} (CUDA build {torch.version.cuda})")
        cuda = torch.cuda.is_available()
        n = torch.cuda.device_count() if cuda else 0
        nccl = torch.distributed.is_nccl_available() if hasattr(torch.distributed, "is_nccl_available") else False
    except ImportError:
        torch, cuda, n, nccl = None, False, 0, False
        add("torch", "PyTorch", "fail", "not installed", "Install the CUDA build from pytorch.org.")
    if torch is not None and not cuda:
        add("cuda", "CUDA GPUs visible to PyTorch", "fail", "none: CPU-only PyTorch build or no GPU/driver",
            "This is the one thing the project is waiting for: a machine with >= 2 NVIDIA GPUs and the CUDA build of PyTorch.")
    elif cuda:
        detail = f"{n} GPU(s): " + ", ".join(g["name"] for g in gpus) if gpus else f"{n} GPU(s)"
        add("cuda", "CUDA GPUs visible to PyTorch", "ok" if n >= 2 else "warn", detail,
            "" if n >= 2 else "Tensor/pipeline parallelism needs >= 2 GPUs in one machine (4 is better, PDF p.10).")
    bf16, mem_min = False, None
    if torch is not None and cuda:
        try:
            bf16 = bool(torch.cuda.is_bf16_supported(including_emulation=False))
        except TypeError:  # older torch: the plain call reports native support
            bf16 = bool(torch.cuda.is_bf16_supported())
        mem_min = (min(g["mem_total_mib"] for g in gpus) / 1024) if gpus else \
            min(torch.cuda.get_device_properties(i).total_memory for i in range(n)) / 1024 ** 3
    add("nccl", "NCCL backend available", "ok" if nccl else ("fail" if cuda else "info"), "yes" if nccl else "no (needs the CUDA build of PyTorch on Linux)")
    topo_text = _run(["nvidia-smi", "topo", "-m"])
    topo = parse_topology(topo_text) if topo_text else None
    if topo:
        kinds = sorted({k for row in topo["kinds"] for k in row if k != "self"})
        add("topology", "GPU interconnect (nvidia-smi topo -m)", "ok", "; ".join(kinds) or "single GPU")
    else:
        add("topology", "GPU interconnect (nvidia-smi topo -m)", "info", "not available (no NVIDIA driver / single GPU)")
    for pkg, why in [("transformers", "Llama/Qwen2 loading and the Hugging Face baseline"), ("safetensors", "sharded weight loading"),
                     ("deepspeed", "DeepSpeed-Inference comparison (PDF)"), ("vllm", "vLLM tensor-parallel comparison (PDF)")]:
        v = _ver(pkg)
        add(pkg, pkg, "ok" if v else ("warn" if pkg in ("deepspeed", "vllm") else "fail"), v or f"not installed ({why})",
            "" if v else f"pip install {pkg}" + ("  (may need its own virtualenv: version conflicts with torch)" if pkg in ("deepspeed", "vllm") else ""))
    add("nsys", "Nsight Systems (nsys)", "ok" if shutil.which("nsys") else "info", shutil.which("nsys") or "not found: use the torch profiler (--torch-profiler)")
    from server.results import results_dir
    rd = results_dir()
    try:
        rd.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(rd).free / 1e9
        add("results", "Results directory writable", "ok" if os.access(rd, os.W_OK) else "fail", f"{rd} ({free:.1f} GB free)")
    except OSError as e:
        add("results", "Results directory writable", "fail", str(e))
    if model_path:
        checks.extend(check_model(model_path, tp))
    hard = [c for c in checks if c["id"] in ("torch", "cuda", "nccl", "transformers", "safetensors")]
    ready = bool(hard) and all(c["status"] == "ok" for c in hard) and n >= 2
    blockers = [c["label"] for c in checks if c["status"] == "fail"]
    return {"ready": ready, "blockers": blockers, "checks": checks, "gpus": gpus, "topology": topo,
            "topology_text": topo_text, "gpu_count": n, "bf16_native": bf16, "gpu_mem_gib_min": mem_min}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    r = check(a.model, a.tp)
    if a.json:
        print(json.dumps(r, indent=2))
    else:
        icon = {"ok": "[ ok ]", "warn": "[warn]", "fail": "[FAIL]", "info": "[info]"}
        for c in r["checks"]:
            print(f'{icon[c["status"]]} {c["label"]}: {c["detail"]}' + (f'\n         -> {c["fix"]}' if c["fix"] and c["status"] != "ok" else ""))
        print("\nREADY for the multi-GPU programme" if r["ready"] else "\nNOT READY: " + ("; ".join(r["blockers"]) or "needs >= 2 GPUs"))
    sys.exit(0 if r["ready"] else 1)

"""Print environment/version info as JSON.
Usage: python scripts/record_env.py > results/env_YYYYMMDD.json"""
import json, platform, subprocess, sys
from importlib import metadata


def run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:
        return f"unavailable ({e})"


def ver(pkg):
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None


info = {
    "python": sys.version,
    "platform": platform.platform(),
    "packages": {p: ver(p) for p in ["torch", "deepspeed", "vllm", "transformers", "numpy"]},
}
try:
    import torch
    info["torch_cuda"] = torch.version.cuda
    info["cuda_available"] = torch.cuda.is_available()
    info["gpu_count"] = torch.cuda.device_count()
    info["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    try:
        info["nccl"] = ".".join(map(str, torch.cuda.nccl.version()))
    except Exception:
        info["nccl"] = None
except ImportError:
    info["torch"] = "not installed"
info["nvidia_smi"] = run(["nvidia-smi"])
info["topology"] = run(["nvidia-smi", "topo", "-m"])
print(json.dumps(info, indent=2))

"""Environment record required by the PDF (s11: topology, driver, NCCL and library versions)."""
import json
import platform
import subprocess
import sys
from importlib import metadata


def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:  # noqa
        return f"unavailable ({e})"


def _ver(pkg):
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None


def collect(include_topology=True):
    info = {"python": sys.version.split()[0], "platform": platform.platform(),
            "packages": {p: _ver(p) for p in ["torch", "deepspeed", "vllm", "transformers", "numpy"]}}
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
    if include_topology:
        info["nvidia_smi_driver"] = _run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
        info["topology"] = _run(["nvidia-smi", "topo", "-m"])
    return info


if __name__ == "__main__":
    print(json.dumps(collect(), indent=2))

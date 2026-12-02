"""Same equivalence checks as the CPU tests but on real GPUs with NCCL and fp32/fp16/bf16. Skipped without enough GPUs.
  pytest tests/test_gpu_nccl.py -q"""
import pytest
import torch

from tests import workers_gpu
from tests.helpers import launch

NG = torch.cuda.device_count() if torch.cuda.is_available() else 0


def _native_bf16() -> bool:
    """True only for GPUs with real bf16 support (emulated bf16, e.g. on T4, is slow and not what we want to validate)."""
    if not torch.cuda.is_available():
        return False
    try:
        return torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:  # older torch: the plain call checks native support
        return torch.cuda.is_bf16_supported()


@pytest.mark.parametrize("dtype", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("tp,pp,m,scatter", [(2, 1, 1, False), (1, 2, 2, False), (2, 2, 2, False), (2, 2, 2, True), (4, 1, 1, False)])
def test_gpu_matches_reference(tp, pp, m, scatter, dtype):
    if NG < tp * pp:
        pytest.skip(f"needs {tp * pp} GPUs, found {NG}")
    if dtype == "bf16" and not _native_bf16():
        pytest.skip("this GPU has no native bf16 support")
    launch(workers_gpu.gpu_worker, tp * pp, tp, pp, m, dtype, scatter)

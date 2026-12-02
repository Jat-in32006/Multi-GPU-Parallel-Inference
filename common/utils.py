import random
import time
from contextlib import contextmanager

import numpy as np
import torch


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def now(device) -> float:
    sync(device)
    return time.perf_counter()


def percentile(xs, q):
    return float(np.percentile(np.asarray(xs, dtype=float), q))


DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}

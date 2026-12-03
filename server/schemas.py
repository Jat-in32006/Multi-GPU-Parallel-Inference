"""Validated job request. Every field is whitelisted/bounded; values are passed to the benchmark as separate argv items
(never through a shell), and strings cannot start with '-' so they cannot be read as extra options."""
from typing import List, Literal, Optional

from pydantic import BaseModel, Field, model_validator

from models.config import PRESETS as GPT_PRESETS
from models.llama_parallel import LLAMA_PRESETS

LABEL = r"^([A-Za-z0-9][A-Za-z0-9 _.-]{0,39})?$"
MODEL = r"^(?:[A-Za-z]:[\\/])?(?:.?[/\\])?[A-Za-z0-9][A-Za-z0-9._/\\-]{0,200}$"  # name, ./relative, /absolute, or C:\absolute path; never starts with "-"


def presets():
    return {"gpt": list(GPT_PRESETS), "llama": list(LLAMA_PRESETS)}


class JobRequest(BaseModel):
    model_config = {"extra": "forbid"}
    arch: Literal["gpt", "llama"] = "gpt"
    preset: str = "tiny"
    impl: Literal["parallel", "reference", "hf"] = "parallel"
    tp: int = Field(1, ge=1, le=8)
    pp: int = Field(1, ge=1, le=8)
    micro_batches: int = Field(1, ge=1, le=64)
    batch: int = Field(4, ge=1, le=256)
    seq: int = Field(8, ge=1, le=8192)
    new_tokens: int = Field(0, ge=0, le=256)
    dtype: Literal["fp32", "fp16", "bf16"] = "fp32"
    iters: int = Field(3, ge=1, le=50)
    warmup: int = Field(1, ge=0, le=10)
    pp_scatter: bool = False
    label: str = Field("ui", pattern=LABEL)
    model_path: Optional[str] = Field(None, pattern=MODEL)

    @model_validator(mode="after")
    def _check(self):
        if self.model_path is not None:
            if ".." in self.model_path:
                raise ValueError("model_path must not contain '..'")
            if self.arch != "llama":
                raise ValueError("model_path requires arch=llama")
        table = GPT_PRESETS if self.arch == "gpt" else LLAMA_PRESETS
        if self.preset not in table:
            raise ValueError(f"unknown preset '{self.preset}' for arch {self.arch}; choose from {list(table)}")
        if self.impl == "reference" and self.arch != "gpt":
            raise ValueError("impl=reference is for arch=gpt (use impl=hf for llama)")
        if self.impl == "hf" and self.arch != "llama":
            raise ValueError("impl=hf needs arch=llama")
        if self.impl != "parallel" and self.tp * self.pp != 1:
            raise ValueError("single-GPU baselines need tp=1 and pp=1")
        if self.micro_batches > self.batch:
            raise ValueError("micro_batches cannot exceed batch")
        if self.model_path is None and self.seq + self.new_tokens > table[self.preset].max_seq:
            raise ValueError(f"seq + new_tokens exceeds max_seq={table[self.preset].max_seq} of preset {self.preset}")
        return self


STAGES = ["env", "tests", "baseline", "sweep", "comm", "libs", "analyze"]


class ProgrammeRequest(BaseModel):
    """Runs bench/run_all.py (the whole PDF experiment programme). Same hardening as JobRequest."""
    model_config = {"extra": "forbid"}
    gpus: int = Field(2, ge=1, le=8)
    arch: Literal["gpt", "llama"] = "llama"
    preset: Optional[str] = None
    model_path: Optional[str] = Field(None, pattern=MODEL)
    dtype: Literal["fp32", "fp16", "bf16"] = "fp16"
    batch: int = Field(16, ge=1, le=256)
    seq: int = Field(512, ge=1, le=8192)
    new_tokens: int = Field(32, ge=1, le=256)
    skip: List[Literal["env", "tests", "baseline", "sweep", "comm", "libs", "analyze"]] = Field(default_factory=list, max_length=7)
    gpu_sets: str = Field("", pattern=r"^([0-7](,[0-7])*(;[0-7](,[0-7])*)*)?$", max_length=60)
    dry_run: bool = False
    out_name: str = Field("programme", pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,30}$")

    @model_validator(mode="after")
    def _check(self):
        table = GPT_PRESETS if self.arch == "gpt" else LLAMA_PRESETS
        if self.model_path is not None:
            if ".." in self.model_path:
                raise ValueError("model_path must not contain '..'")
            if self.arch != "llama":
                raise ValueError("model_path requires arch=llama")
        if self.preset is not None and self.preset not in table:
            raise ValueError(f"unknown preset '{self.preset}' for arch {self.arch}; choose from {list(table)}")
        if self.model_path is None:
            preset = self.preset or ("llama-1b" if self.arch == "llama" else "large")
            if self.seq + self.new_tokens > table[preset].max_seq:
                raise ValueError(f"seq + new_tokens exceeds max_seq={table[preset].max_seq} of preset {preset}")
        return self


class AutopilotRequest(BaseModel):
    """Starts bench/autopilot.py. Real GPU runs need a CUDA GPU; rehearsal (CPU, tiny model) and preview (dry_run, optionally with an assumed machine) work anywhere."""
    model_config = {"extra": "forbid"}
    rehearsal: bool = False
    dry_run: bool = False
    assume: Optional[str] = Field(None, pattern=r"^\d{1,2}x\d{1,4}(\.\d)?(:(nvlink|pcie|mixed))?$")
    max_gpus: int = Field(8, ge=1, le=8)
    headroom: float = Field(0.25, ge=0.05, le=0.5)
    batch: int = Field(16, ge=1, le=256)
    seq: int = Field(512, ge=1, le=8192)
    new_tokens: int = Field(32, ge=1, le=256)
    model_path: Optional[str] = Field(None, pattern=MODEL)
    no_libs: bool = False
    resume: bool = False
    continue_on_test_failure: bool = False

    @model_validator(mode="after")
    def _check(self):
        if self.assume and not self.dry_run:
            raise ValueError("assume (a hypothetical machine) can only be previewed: set dry_run")
        if self.assume and self.rehearsal:
            raise ValueError("assume and rehearsal are mutually exclusive")
        if self.model_path and ".." in self.model_path:
            raise ValueError("model_path must not contain '..'")
        return self

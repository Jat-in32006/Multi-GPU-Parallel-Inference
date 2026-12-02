# The day GPU access arrives: from login to results

**Fast path (hands-free): `launchers/autopilot.sh`** (see `docs/autopilot.md`). It detects the hardware, picks what fits, runs the correctness gate, the whole programme and the analysis,
and serves the live dashboard. The steps below are the manual path (and what the autopilot automates).

Everything below is already implemented; none of the GPU-side steps has ever run on a GPU (see "Not verified"). Budget extra time for the
first-contact fixes that real hardware always brings.

1. **Set up** (10 min): `launchers/setup_gpu_machine.sh` (install the CUDA build of PyTorch first). It ends with the readiness report.
2. **Serve the dashboard**: `launchers/serve.sh` and open it (tunnel the port; never expose it without `MGPU_TOKEN`, see `docs/dashboard.md`).
3. **Readiness tab**: green = go. It checks GPUs, NCCL, libraries, your model (supported architecture, TP divisibility) and shows the interconnect
   matrix and which link type each tensor-parallel group would use. Fix anything marked FAIL; the message says how.
3b. **Readiness tab → "Will it fit?"**: enter your model and the GPU memory shown; pick TP × PP combinations that fit before running anything.
4. **Runs tab → "Run GPU correctness tests"**: the same equivalence tests as on CPU, now with NCCL in fp32/fp16/bf16. Agree the tolerance with your
   mentor (decision D7) before trusting any benchmark; tolerances in `tests/workers_gpu.py` are placeholders.
5. **Runs tab → programme**: "Preview commands" first, then "Run on GPUs" (baseline, TP × PP × micro-batch grid, sweeps, interconnect microbenchmark,
   analysis; add libraries once DeepSpeed/vLLM are installed). Results appear in the dashboard automatically.
6. **Results / Per-stage / Interconnect tabs**: scaling curves, per-stage metrics, the measured pipeline timeline, bandwidth matrix.
   The **Definition of done** tab goes green only for items backed by GPU records.
7. **Report tab**: facts are filled in; write the analysis yourself from the numbers; download Markdown or print to PDF.

## Not verified (will most likely need attention on first contact)
- The NCCL code paths and `tests/test_gpu_nccl.py` (never executed). `bench/compare_deepspeed.py` and `bench/compare_vllm.py` (untested; those
  libraries' APIs change quickly). `launchers/profile_nsys.sh`. `launchers/setup_gpu_machine.sh` and `docker/Dockerfile` (untested).
- Pipeline-timeline alignment assumes one machine (a shared monotonic clock), which the PDF requires; it is checked on CPU by a causality test.
- Interconnect conclusions need hardware with the link types you want to compare; one machine type only answers for that machine.

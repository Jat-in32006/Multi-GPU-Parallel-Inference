# Technical report: Multi-GPU Tensor and Pipeline Parallel Inference
(Fill ONLY with measured results. Delete any section you cannot support with data.)

1. Objective and research question (PDF p.10)
2. Setup: GPUs, topology (`nvidia-smi topo -m`), driver/CUDA/NCCL/PyTorch/DeepSpeed/vLLM versions, model, workload, seeds
3. Implementation: TP layers, TP block/model, PP stages + micro-batching, TP x PP (see `docs/architecture.md`)
4. Correctness: equivalence vs single-GPU (tolerance, max error per dtype), greedy-token equality
5. Results
   - Scaling curves for TP, PP, TP x PP (tokens/s, scaling efficiency)
   - Memory per GPU
   - Communication time fraction; pipeline bubble measured vs theoretical
   - Micro-batch count, batch size and sequence length effects
   - NVLink vs PCIe
6. Comparison with DeepSpeed-Inference / vLLM TP (state where we win and lose, and what differs)
7. Analysis by interconnect; which combination suits which link
8. Limitations (see `docs/architecture.md` known limitations) and what was not done
9. Reproduction: commands, raw logs in `results/`

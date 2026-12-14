# Interconnect analysis — Gauree Hatkar

## Measured system

The real-model run and closed baseline records identify two Tesla T4 GPUs connected through a PCIe host bridge (`PHB`), with no NVLink. The run environment is recorded in `results/realmodel/raw.jsonl`; the baseline environment is in `results/full/env.json`.

The Kaggle session did not preserve the requested `pcie.link.gen.current` and `pcie.link.width.current` query. See `results/realmodel/pcie.txt`. Therefore, the PCIe theoretical link ceiling and the achieved/theoretical utilization percentage cannot be calculated from the captured evidence. The topology class is known; the negotiated generation and lane width are not.

## Achieved communication rates

Source: `results/full/comm.jsonl`, record `label=all2`, `world=2`, fp16, and cross-check `results/realmodel/comm.jsonl`.

| Measure | Observed result | Interpretation |
|---|---:|---|
| All-reduce bus bandwidth at 256 MiB | 4.046 GB/s | Large-message asymptote for this measured T4/PHB setup |
| P2P 0→1 | 9.847 GB/s | Measured one-way send/receive rate |
| P2P 1→0 | 10.205 GB/s | Measured one-way send/receive rate |
| Small-message all-reduce latency floor | about 53.6–59.3 μs for 4–64 KiB in this run | Latency dominates at the smallest sizes |

The values are application-level microbenchmark results, not PCIe line-rate specifications. They show the achieved rate for this software, device pair, and workload; without the negotiated PCIe width/generation they do not establish what fraction of the hardware link ceiling was used.

## Message-size roofline

Using the observed 4.046 GB/s large-message all-reduce bus bandwidth and the observed 53.6–59.3 μs small-message latency floor, the simple latency-bandwidth crossover is approximately:

`latency × bandwidth = 217–240 kB` (about 0.21–0.23 MB, decimal units).

This is a rough crossover, not a measured discontinuity. The detailed curve in `results/full/comm.jsonl` approaches its large-message bandwidth around 4 MiB and above. At 4 KiB through 64 KiB, fixed latency is a large part of total time; at multi-megabyte sizes, transfer bandwidth matters more. Thus small TP collectives such as the b8/s128 workload are latency-sensitive. Large collectives from larger batches/sequences are more bandwidth-sensitive. The project report describes TP=2 losing at small batch because collective and per-layer overhead is not amortized; this is consistent with the microbenchmark, not proof that PCIe alone caused the slowdown.

## NVLink comparison — projection, not measurement

No NVLink hardware was available for this work. The following is a **projection, not a measurement**. NVIDIA lists 900 GB/s bidirectional NVLink bandwidth for H100 SXM. Applying the task sheet's 70% assumption gives a **projected H100 SXM NVLink bandwidth of 630 GB/s bidirectional**. This is a deliberately simplified bandwidth-only scenario; it does not model topology, collective algorithms, message-size effects, or a lower NVLink latency floor. It is not an observed result and must not be presented as one. Because it ignores latency gains, it is a conservative bandwidth-only projection, not a measured speedup.

Compared numerically with the measured 4.046 GB/s T4 all-reduce bus-bandwidth result, 630 / 4.046 ≈ 156× is only an **illustrative projected bandwidth ratio**, not a performance prediction or benchmark speedup. H100 SXM's published aggregate bidirectional fabric bandwidth and this two-GPU T4 all-reduce metric are not identical measurement quantities.

Source for the published H100 SXM bandwidth: [NVIDIA H100 specifications](https://www.nvidia.com/en-us/data-center/h100/).

## Proposed report §6 replacement

> **Measured PCIe/PHB:** On two Tesla T4 GPUs connected through a PCIe host bridge, the two-rank fp16 NCCL test reached 4.046 GB/s all-reduce bus bandwidth at 256 MiB and 9.847/10.205 GB/s P2P in the two directions. The captured environment does not include the negotiated PCIe generation or lane width, so the theoretical PCIe ceiling and utilization percentage are unknown. The measured small-message latency floor was about 54–59 μs; multiplying this by the large-message bandwidth gives a rough 217–240 kB crossover, while the measured curve approaches the bandwidth asymptote around 4 MiB. Small TP collectives are therefore latency-sensitive, while large transfers are increasingly bandwidth-sensitive. **NVLink projection, not measurement:** NVIDIA publishes 900 GB/s bidirectional for H100 SXM; the task's 70% assumption gives a projected 630 GB/s. This is a simplified bandwidth-only projection, not a measured speedup, and no NVLink hardware was available. It ignores NVLink's lower latency and does not substitute for an NVLink measurement.


# Interconnect analysis — Gauree Hatkar

## Measured system

The real-model run and closed baseline records identify two Tesla T4 GPUs connected through a PCIe host bridge (`PHB`), with no NVLink. The run environment is recorded in `results/realmodel/raw.jsonl`; the baseline environment is in `results/full/env.json`.

A later Kaggle query recorded the idle current link as Gen 1 x16 and the maximum capability as Gen 3 x16 on both Tesla T4 GPUs; see `results/realmodel/pcie.txt`. The idle current speed is not used as the benchmark ceiling because PCIe link speed can change with load. PCIe Gen 3 provides about 0.985 GB/s per lane in each direction, so x16 has a theoretical ceiling of about 15.76 GB/s per direction.

## Achieved communication rates

Source: `results/full/comm.jsonl`, record `label=all2`, `world=2`, fp16. The separate R1 run is in `results/realmodel/comm.jsonl` and has similar but distinct results.

| Measure | Observed result | Interpretation |
|---|---:|---|
| All-reduce bus bandwidth at 256 MiB | 4.035 GB/s | Large-message asymptote for this measured T4/PHB setup |
| P2P 0→1 | 9.626 GB/s | Measured one-way send/receive rate |
| P2P 1→0 | 10.015 GB/s | Measured one-way send/receive rate |
| Small-message all-reduce latency floor | about 53.6–59.3 μs for 4–64 KiB in this run | Latency dominates at the smallest sizes |
| PCIe Gen 3 x16 theoretical ceiling | about 15.76 GB/s per direction | Calculated from 0.985 GB/s per lane × 16 lanes |
| 256 MiB all-reduce / PCIe ceiling | about 25.6% | 4.035 / 15.76; rough ratio of unlike measures |
| P2P 0→1 / PCIe ceiling | about 61.1% | 9.626 / 15.76 |
| P2P 1→0 / PCIe ceiling | about 63.5% | 10.015 / 15.76 |

The achieved rates are application-level microbenchmark results, not PCIe line-rate specifications. The percentages compare unlike quantities (NCCL bus bandwidth or P2P throughput versus a published per-direction PCIe ceiling), so they are rough reference ratios and do not isolate link utilization.

## Message-size roofline

Using the observed 4.035 GB/s large-message all-reduce bus bandwidth and the observed 53.6–59.3 μs small-message latency floor, the simple latency-bandwidth crossover is approximately:

`latency × bandwidth = 217–240 kB` (about 0.21–0.23 MB, decimal units).

This is a rough crossover, not a measured discontinuity. The detailed curve in `results/full/comm.jsonl` approaches its large-message bandwidth around 4 MiB and above. At 4 KiB through 64 KiB, fixed latency is a large part of total time; at multi-megabyte sizes, transfer bandwidth matters more. Thus small TP collectives such as the b8/s128 workload are latency-sensitive. Large collectives from larger batches/sequences are more bandwidth-sensitive. The project report describes TP=2 losing at small batch because collective and per-layer overhead is not amortized; this is consistent with the microbenchmark, not proof that PCIe alone caused the slowdown.

## NVLink comparison — projection, not measurement

No NVLink hardware was available for this work. The following is a **projection, not a measurement**. NVIDIA lists 900 GB/s bidirectional NVLink bandwidth for H100 SXM. Applying the task sheet's 70% assumption gives a **projected H100 SXM NVLink bandwidth of 630 GB/s bidirectional**. This is a deliberately simplified bandwidth-only scenario; it does not model topology, collective algorithms, message-size effects, or a lower NVLink latency floor. It is not an observed result and must not be presented as one. Because it ignores latency gains, it is a conservative bandwidth-only projection, not a measured speedup.

Compared numerically with the measured 4.035 GB/s T4 all-reduce bus-bandwidth result, 630 / 4.046 ≈ 156× is only an **illustrative projected bandwidth ratio**, not a performance prediction or benchmark speedup. H100 SXM's published aggregate bidirectional fabric bandwidth and this two-GPU T4 all-reduce metric are not identical measurement quantities.

Source for the published H100 SXM bandwidth: [NVIDIA H100 specifications](https://www.nvidia.com/en-us/data-center/h100/).

## Proposed report §6 replacement

> **Measured PCIe/PHB:** On two Tesla T4 GPUs connected through a PCIe host bridge, the two-rank fp16 NCCL test reached 4.035 GB/s all-reduce bus bandwidth at 256 MiB and 9.847/10.015 GB/s P2P in the two directions. The later `nvidia-smi` query reported a maximum PCIe Gen 3 x16 link (15.76 GB/s theoretical per direction); the idle current reading was Gen 1 x16 and is not used as the loaded benchmark rate. The measured small-message latency floor was about 54–59 μs; multiplying this by the large-message bandwidth gives a rough 217–240 kB crossover, while the measured curve approaches the bandwidth asymptote around 4 MiB. Small TP collectives are therefore latency-sensitive, while large transfers are increasingly bandwidth-sensitive. **NVLink projection, not measurement:** NVIDIA publishes 900 GB/s bidirectional for H100 SXM; the task's 70% assumption gives a projected 630 GB/s. This is a simplified bandwidth-only projection, not a measured speedup, and no NVLink hardware was available. It ignores NVLink's lower latency and does not substitute for an NVLink measurement.


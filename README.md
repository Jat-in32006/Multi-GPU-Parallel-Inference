# Project 4: Multi-GPU Tensor and Pipeline Parallel Inference

Part of the AI Inference Optimization Track. Source of truth for requirements:
*AI Inference Optimization Track - Getting Started Guide (Projects 1-12)*, Project 4 (pp. 10-11).

## Status
- [ ] Shared repo created, team added
- [ ] GPU access (waiting on client)
- [ ] Week 1: topology check, single-GPU baseline

## Team
| Name | GitHub | Role |
|---|---|---|
|  |  |  |

## Layout (PDF section 7)
`tp/` tensor-parallel layers | `pp/` pipeline stages | `models/` | `launchers/` | `bench/` | `results/` | `tests/` | `docs/` | `scripts/`

## Docs
- `docs/requirements.md` - what the PDF requires, labelled ESR / REC / UNS
- `docs/open-questions.md` - questions for client/mentor and their answers
- `docs/environment.md` - GPU, driver, CUDA, NCCL, library versions (record with every result)

## Working rules
- The PDF is the primary authority; do not add features silently.
- Verify numerical equivalence with single-GPU before benchmarking.
- Report real numbers; same model, hardware and workload for every system compared.
- No model weights, tokens or credentials in Git.

Record environment: `python scripts/record_env.py > results/env_<date>.json`

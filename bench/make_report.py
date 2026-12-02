"""Assemble a DRAFT technical report from measured results (PDF s10). Fills facts from data; narrative sections stay TODO
for humans. Refuses to invent: if a result type is absent, the section says so.
  python bench/make_report.py --raw results/full/raw.jsonl --comm results/full/comm.jsonl --plots results/full/plots --out results/full/report_draft.md"""
import argparse
import json
import os
import pathlib


def load(p):
    if not p or not os.path.exists(p):
        return []
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--comm", default=None)
    ap.add_argument("--plots", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows, comm = [r for r in load(a.raw) if "config" in r], load(a.comm)
    L = ["# Technical report (DRAFT generated from measured data)", ""]
    L += ["## 1. Setup", ""]
    if rows:
        e = rows[0]["env"]
        L += [f'- GPUs: {e.get("gpus")} (count {e.get("gpu_count")}), driver: {e.get("nvidia_smi_driver")}',
              f'- CUDA (torch build): {e.get("torch_cuda")}, NCCL: {e.get("nccl")}, packages: {e.get("packages")}',
              f'- Python {e.get("python")}, platform {e.get("platform")}', "- Topology (`nvidia-smi topo -m`):", "", "```",
              str(e.get("topology")), "```", ""]
        systems = sorted({r["system"] for r in rows})
        L += [f"- Systems measured: {', '.join(systems)}; records: {len(rows)}",
              f'- Models/presets: {sorted({r["config"]["preset"] for r in rows})}', ""]
    else:
        L += ["No benchmark records found.", ""]
    L += ["## 2. Correctness", "", "TODO: paste `pytest` output (CPU/gloo and GPU/NCCL) and the tolerance agreed with the mentor (decision D7).", ""]
    L += ["## 3. Results", ""]
    summ = pathlib.Path(a.plots or ".") / "summary.md"
    L += [summ.read_text() if summ.exists() else "No summary table (run bench/analyze.py).", ""]
    if a.plots and os.path.isdir(a.plots):
        for f in sorted(os.listdir(a.plots)):
            if f.endswith(".png"):
                L += [f"![{f}]({os.path.relpath(os.path.join(a.plots, f), os.path.dirname(a.out) or '.')})"]
        L += [""]
    L += ["## 4. Checks the draft could make automatically", ""]
    has_base = any(r["system"] in ("own-reference", "hf-single") for r in rows)
    L += [f"- Single-GPU baseline present: {'yes' if has_base else 'NO (scaling efficiency cannot be computed)'}",
          f"- Pipeline bubble measured: {'yes' if any(r['metrics'].get('bubble_measured_idle_frac') is not None for r in rows) else 'no'}",
          f"- Library comparisons present: {'yes' if any(r['system'] in ('deepspeed', 'vllm') for r in rows) else 'no'}",
          f"- Interconnect microbenchmark present: {'yes (%d runs)' % len(comm) if comm else 'no'}", ""]
    for r in comm:
        L += [f'- comm microbench `{r["label"]}`: all-reduce bus bandwidth at largest size '
              f'{r["allreduce"][-1]["busbw_GBps"]:.1f} GB/s, smallest-size latency {r["allreduce"][0]["latency_s"] * 1e6:.0f} us']
    L += ["", "## 5. Analysis (human-written)", "",
          "TODO: which TP/PP combination wins on each interconnect and why, supported ONLY by the tables/plots above;",
          "state honestly where DeepSpeed/vLLM win; explain the measured pipeline bubble vs the theoretical value;",
          "note near-linear scaling is rarely achieved (PDF s11) and report the real numbers.", "",
          "## 6. Limitations", "", "See docs/architecture.md (known limitations) and docs/decisions.md.", ""]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    pathlib.Path(a.out).write_text("\n".join(L))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()

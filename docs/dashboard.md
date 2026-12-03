# Results dashboard (React frontend + FastAPI backend)

Shows the PDF's metrics from benchmark records and checks the definition of done against the data actually loaded.
It never invents numbers: charts and tables contain only the records you load; a missing baseline means "n/a", not a guess.

## What it shows
- **Results**: environment and topology (PDF §11), summary table (tokens/s, scaling efficiency, latency, TTFT/TPOT, communication fraction,
  bubble measured vs theory, memory per GPU), throughput and efficiency scaling curves (TP only / PP only / TP×PP / DeepSpeed / vLLM,
  with an ideal-linear reference when a single-GPU baseline exists), communication fraction, weight memory, bubble vs micro-batches.
- **Interconnect**: all-reduce bandwidth/latency vs message size and the pairwise GPU-to-GPU bandwidth matrix (from `bench/comm_microbench.py`).
- **Definition of done**: each PDF p.11 item marked *GPU data*, *CPU-only data*, *missing* or *manual check*. Performance items count as
  evidenced only when the records come from real GPUs; records from CPU/gloo runs are shown as *CPU-only data* (the tooling works, but it is not
  evidence), "Results come from real GPUs" stays **missing**, and the header counter reads "0 of 11" until real GPU records are loaded.
- **Results → Per stage**: per-stage table (TP ranks, layers, weights and peak memory per GPU, communication and idle fraction) and a **pipeline timeline**
  (Gantt chart of one measured pass: a bar per micro-batch per stage; empty space is idle time). Times come from the machine-wide monotonic clock so stages are
  aligned (single machine, as the PDF requires); a test checks that a stage never starts a micro-batch before the previous stage finished it.
- **Report**: Markdown technical report built from the loaded data (setup, tables, interconnect, definition of done). The analysis, conclusions and
  limitations are text boxes for the authors: nothing is generated for them. Download `.md` or print to PDF. A CPU-only dataset yields a report headed "DRAFT: no GPU results".
- **Readiness** (backend only): hardware, topology (with the link type each tensor-parallel group would use), NCCL, libraries, and your model (supported
  architecture, TP divisibility). Also available from the shell: `python -m server.readiness`.
- **Readiness → "Will it fit?"** (backend only): memory planner. Weights and KV cache per GPU for a preset or a local model at any TP × PP, and a table of every
  TP × PP up to N GPUs showing which fit your GPU memory (detected, or typed). Weights and KV are exact (checked against the real modules); activations,
  CUDA context and NCCL buffers are not counted and are covered by an explicit headroom percentage you set. CLI: `python bench/plan.py --help`.
- **Runs** (backend only): run the whole experiment programme (`bench/run_all.py`; "Preview commands" is a dry run that works without GPUs), the GPU correctness
  tests, or a single benchmark; watch logs (last 8 KB or full); finished runs are reloaded automatically.
- **Autopilot** (backend only): start the hands-free run, preview a hypothetical machine, follow progress live (stepper, progress bar, live timers), read why each choice was made.
  Opens by itself when a run is in progress; results appear as they are produced; a toast announces the end.
- **KPI strip** (Results): records, systems, most GPUs in one run, interconnect runs, definition-of-done count, and the data source (GPU / CPU only): facts only.
- **Plan**: status of the 10-week code (mirrors `docs/week-by-week.md`).

## Set up on the GPU machine
`launchers/setup_gpu_machine.sh` (venv, requirements, dashboard build, readiness report) or `docker/Dockerfile` (needs `MGPU_TOKEN`); both untested. Full
day-one sequence: `docs/gpu_day.md`.

## Run it
```bash
# one-time
pip install -r requirements.txt -r requirements-server.txt
cd frontend && npm install && npm run build && cd ..
# serve API + built dashboard
launchers/serve.sh            # http://127.0.0.1:8000
# or develop the UI with hot reload (backend in another terminal)
cd frontend && npm run dev    # http://localhost:5173, /api proxied to :8000
```
No backend is needed to view results: open the dashboard (e.g. `npm run dev` or serve `frontend/dist`) and drop `raw.jsonl` / `comm.jsonl` on it.
Use the bundled sample to see the layout: click "Load bundled CPU/gloo sample" or open the page with `?sample` (e.g. `http://localhost:5173/?sample`).
The sample (`frontend/src/data/sample/`, bundled into the app, works offline) holds REAL records from CPU/gloo runs of a tiny model
(label `cpu-sample`). They are not GPU performance; the dashboard says so everywhere it matters.

## Separate Kaggle and NVIDIA Lab results
The Results page has separate **NVIDIA Lab** and **Kaggle** collections. Choosing a collection replaces only the current dashboard view; it does not combine records or modify files. Existing Kaggle results stay in `results/full/`, `results/autopilot/` and `results/libs/`. Save each new lab session under a unique `results/nvidia_lab/<timestamp>/` directory. The source switch lists benchmark and interconnect counts for each collection; refresh the selected collection after a run. If benchmarks ran on a remote lab machine, copy/download that session directory into this repository's `results/nvidia_lab/` before refreshing the local dashboard.

## Backend API (`server/app.py`)
`GET /api/health, /api/capabilities, /api/env, /api/results, /api/results/{path}, /api/records?source=all|kaggle|nvidia_lab, /api/record-sources, /api/readiness, /api/plan, /api/gpus` and `POST /api/jobs`,
`POST /api/jobs/programme`, `POST /api/jobs/gpu-tests`, `GET /api/jobs[/{id}?tail=N]`, `POST /api/jobs/{id}/cancel`. Interactive docs at `/docs`.
- **Results access** is read-only, `*.jsonl` only, strict path segments, resolved path must stay inside `results/` (override `MGPU_RESULTS_DIR`).
- **Jobs** run only `bench/run_bench.py`, `bench/run_all.py` or the GPU test file, with whitelisted, bounded arguments (no shell; values cannot start with `-`),
  one at a time; the programme needs a CUDA GPU unless it is a dry run; new benchmark job output is stored under `results/nvidia_lab/`, logs in `results/.ui_logs/`. Process count is capped by the GPU count
  (CPU/gloo fallback: `MGPU_MAX_CPU_PROCS`, default 4).
- **Security**: binds to localhost by default. `launchers/serve.sh` refuses a non-local bind unless `MGPU_TOKEN` is set; with a token every
  `/api` call needs header `X-Token` (the UI asks for it). Because the job endpoint starts processes, do not expose it to untrusted networks.

## Tests
`cd frontend && npm test` (data logic, same numbers as `tests/test_analyze.py`), `npm run smoke` (server-side render with the sample),
`pytest tests/test_server.py` (API, traversal, injection, auth, one real CPU job).

## Motion
Scroll-reveal (staggered), hero focus-in, KPI count-up, charts that mount and animate when scrolled into view (shimmering skeleton meanwhile), timeline bars that play back in time order, a stepper with
spinner/ping/pop states, striped progress bar, toasts, drifting blueprint grid. Rules: only transform/opacity/filter; every animation has a *backwards* fill so a failed animation can never hide content;
`prefers-reduced-motion` shows everything at once with no count-up. Verified by `tests/test_frontend_motion.py` (real computed styles over time in headless Firefox, both modes, plus a phone-width overflow check).

## Look and feel
Design system adapted from the supplied site stylesheet: paper/ink palette with a red accent, Bricolage Grotesque (headings), Space Grotesk (text) and
IBM Plex Mono (labels, numbers), pill buttons with an accent dot, pill tabs with corner brackets, hairline cards with crop marks, a blueprint-grid input
sheet, and a dark theme (auto from the system; the `theme:` button cycles auto / dark / light). Fonts come from the `@fontsource` npm packages (open
licences), so the page works offline. The page-specific effects of the original site (loupe, preloader, reel players, award viewer, scroll scenes)
were deliberately not ported. Tokens and components live in `frontend/src/styles.css`; chart colours in `frontend/src/lib/chartTheme.js`.
If the supplied stylesheet belongs to someone else's site, check you have the right to reuse its design before publishing this dashboard.

Screenshots (CPU/gloo sample data, so they show the warning banners and are not results): `docs/img/dashboard-*.png`.

## Verified
Rendered in headless Firefox against the real backend (light and dark themes, a 390 px phone width, every tab: Results with the per-stage timeline,
Interconnect, Definition of done, Report, Readiness, Runs) and fixed what that showed: clashing series colours, an overflowing table, clipped axis labels,
a checklist that overstated CPU data, and a pipeline timeline whose stages were misaligned (now recorded on the shared monotonic clock and covered by a
causality test). Screenshots (CPU/gloo sample data, so they show the warning banners and are not results): `docs/img/dashboard-*.png`.
Not tested: Safari/Chrome, touch interaction, the Runs tab's buttons clicked in a browser (the backend behind them is covered by `tests/test_server.py`),
and anything on a machine with GPUs.

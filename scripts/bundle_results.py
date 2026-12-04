#!/usr/bin/env python3
"""Bundle the saved results so the hosted dashboard is never blank.

Reads results/ (the Kaggle sessions and the NVIDIA Lab collection) and writes:
  frontend/src/data/results/{kaggle,lab}_raw.jsonl   real benchmark records (imported by Vite)
  frontend/src/data/results/{kaggle,lab}_comm.jsonl  interconnect microbench records
  frontend/api/_data/snapshot.json                   payload for the read-only Vercel API

Duplicate lines are dropped, so re-running is idempotent. Run: python scripts/bundle_results.py
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "frontend" / "src" / "data" / "results"
API = ROOT / "frontend" / "api" / "_data"

KAGGLE_DIRS = ["full", "libs", "autopilot"]


def _skip(p: pathlib.Path) -> bool:
    return any(part.startswith(".") for part in p.relative_to(RES).parts)


def _files(dirs):
    out = []
    for d in dirs:
        base = RES / d
        if base.is_dir():
            out.extend(p for p in sorted(base.rglob("*.jsonl")) if not _skip(p))
    return out


def _load(paths):
    bench, comm, files, seen = [], [], [], set()
    for p in paths:
        files.append(p.relative_to(RES).as_posix())
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line or line in seen:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("system") == "comm-microbench":
                comm.append(r)
            elif r.get("config") and r.get("metrics") and r.get("system"):
                bench.append(r)
            else:
                continue
            seen.add(line)
    return bench, comm, files


def _write_jsonl(path: pathlib.Path, recs) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")


def main() -> None:
    kaggle = _load(_files(KAGGLE_DIRS))
    lab = _load(_files(["nvidia_lab"]))

    OUT.mkdir(parents=True, exist_ok=True)
    _write_jsonl(OUT / "kaggle_raw.jsonl", kaggle[0])
    _write_jsonl(OUT / "kaggle_comm.jsonl", kaggle[1])
    _write_jsonl(OUT / "lab_raw.jsonl", lab[0])
    _write_jsonl(OUT / "lab_comm.jsonl", lab[1])

    env = {}
    env_path = RES / "full" / "env.json"
    if env_path.is_file():
        env = json.loads(env_path.read_text())
    caps = {
        "cuda": True, "gpu_count": 2, "max_procs": 2, "backend": "nccl",
        "presets": {
            "gpt": ["tiny", "small", "large", "xl"],
            "llama": ["llama-tiny", "llama-1b", "llama-3b", "llama-8b", "llama-13b", "llama-34b", "llama-70b"],
        },
        "results_dir": "bundled results (read-only snapshot)",
    }
    snapshot = {
        "sources": {
            "kaggle": {"bench": kaggle[0], "comm": kaggle[1], "files": kaggle[2]},
            "nvidia_lab": {"bench": lab[0], "comm": lab[1], "files": lab[2]},
        },
        "env": env,
        "caps": caps,
    }
    API.mkdir(parents=True, exist_ok=True)
    (API / "snapshot.json").write_text(json.dumps(snapshot, ensure_ascii=False), encoding="utf-8")

    print(f"kaggle: {len(kaggle[0])} benchmark, {len(kaggle[1])} comm, {len(kaggle[2])} files")
    print(f"nvidia_lab: {len(lab[0])} benchmark, {len(lab[1])} comm, {len(lab[2])} files")
    print(f"wrote {OUT} and {API / 'snapshot.json'}")


if __name__ == "__main__":
    main()

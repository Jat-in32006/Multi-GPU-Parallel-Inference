"""Read-only access to result files under the results directory (default: <repo>/results, override MGPU_RESULTS_DIR).
Only *.jsonl files are exposed, addressed by a relative path whose every segment matches a strict pattern; the resolved
path must stay inside the results directory (no traversal, no symlink escape)."""
import json
import os
import re
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[1]
SEG = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
MAX_FILE_BYTES = 200 * 1024 * 1024


def results_dir() -> Path:
    return Path(os.environ.get("MGPU_RESULTS_DIR", ROOT / "results")).resolve()


def safe_path(name: str) -> Optional[Path]:
    """Return the resolved path for a result file name, or None if the name is not acceptable."""
    if not name.endswith(".jsonl") or name.startswith("/") or "\\" in name:
        return None
    parts = name.split("/")
    if len(parts) > 4 or not all(SEG.match(p) for p in parts) or any(p in (".", "..") for p in parts):
        return None
    base = results_dir()
    p = (base / name).resolve()
    try:
        p.relative_to(base)
    except ValueError:
        return None
    return p if p.is_file() else None


def list_files() -> List[dict]:
    base = results_dir()
    out = []
    if not base.is_dir():
        return out
    for p in sorted(base.rglob("*.jsonl")):
        rel = p.relative_to(base).as_posix()
        if any(part.startswith(".") for part in rel.split("/")):
            continue
        try:
            st = p.stat()
        except OSError:
            continue
        with open(p, "rb") as f:
            n = sum(1 for line in f if line.strip()) if st.st_size <= MAX_FILE_BYTES else None
        out.append({"name": rel, "bytes": st.st_size, "modified": st.st_mtime, "records": n})
    return out


def read_text(name: str) -> Optional[str]:
    p = safe_path(name)
    if p is None or p.stat().st_size > MAX_FILE_BYTES:
        return None
    return p.read_text()


def records() -> dict:
    """All benchmark and microbenchmark records from every result file (bad lines are skipped and counted)."""
    bench, comm, skipped = [], [], 0
    for f in list_files():
        text = read_text(f["name"])
        if text is None:
            continue
        for line in text.splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                continue
            if isinstance(r, dict) and r.get("system") == "comm-microbench" and isinstance(r.get("allreduce"), list):
                r["source"] = f["name"]
                comm.append(r)
            elif isinstance(r, dict) and r.get("config") and r.get("metrics") and r.get("system"):
                r["source"] = f["name"]
                bench.append(r)
            else:
                skipped += 1
    return {"bench": bench, "comm": comm, "skipped": skipped}

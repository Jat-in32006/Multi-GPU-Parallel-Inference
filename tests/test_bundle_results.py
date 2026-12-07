"""
Tests for scripts/bundle_results.py

Covers:
  - Running the script twice does not duplicate records (idempotency).
  - The counts printed to stdout match the number of lines written to the JSONL files.
"""
import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "bundle_results.py"
OUT_DIR = ROOT / "frontend" / "src" / "data" / "results"
SNAP = ROOT / "frontend" / "api" / "_data" / "snapshot.json"


def _run_bundle():
    """Run bundle_results.py and return its stdout."""
    result = subprocess.run(
        [sys.executable, str(SCRIPT)],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    assert result.returncode == 0, f"bundle_results.py failed:\n{result.stderr}"
    return result.stdout


def _jsonl_count(path: pathlib.Path) -> int:
    """Count non-empty lines in a JSONL file."""
    if not path.exists():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def _parse_counts(stdout: str):
    """Parse the printed counts from stdout.

    Expected lines like:
      kaggle: 92 benchmark, 1 comm, 3 files
      nvidia_lab: 2 benchmark, 0 comm, 1 files
    Returns dict: {'kaggle': {'bench': int, 'comm': int}, 'nvidia_lab': {...}}
    """
    counts = {}
    for line in stdout.splitlines():
        m = re.match(r"(\w+):\s+(\d+) benchmark,\s+(\d+) comm", line)
        if m:
            counts[m.group(1)] = {"bench": int(m.group(2)), "comm": int(m.group(3))}
    return counts


# ── idempotency ──────────────────────────────────────────────────────────────

def test_double_run_does_not_duplicate_records():
    """Running the script twice must not add new lines to any JSONL file."""
    _run_bundle()  # first pass — establishes baseline
    counts_before = {
        p.name: _jsonl_count(p) for p in OUT_DIR.glob("*.jsonl")
    }
    _run_bundle()  # second pass — must be a no-op
    counts_after = {
        p.name: _jsonl_count(p) for p in OUT_DIR.glob("*.jsonl")
    }
    assert counts_before == counts_after, (
        f"Record counts changed on second run.\n"
        f"Before: {counts_before}\nAfter:  {counts_after}"
    )


def test_double_run_does_not_duplicate_snapshot():
    """The snapshot bench+comm arrays must not grow on a second run."""
    _run_bundle()
    snap1 = json.loads(SNAP.read_text(encoding="utf-8"))
    sizes1 = {
        src: (len(data["bench"]), len(data["comm"]))
        for src, data in snap1["sources"].items()
    }

    _run_bundle()
    snap2 = json.loads(SNAP.read_text(encoding="utf-8"))
    sizes2 = {
        src: (len(data["bench"]), len(data["comm"]))
        for src, data in snap2["sources"].items()
    }

    assert sizes1 == sizes2, (
        f"Snapshot grew on second run.\nBefore: {sizes1}\nAfter:  {sizes2}"
    )


# ── printed counts match written files ───────────────────────────────────────

def test_printed_counts_match_jsonl_files():
    """The counts bundle_results.py prints must equal the JSONL line counts."""
    stdout = _run_bundle()
    parsed = _parse_counts(stdout)
    assert parsed, f"Could not parse counts from output:\n{stdout}"

    kaggle_bench_lines = _jsonl_count(OUT_DIR / "kaggle_raw.jsonl")
    kaggle_comm_lines = _jsonl_count(OUT_DIR / "kaggle_comm.jsonl")
    lab_bench_lines = _jsonl_count(OUT_DIR / "lab_raw.jsonl")
    lab_comm_lines = _jsonl_count(OUT_DIR / "lab_comm.jsonl")

    assert parsed["kaggle"]["bench"] == kaggle_bench_lines, (
        f"Kaggle bench count mismatch: printed {parsed['kaggle']['bench']}, "
        f"file has {kaggle_bench_lines} lines"
    )
    assert parsed["kaggle"]["comm"] == kaggle_comm_lines, (
        f"Kaggle comm count mismatch: printed {parsed['kaggle']['comm']}, "
        f"file has {kaggle_comm_lines} lines"
    )
    assert parsed["nvidia_lab"]["bench"] == lab_bench_lines, (
        f"Lab bench count mismatch: printed {parsed['nvidia_lab']['bench']}, "
        f"file has {lab_bench_lines} lines"
    )
    assert parsed["nvidia_lab"]["comm"] == lab_comm_lines, (
        f"Lab comm count mismatch: printed {parsed['nvidia_lab']['comm']}, "
        f"file has {lab_comm_lines} lines"
    )


def test_printed_counts_match_snapshot():
    """Snapshot array sizes must equal what the script printed."""
    stdout = _run_bundle()
    parsed = _parse_counts(stdout)
    snap = json.loads(SNAP.read_text(encoding="utf-8"))

    for src in ("kaggle", "nvidia_lab"):
        label = "nvidia_lab" if src == "nvidia_lab" else src
        snap_bench = len(snap["sources"][src]["bench"])
        snap_comm = len(snap["sources"][src]["comm"])
        assert parsed[label]["bench"] == snap_bench, (
            f"{src} bench snapshot mismatch: printed {parsed[label]['bench']}, "
            f"snapshot has {snap_bench}"
        )
        assert parsed[label]["comm"] == snap_comm, (
            f"{src} comm snapshot mismatch: printed {parsed[label]['comm']}, "
            f"snapshot has {snap_comm}"
        )

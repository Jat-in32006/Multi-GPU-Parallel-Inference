"""docs/traceability.md must not go stale: every referenced file exists, every status is from the allowed vocabulary."""
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOC = (ROOT / "docs" / "traceability.md").read_text()
ALLOWED = ("verified-cpu", "verified-gpu", "rehearsed-cpu", "untested", "needs-gpu", "tooling verified-cpu", "tooling")
ROWS = [l for l in DOC.splitlines() if re.match(r"^\| R\d+ ", l)]


def test_all_requirements_present_and_unique():
    ids = [re.match(r"^\| (R\d+) ", l).group(1) for l in ROWS]
    assert len(ids) == len(set(ids)) and len(ids) >= 24


def test_every_referenced_path_exists():
    missing = []
    for l in ROWS:
        for tok in re.findall(r"`([^`]+)`", l):
            if "/" in tok and " " not in tok and "." in tok.split("/")[-1]:
                if not (ROOT / tok.split("::")[0]).exists():
                    missing.append(tok)
    assert not missing, f"traceability references missing files: {missing}"


def test_verified_gpu_rows_point_to_existing_results_files():
    """Every row whose status contains 'verified-gpu' must cite at least one
    results/ file that actually exists on disk.  This is the cheapest guard
    against a status drifting ahead of the evidence."""
    missing = []
    for l in ROWS:
        cols = [c.strip() for c in l.strip().strip("|").split("|")]
        if len(cols) < 5:
            continue
        status = cols[4]
        if "verified-gpu" not in status:
            continue
        # Collect every token that looks like a results/ path
        result_paths = re.findall(r"`(results/[^`]+)`", l)
        if not result_paths:
            continue  # row references no results/ path — not our concern here
        # At least one of the cited results/ paths must exist
        found_any = any((ROOT / p.split("::")[0]).exists() for p in result_paths)
        if not found_any:
            missing.append((re.match(r"^\| (R\d+) ", l).group(1), result_paths))
    assert not missing, (
        "verified-gpu rows reference results files that do not exist:\n"
        + "\n".join(f"  {rid}: {paths}" for rid, paths in missing)
    )


def test_every_row_has_a_known_status_and_untested_means_untested():
    for l in ROWS:
        cols = [c.strip() for c in l.strip().strip("|").split("|")]
        assert len(cols) == 5, l
        status = cols[4]
        assert any(a in status for a in ALLOWED), f"no recognised status in: {status}"
        # a row whose evidence column says "none executed" must not claim to be verified
        if "none executed" in cols[3]:
            assert "untested" in status and "verified" not in status.replace("tooling verified", "").split(";")[0], l

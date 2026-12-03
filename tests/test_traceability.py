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


def test_every_row_has_a_known_status_and_untested_means_untested():
    for l in ROWS:
        cols = [c.strip() for c in l.strip().strip("|").split("|")]
        assert len(cols) == 5, l
        status = cols[4]
        assert any(a in status for a in ALLOWED), f"no recognised status in: {status}"
        # a row whose evidence column says "none executed" must not claim to be verified
        if "none executed" in cols[3]:
            assert "untested" in status and "verified" not in status.replace("tooling verified", "").split(";")[0], l

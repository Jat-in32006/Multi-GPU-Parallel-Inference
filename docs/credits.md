# Who did what: ownership and credits

This file exists so nobody has to argue about who did what. It is the single source of truth for authorship, it says how
authorship is proven, and it records the past work as shared where it was shared.

## 1. How authorship is proven (mechanical, not remembered)

An artifact belongs to the person who can show all four of:

1. **the commit** — `git log --format='%an %ae' -- <path>` names them as author of the change;
2. **the PR** — titled `P1 variance study — Pranav`, reviewed by someone else, merged by them;
3. **the results `README.md`** — every new directory under `results/` carries an `README.md` with the operator's name, the
   Kaggle/NVIDIA account, the session start and end, and the commit hash the run used;
4. **the report section line** — each section of `docs/report.md` ends with `*Section author: <name>; data: <results path>*`.

If a name is not in those four places, it is not an author of that artifact. Being present when a command ran is a
contribution to the *session*, not authorship of the numbers — say so in the PR description, not in the artifact.

Reviewers are named in the PR only. Review is real work, but it does not make the reviewer an author, and it cannot be
used to claim the artifact later.

## 2. Past work: recorded as shared, not up for grabs

GPU access note: the NVIDIA Lab slot was a **one-time grant** and is gone. Kaggle "GPU T4 x2" (each person's own account)
is the only GPU path left, so every lane below is runnable by its owner without borrowing anything.

| Artifact | Session | Credit |
|---|---|---|
| `results/full/`, `results/autopilot/`, `results/libs/` (92 benchmark + 1 comm record) | 2 × Tesla T4, Kaggle "GPU T4 x2"; stdout in `results/full/kaggle_run.log` | **Joint.** Operated by Pranav Samal; Ashwin V S and Gauree Hatkar were present for setup and result checks. Anushka More was not involved. No individual owns these numbers and no one may present them as their own deliverable. |
| `results/nvidia_lab/` | 1 × NVIDIA L40S-24Q, NVIDIA Lab slot | **Joint**, same rule: it is a shared baseline, credited to whoever was on that slot, and it is not re-claimed by anyone later. |
| `tp/`, `pp/`, `models/`, `bench/`, `server/`, `frontend/`, `tests/` (the implementation) | built before the measurement sessions | **Joint.** Reviewable per file with `git log`, but the project deliverable is shared. |
| `docs/report.md` (current text) | written from the measured records | **Joint** until section authorship lines are added; after that each section names its author. |

Consequence, and this is the point of the table: **nobody is asked to redo past work, and nobody can claim past work
solo.** All individual claims start from the new artifacts in §3.

## 3. Current lanes: one owner per path

| Person | Owns (writes only here) | Does not touch |
|---|---|---|
| **Anushka More** | `results/variance/**`, `results/decode/**`, `docs/demo.md` | `results/realmodel/**`, `results/optim/**`, `results/full/**` (baseline is closed), `docs/report.md`, `docs/interconnect-analysis.md` |
| **Ashwin V S** | `results/optim/**`, `bench/plan.py`, `tests/test_plan.py`, and the optimisation code behind a flag | `results/full/**` (baseline is closed), `results/variance/**`, `results/decode/**`, `results/realmodel/**`, `docs/report.md` |
| **Gauree Hatkar** | `docs/interconnect-analysis.md`, `results/realmodel/**` | `results/optim/**`, `results/variance/**`, `results/decode/**`, `docs/report.md` |
| **Pranav Samal** | `docs/report.md`, `.github/workflows/**`, `docs/open-questions.md`, `docs/decisions.md`, `frontend/api/test/**` | all `results/**`, `docs/interconnect-analysis.md` |

Rules that keep this from becoming a dispute:

- **No silent takeover.** If someone stalls, the task is reassigned by editing `docs/remaining-work-split.md` with a date.
  Taking over without that edit is a process violation, whatever the intention.
- **Contributors hand over text, not commits.** Anushka, Ashwin and Gauree write their report sections as a PR comment or a
  file in their own area; Pranav pastes them verbatim into `docs/report.md` with the author line. He edits style, never
  their numbers.
- **One PR per item, titled with the item id and owner.** Two people on one PR means two authors — avoid it.
- **Disagreeing about a row here is allowed** — open a PR that changes the row and say why. This file is judged by the
  commit history, not by who speaks first.

## 4. At hand-over

The contributions table in this file is what goes into `README.md`'s Team section and into the report's front matter, so
the written deliverable carries the same attribution as the repository. If the two ever disagree, the report is wrong and
gets fixed to match this file.

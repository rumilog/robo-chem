#!/usr/bin/env python3
"""
How long each experiment run took, and where the time went.

Reads every run record (experiments/agent_run_*.json and
experiments/run_*/agent_run_*.json) and each run folder's console.log, and
writes RUN_TIMINGS.md. No robot, camera or model is touched.

    python scripts/run_timings.py                 # writes RUN_TIMINGS.md
    python scripts/run_timings.py --out other.md

Where each number comes from:
  total        record["seconds"]: from the start of the run (sheet read)
               to the record being written.
  steps        sum of each step's "seconds": the skill-call model call,
               then the skill itself (its camera scans and its motion).
  checks       sum of step["check"]["seconds"]: the after-step photo check
               (one model call), run after the step's clock stopped.
  preflight    record["preflight"]["seconds"]: camera scans of every
               target before the arm starts, plus any cup it moves.
  perception   console.log lines "full scan for 'x': N s" and "reusing it,
               N s" after the first step: the cameras, SAM 3 and the label
               reads inside the skills.
  skill calls  NOT logged per step. Estimated as steps x the median step
               time of the dry runs, where a step is only that model call.
  arm motion   steps - perception - skill calls: the arm and gripper
               moving, homing between skills, and the skills' own settle
               waits. A remainder, not a measurement.
  planning     total - steps - checks - preflight: the sheet read, the
               scene call, the first plan, and photos after pours/at the end.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
ORDER = ["magic_beaker", "jellyfish", "make_it_blue", "make_it_red"]
TITLES = {"magic_beaker": "Magic Beaker", "jellyfish": "Jellyfish",
          "make_it_blue": "Make It Blue with a Base!",
          "make_it_red": "Make It Red with an Acid!"}

#: Full runs left out of the averages by choice: five runs per experiment
#: (the user, 2026-12-09: Jellyfish without its first run and its last two,
#: Make It Red without its last). Still listed, marked with a dagger.
EXCLUDED = {
    "agent_run_20261022_145232.json",   # Jellyfish, first
    "run_20261204_112458",              # Jellyfish, second to last
    "run_20261204_115745",              # Jellyfish, last
    "run_20261203_184824",              # Make It Red, last
}

SCAN_RE = re.compile(r"full scan for '.*?': ([0-9.]+)s")
REUSE_RE = re.compile(r"reusing it, ([0-9.]+)s")
RUN_RE = re.compile(r"^\[run\] everything from this run goes in")
STEP_RE = re.compile(r"^\[step \d+\]")


def bench_of(record: dict, console: str | None) -> str | None:
    if console:
        m = re.search(r"^Bench '([a-z_]+)'", console, re.M)
        if m:
            return m.group(1)
    goal = (record.get("goal") or "").lower()
    if "magic beaker" in goal:
        return "magic_beaker"
    if "jellyfish" in goal:
        return "jellyfish"
    return None


def segments(console: str) -> list:
    """console.log split per invocation (a resume appends to the same file)."""
    parts, cur = [], []
    for line in console.splitlines():
        if RUN_RE.match(line) and cur:
            parts.append(cur)
            cur = []
        cur.append(line)
    if cur:
        parts.append(cur)
    return parts


def perception_in_steps(lines: list) -> tuple:
    """Seconds of camera scans after the first step, and the number of scans."""
    total, n, started = 0.0, 0, False
    for line in lines:
        if STEP_RE.match(line):
            started = True
        if not started:
            continue
        m = SCAN_RE.search(line) or REUSE_RE.search(line)
        if m:
            total += float(m.group(1))
            n += 1
    return total, n


def load() -> list:
    paths = sorted(list(EXPERIMENTS.glob("agent_run_*.json"))
                   + list(EXPERIMENTS.glob("run_*/agent_run_*.json")))
    runs = []
    for path in paths:
        try:
            rec = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        log = path.parent / "console.log"
        console = (log.read_text(encoding="utf-8", errors="ignore")
                   if path.parent != EXPERIMENTS and log.exists() else None)
        runs.append({"path": path, "rec": rec, "console": console,
                     "bench": bench_of(rec, console)})
    return runs


def dry_step_seconds(runs: list) -> float:
    vals = [float(s.get("seconds") or 0) for r in runs if r["rec"].get("dry_run")
            for s in r["rec"].get("steps") or [] if s.get("seconds")]
    return statistics.median(vals) if vals else 0.0


def is_full(rec: dict) -> bool:
    """Ran from step 1 to the plan's last step on the robot, in one go."""
    if rec.get("dry_run") or rec.get("resumed_from") or not rec.get("seconds"):
        return False
    plan = (rec.get("plans") or [{}])[-1].get("subtasks") or []
    done = {int(s.get("subtask_index") or 0) for s in rec.get("steps") or []}
    return bool(plan) and max(done or {0}) >= len(plan) \
        and rec.get("outcome") in ("success", "finished_with_failures")


def breakdown(run: dict, llm_step: float) -> dict:
    rec = run["rec"]
    steps = rec.get("steps") or []
    total = float(rec.get("seconds") or 0)
    step_s = sum(float(s.get("seconds") or 0) for s in steps)
    check_s = sum(float((s.get("check") or {}).get("seconds") or 0) for s in steps)
    pre_s = float((rec.get("preflight") or {}).get("seconds") or 0)
    out = {"total": total, "steps": step_s, "checks": check_s, "preflight": pre_s,
           "planning": max(0.0, total - step_s - check_s - pre_s),
           "n_steps": len(steps), "ok": sum(1 for s in steps if s.get("success")),
           "perception": None, "scans": None, "skill_calls": None, "motion": None}
    if run["console"]:
        segs = [s for s in segments(run["console"]) if any(STEP_RE.match(l) for l in s)]
        # A folder's first run with steps is the one a non-resumed record wrote.
        if segs:
            perc, n = perception_in_steps(segs[0])
            if n:
                llm = llm_step * len(steps)
                out.update(perception=perc, scans=n, skill_calls=llm,
                           motion=max(0.0, step_s - perc - llm))
    return out


def mins(s) -> str:
    return "–" if s is None else f"{s / 60:.1f}"


def pct(part, whole) -> str:
    return "–" if part is None or not whole else f"{100 * part / whole:.0f}%"


def write(runs: list, out: Path) -> str:
    llm_step = dry_step_seconds(runs)
    full = [r for r in runs if r["bench"] and is_full(r["rec"])]
    for r in full:
        r["t"] = breakdown(r, llm_step)
    # A run that jammed early and refused the rest in ~2 s each "finished"
    # without doing the experiment (run_20261203_203316: 1/20 in 5.6 min).
    aborted = [r for r in full if r["t"]["ok"] < r["t"]["n_steps"] / 2]
    chosen_out = [r for r in full if r["path"].parent.name in EXCLUDED
                  or r["path"].name in EXCLUDED]
    counted = [r for r in full if r not in aborted and r not in chosen_out]

    L = ["# Run timings", "",
         "How long each experiment takes on the real cell, and where the time goes.",
         "Generated by `python scripts/run_timings.py` from the run records in",
         "`experiments/`; re-run it after new runs. "
         f"{len(full)} full runs, from {len(runs)} records.", "",
         "**A full run** went from step 1 to the plan's last step in one go on the",
         "robot: not a dry run, not a resume, not stopped or blocked early.",
         "\"Clean\" means every step succeeded. Times are wall-clock minutes.",
         "Averages leave out a full run where fewer than half the steps succeeded",
         "(marked * below): it jammed early and the rest were refused in ~2 s each.",
         "They also leave out the runs marked † below, so that each experiment",
         "is averaged over five runs: Jellyfish's first and last two, and Make It",
         "Red's last.", ""]

    L += ["## Average length per experiment", "",
          "| Experiment | Steps | Full runs | Mean (min) | Range (min) | Clean runs | Mean clean (min) |",
          "|---|---|---|---|---|---|---|"]
    for b in ORDER:
        rs = [r for r in counted if r["bench"] == b]
        if not rs:
            continue
        tot = [r["t"]["total"] for r in rs]
        clean = [r["t"]["total"] for r in rs if r["t"]["ok"] == r["t"]["n_steps"]]
        steps = sorted({r["t"]["n_steps"] for r in rs})
        L.append(f"| {TITLES[b]} | {'/'.join(map(str, steps))} | {len(rs)} | "
                 f"{mins(statistics.mean(tot))} | {mins(min(tot))}–{mins(max(tot))} | "
                 f"{len(clean)} | {mins(statistics.mean(clean)) if clean else '–'} |")
    L.append("")

    L += ["## Where the time goes (mean of full runs with a console.log)", "",
          "| Experiment | Runs | Total | Planning + photos | Preflight | Perception in skills | Skill-call model (est.) | Arm motion (remainder) | Step checks |",
          "|---|---|---|---|---|---|---|---|---|"]
    for b in ORDER:
        rs = [r for r in counted if r["bench"] == b and r["t"]["perception"] is not None]
        if not rs:
            continue
        m = {k: statistics.mean(r["t"][k] for r in rs)
             for k in ("total", "planning", "preflight", "perception", "skill_calls",
                       "motion", "checks")}
        cell = lambda k: f"{mins(m[k])} ({pct(m[k], m['total'])})"
        L.append(f"| {TITLES[b]} | {len(rs)} | {mins(m['total'])} | {cell('planning')} | "
                 f"{cell('preflight')} | {cell('perception')} | {cell('skill_calls')} | "
                 f"{cell('motion')} | {cell('checks')} |")
    L += ["", "Minutes, with the share of the total in brackets.", "",
          "- **Perception overall** is preflight plus perception in skills: the cameras",
          "  capture one at a time, then SAM 3, then (for labelled containers) one",
          "  model call per camera to read the labels. A full scan takes ~11.6 s for a",
          "  tool and ~13-14 s for a labelled container; a reused scan ~6.3 s.",
          f"- **Skill-call model** is estimated: {llm_step:.1f} s per step, the median",
          "  step time of the dry runs, where a step is only that call. It is not",
          "  logged on real runs. Steps the model refused on real runs took ~2 s",
          "  each (run_20261203_203316), which agrees.",
          "- **Arm motion** is what is left of the step time: the arm and gripper",
          "  moving, homing before each scan, and the skills' settle waits. It also",
          "  holds the few camera reads made inside a motion (the scoop's powder",
          "  surface map, the scale reading), which are not logged as scans.",
          "- **Preflight** is mostly scans, but Magic Beaker's also moves cups.",
          "- **Planning + photos** is reading the sheet, the scene call, the first",
          "  plan, and the bench photos after pours and at the end.", ""]

    L += ["## Every full run", "",
          "| Run | Experiment | Outcome | Steps ok | Total | Planning + photos | Preflight | Perception in skills (scans) | Arm motion | Checks |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(full, key=lambda r: (ORDER.index(r["bench"]), r["path"].name)):
        t = r["t"]
        name = (r["path"].parent.name if r["path"].parent != EXPERIMENTS
                else r["path"].name)
        perc = "–" if t["perception"] is None else f"{mins(t['perception'])} ({t['scans']})"
        name += "*" if r in aborted else ("†" if r in chosen_out else "")
        L.append(f"| `{name}` | {TITLES[r['bench']]} | {r['rec'].get('outcome')} | "
                 f"{t['ok']}/{t['n_steps']} | {mins(t['total'])} | {mins(t['planning'])} | "
                 f"{mins(t['preflight'])} | {perc} | {mins(t['motion'])} | {mins(t['checks'])} |")
    L += ["", "Runs from before 2026-11-04 have no console.log (the one-folder-per-run",
          "rule came then), so they have no perception split.", ""]

    others = [r for r in runs if r not in full and not r["rec"].get("dry_run")]
    L += ["## Not counted", "",
          f"{len(others)} other robot records: resumes (they cover only the steps after the",
          "stop), and runs blocked or stopped before the last step. Runs stopped with",
          "Ctrl-C write no record at all and are not here.", ""]
    text = "\n".join(L)
    out.write_text(text, encoding="utf-8")
    return text


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(ROOT / "RUN_TIMINGS.md"))
    args = ap.parse_args()
    print(write(load(), Path(args.out)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""
The closed loop: LLM agents in, real skills out.

Merged from robomail_Aliyah/orchestrator.py, which ran

    booklet page -> goal -> scene -> plan -> affordance -> motion primitives
                 -> FAKE executor (the arm never moved) -> verify -> replan

Everything up to the executor is kept, and the executor is replaced by
:class:`robochem.skills.SkillsExecutor`, which is the same object whether the
cell is the Franka in the camera cage or the MuJoCo model of it. So:

    task (or instruction photo)
      -> Scene agent          what is on the bench, named so a skill can find it
      -> Planner              ordered sub-tasks
      -> per sub-task:
           Skill-call agent   one executable call, chosen from SKILL_REGISTRY
           SkillsExecutor     the arm actually moves
      -> ChemistryVerifier    real CV on real (or rendered) frames
      -> on failure: the planner replans, up to ``max_replans``
      -> one JSON trial record

Differences from upstream worth knowing about:

  * The gripper state fed back to the agents is measured from the arm, not
    assumed from the plan. Upstream's step planner was told to "assume every
    upstream step already succeeded"; here a tool that was dropped shows up as a
    disagreement between what we think is held and what the jaws report, and
    that disagreement is what gets handed to the replanner.
  * Verification is skippable, and skipped by default in simulation. MuJoCo has
    no chemistry -- the granules are bouncy spheres -- so a colour-change check
    there fails for reasons that have nothing to do with the plan, and every
    failure burns a replanning attempt. See ``verify``.
  * There is no retry-the-same-call recovery. The old VLMOrchestrator re-ran a
    failed step up to three times unchanged, which for a skill that failed
    because it could not see its target is three identical failures. A failure
    goes to the planner, which can change the approach.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import numpy as np

from robochem.agents import config as agent_config
from robochem.agents import planner as planner_agent
from robochem.agents import scene as scene_agent
from robochem.agents import skill_planner
from robochem.agents.llm_client import LLMResponseError, MissingAPIKeyError
from robochem.agents.planner import Plan, SubTask
from robochem.agents.robot_profile import (DEFAULT_PROFILE, CapabilityWorkaround,
                                           RobotProfile)
from robochem.agents.skill_catalog import CATALOG, InfeasibleSkill
from robochem.agents.skill_planner import SkillCall, StepOutcome

#: Default cap on corrective replanning attempts.
MAX_REPLANS = 2

#: With keep_going, the skills tried once more before the run passes over
#: them: they fail before doing anything (no grasp, no bite), so a second try
#: cannot pour or dump twice.
RETRY_SKILLS = ("pick_up", "scoop", "pick_pipette")

#: How far a pour may tip when the container it pours from still has another
#: pour to make before it is put down. A tilted container keeps what lies below
#: its rim at that angle, whatever it held before -- the beaker ~24 ml at 80
#: deg (robochem.sim.lab's geometry) -- so the later pour has something left.
#: "Pour some indicator into A ... then some into B" was planned as 90 into A
#: in 2 of 3 runs on 2026-10-03, which emptied the beaker into A and left B
#: without indicator. The angle is the model's to choose; emptying a container
#: that still has work to do is not.
#: 60 on the user's word (2026-10-08: step 23, the beaker's pour into A, "turn
#: that 80 into 60"). The real beaker (r 22 mm, ~60 mm, both unmeasured) with
#: 50 ml spills from ~51 deg and keeps ~33 ml at 60, for B. The sim's wider
#: beaker keeps everything below ~70, so in sim this first pour gives little.
POUR_KEEP_SOME_DEG = 60.0
#: The last pour of a container that pours more than once empties it (the
#: user, 2026-10-15: "if the container needs to pour again, the first time the
#: angle should be 60, the second 90").
POUR_LAST_DEG = 90.0
#: The first pour into a container that is poured into again: A into C, with
#: B into C after it. 65 (the user, 2026-10-15), not 60: the clear cup keeps
#: ~11 ml at 60 and ~6 at 65 of its ~25, and C fizzes most and stays purple
#: with ~70-80% of A in it (estimate, sim scoop masses; see progress.md).
#: 90 since 2026-11-05: on the robot, A at 65 poured only a little into C (the
#: beaker had filled A short), and the user asked for more tip.
POUR_FIRST_INTO_SHARED_DEG = 90.0

#: Skills after which the bench is photographed, when the orchestrator is
#: given a ``snapshot``. The colours of this experiment change at the pours,
#: and a cup's colour is gone once it is poured out: on 2026-10-15 the report
#: could not say whether B had turned blue, because by the time it looked B
#: was empty. Each pour ends with the arm at home, clear of the cameras.
SNAPSHOT_AFTER = ("pour",)


def _same_container(a: str, b: str) -> bool:
    a, b = (a or "").strip().lower(), (b or "").strip().lower()
    return bool(a and b) and (a == b or a in b or b in a)


_PLACE_RE = re.compile(
    r"^\s*(?:place|put)\s+(?:down\s+)?(?:the\s+)?(?P<obj>.+?)(?P<back>\s+back)?"
    r"(?:\s+(?:down|to|on|onto|at|in|into)(?:\s+(?:the\s+)?(?P<dest>.+?))?)?\s*\.?\s*$")
_PICK_RE = re.compile(
    r"^\s*(?:pick(?:_up|\s+up)|grasp)\s+(?:the\s+)?(?P<obj>.+?)(?:\s+again)?\s*\.?\s*$")


def drop_needless_regrasps(plan: Plan) -> List[str]:
    """
    Take out a put-down that is followed straight away by picking the same
    object up again, and renumber the sub-tasks. Says what it took out.

    2026-10-15: the planner wrote "place the plastic beaker back" and then
    "pick_up the plastic beaker" between its two pours (sub-tasks 24-25),
    giving "the beaker must be put down before pouring into the next cup",
    which nothing requires. The pair moves nothing and costs a scan and a
    grasp, either of which can fail. A put-down that takes the object
    somewhere else (not back where it came from) is kept.
    """
    kept: List[SubTask] = []
    notes: List[str] = []
    subtasks = list(plan.subtasks)
    i = 0
    while i < len(subtasks):
        here = subtasks[i]
        after = subtasks[i + 1] if i + 1 < len(subtasks) else None
        put = _PLACE_RE.match(here.description.lower())
        picked = _PICK_RE.match(after.description.lower()) if after is not None else None
        if put and picked and _same_container(put.group("obj"), picked.group("obj")):
            dest = (put.group("dest") or "").strip()
            moved = (dest and not put.group("back") and not _same_container(dest, put.group("obj"))
                     and not dest.startswith(("its ", "original", "where")))
            if not moved:
                notes.append(f"dropped sub-tasks {here.index}-{after.index} "
                             f"('{here.description}', then '{after.description}'): "
                             f"it keeps hold of {put.group('obj')} instead")
                i += 2
                continue
        kept.append(here)
        i += 1
    if notes:
        plan.subtasks = [replace(s, index=n) for n, s in enumerate(kept, start=1)]
    return notes


#: The tool every stir is done with (its name on every bench and in sim).
STIRRER = "stirrer"

_STIR_RE = re.compile(r"\b(?:stir(?:s|red|ring)?|mix(?:es|ed|ing)?)\b")
_ACTION_RE = re.compile(r"\b(dispense|dispensing|drip|dripping|add|adding|pour|pouring|"
                        r"dump|dumping|scoop|scooping)\b")
_STIR_TAIL_RE = re.compile(
    r"[\s,;]*(?:while|and(?:\s+then)?|then|,)\s+(?:also\s+)?stir(?:s|ring)?\b.*$")
_HOLD_PICK_RE = re.compile(
    r"^\s*(?:pick_pipette|pick(?:_up|\s+up)?|grasp|take)\b\s*(?:the\s+)?(?P<obj>.*?)"
    r"(?:(?:\s+|(?<=\s))(?:from|out of|again)\b.*)?\s*\.?\s*$")


def _is_stirrer(name: str) -> bool:
    name = (name or "").strip().lower()
    return STIRRER in name and "holder" not in name


def fix_stir_grip(plan: Plan) -> List[str]:
    """
    Make every stir run with the stirrer in hand, and renumber. Says what it changed.

    Walks the plan, tracking what the gripper holds after each pick and put-down:

    * a stir while something else is held: put that back, pick up the stirrer;
    * a stir while nothing is held: pick up the stirrer;
    * a stir combined with another action ("dispense ... while stirring"):
      split into that action, then the stirrer steps, then the stir;
    * a "place the stirrer back" while the stirrer is not held: taken out
      (putting back a stirrer the gripper does not hold cannot be done);
    * a pick of anything else while the stirrer is held: the stirrer goes
      back first; and a stirrer still held at the end goes back.

    The user, 2026-12-02: "when stir is mentioned the program should know to
    drop what it's currently holding then pick up the stirrer". Prompt notes
    alone did not hold: Make It Blue 2026-11-18 planned "dispense from
    pipette into beaker while stirring" and the stir steps all failed.
    """
    out: List[SubTask] = []
    notes: List[str] = []
    held = ""

    def add(text: str, why: str, target: str = "none") -> None:
        out.append(SubTask(index=0, description=text, rationale=why,
                           target_container=target))

    picked_by: Dict[str, str] = {}   # object -> the sub-task text that picked it
    released: set = set()            # objects put down and not picked up since
    set_aside = ""                   # what was put back to free the hand for the stirrer

    def put_back(obj: str, why: str, note: str) -> None:
        add(f"place the {obj} back", why)
        notes.append(note)
        released.add(obj)

    def do_action(st: SubTask) -> None:
        nonlocal held, set_aside
        text = st.description.strip()
        if _is_stirrer(held) and set_aside and _ACTION_RE.search(text.lower()):
            # An action that needs the tool set aside for the stir (the
            # dispense the planner left after "pick up the stirrer").
            put_back(STIRRER, f"the {set_aside} is needed again",
                     f"put the stirrer back before sub-task {st.index} ('{text}')")
            add(picked_by.get(set_aside, f"pick up the {set_aside}"),
                f"sub-task '{text}' needs the {set_aside}")
            notes.append(f"picked the {set_aside} up again for sub-task {st.index}")
            held, set_aside = set_aside, ""
            released.discard(held)
        out.append(st)

    for st in plan.subtasks:
        text = st.description.strip()
        low = text.lower()
        put = _PLACE_RE.match(low)
        pick = None if put else _HOLD_PICK_RE.match(low)
        if put:
            obj = put.group("obj").strip()
            if not _same_container(obj, held) and (
                    _is_stirrer(obj) or any(_same_container(obj, r) for r in released)):
                notes.append(f"dropped sub-task {st.index} ('{text}'): the {obj} "
                             f"is not held, so it cannot be put back")
                continue
            out.append(st)
            released.add(held or obj)
            held = ""
            continue
        if pick:
            obj = pick.group("obj").strip() or "pipette"
            if held and _same_container(obj, held):
                notes.append(f"dropped sub-task {st.index} ('{text}'): the {obj} "
                             f"is already held")
                continue
            if held:
                put_back(held, "only one object can be held",
                         f"put the {held} back before sub-task {st.index} ('{text}')")
            set_aside = held if _is_stirrer(obj) else ""
            out.append(st)
            held = obj
            picked_by[obj] = text
            released.discard(obj)
            continue
        if _STIR_RE.search(low):
            target = st.target_container
            if _ACTION_RE.search(low):
                # "dispense into the beaker while stirring": the action first,
                # with what is held now, then the stir.
                action = _STIR_TAIL_RE.sub("", text).strip()
                if action and action.lower() != low and not _STIR_RE.search(action.lower()):
                    do_action(replace(st, description=action))
                    tgt = (target if target and target.lower() != "none" else "")
                    stir_text = f"stir the {tgt}" if tgt else "stir"
                    notes.append(f"split sub-task {st.index} ('{text}') into "
                                 f"'{action}' and '{stir_text}'")
                    st = replace(st, description=stir_text)
            if not _is_stirrer(held):
                if held:
                    put_back(held, "the stirrer is needed next",
                             f"put the {held} back before stir sub-task {st.index}")
                    set_aside = held
                add(f"pick up the {STIRRER}", "every stir is done with the stirrer")
                notes.append(f"picked up the stirrer before stir sub-task {st.index}")
                held = STIRRER
                released.discard(STIRRER)
            out.append(st)
            continue
        do_action(st)
    if _is_stirrer(held):
        add(f"place the {STIRRER} back", "tools go back where they were found")
        notes.append("put the stirrer back at the end of the plan")
    if notes:
        plan.subtasks = [replace(s, index=n) for n, s in enumerate(out, start=1)]
    return notes


def parse_step_overrides(text: str) -> Dict[str, Any]:
    """
    ``pour_angle=60 to_floor=false`` -> ``{"pour_angle": 60, "to_floor": False}``.

    What an operator types at the --step prompt to change a call before it
    runs. Values are read as JSON (numbers, true/false, lists), else as text.
    """
    out: Dict[str, Any] = {}
    for key, raw in re.findall(r"(\w+)\s*=\s*(\[[^\]]*\]|\"[^\"]*\"|'[^']*'|[^\s,]+)", text or ""):
        try:
            out[key] = json.loads(raw.replace("'", '"'))
        except (json.JSONDecodeError, ValueError):
            out[key] = raw.strip("'\"")
    return out

#: Guard against a planner that emits an unbounded list of sub-tasks. The
#: booklet's Magic Beaker is 28 skill calls start to finish (two scoops, three
#: stirs, five pours and every tool put back), so 24 refused it.
MAX_SUBTASKS = 40


@dataclass
class StepRecord:
    """One executed (or refused) sub-task, for the trial log."""

    attempt: int
    subtask_index: int
    subtask: str
    skill: Optional[str] = None
    params: Dict[str, Any] = field(default_factory=dict)
    success: bool = False
    failure_kind: Optional[str] = None      # planning | execution | None
    reason: str = ""
    result: Dict[str, Any] = field(default_factory=dict)
    seconds: float = 0.0
    #: What the orchestrator changed in the model's call before running it.
    adjusted: str = ""
    #: Photos of the bench taken right after this step (SNAPSHOT_AFTER).
    photos: List[str] = field(default_factory=list)
    #: What StepChecker saw in the target afterwards (pour, dump), or None.
    check: Optional[Dict[str, Any]] = None

    def as_dict(self) -> dict:
        return {
            "attempt": self.attempt,
            "subtask_index": self.subtask_index,
            "subtask": self.subtask,
            "skill": self.skill,
            "params": self.params,
            "adjusted": self.adjusted,
            "success": self.success,
            "failure_kind": self.failure_kind,
            "reason": self.reason,
            "result": self.result,
            "seconds": round(self.seconds, 2),
            "photos": list(self.photos),
            "check": self.check,
        }


@dataclass
class TaskOutcome:
    """What one run produced."""

    success: bool
    outcome: str                # success | failed | blocked
    goal: Optional[str]
    reason: str
    replans: int
    steps: List[StepRecord] = field(default_factory=list)
    record: Dict[str, Any] = field(default_factory=dict)
    log_path: Optional[str] = None

    def as_dict(self) -> dict:
        return {
            "success": self.success,
            "outcome": self.outcome,
            "goal": self.goal,
            "reason": self.reason,
            "replans": self.replans,
            "steps": [s.as_dict() for s in self.steps],
            "log_path": self.log_path,
        }


class AgentOrchestrator:
    """Runs one task end to end, closed loop and unattended."""

    def __init__(
        self,
        skills_executor,
        vision_system,
        robot=None,
        *,
        verifier=None,
        profile: RobotProfile = DEFAULT_PROFILE,
        max_replans: int = MAX_REPLANS,
        verify: bool = True,
        dry_run: bool = False,
        log_dir: Optional[str] = "experiments",
        llm_client_override=None,
        verbose: bool = True,
        confirm=None,
        snapshot=None,
        step_checker=None,
        preflight=None,
        keep_going: bool = False,
    ) -> None:
        """
        Args:
            skills_executor: :class:`~robochem.skills.SkillsExecutor` over the
                arm, real or simulated.
            vision_system: The same ``VisionSystem`` those skills use. Frames
                for scene understanding and verification come from it.
            robot: The arm, for reading gripper width. Optional -- without it the
                held-object state is bookkeeping only, and says so.
            verifier: :class:`ChemistryVerifier`, or None to build one lazily.
            profile: Robot capability profile injected into every prompt.
            max_replans: Corrective attempts before reporting failure.
            verify: Run the chemistry check at the end. Turn this off in
                simulation, where there is no chemistry to check.
            dry_run: Plan and print every skill call without executing any of
                them. The LLM half of the pipeline runs in full; the arm does
                not move. This is the cheap way to see what the model would do.
            log_dir: Where to write the trial record, or None for no file.
            llm_client_override: Transport double, for tests.
            verbose: Narrate to stdout.
            confirm: ``confirm(subtask, call) -> bool``, asked before every
                skill runs on the arm; False stops the run there, without a
                replan. For a first run on hardware, one step at a time.
            snapshot: ``snapshot(subtask, call) -> [paths]``, photographs the
                bench after every successful step whose skill is in
                SNAPSHOT_AFTER; the paths go in the step record as ``photos``
                for the report. A snapshot that fails is reported and the run
                goes on.
            step_checker: :class:`~robochem.orchestrator.step_checks.StepChecker`,
                which looks at a pour's or dump's target afterwards; None for
                no check. Only a strict checker's "suspect" fails the step.
            preflight: :class:`~robochem.orchestrator.preflight.Preflight`,
                run on the plan before the first step: targets out of reach
                are moved while the gripper is still empty. None skips it.
            keep_going: A failed sub-task does not end the run (the user,
                2026-11-04: "不要中断"). pick_up / scoop / pick_pipette are tried
                once more; whatever still fails is logged and passed over, and
                the run goes on to the next sub-task with no replan.
        """
        self.skills = skills_executor
        self.vision = vision_system
        self.robot = robot
        self._verifier = verifier
        self.profile = profile
        self.max_replans = int(max_replans)
        self.verify = bool(verify)
        self.dry_run = bool(dry_run)
        self.log_dir = log_dir
        self.llm = llm_client_override
        self.verbose = verbose
        self.confirm = confirm
        self.snapshot = snapshot
        self.step_checker = step_checker
        self.preflight = preflight
        self.keep_going = bool(keep_going)
        self._skipped: List[str] = []

        # What we believe is in the gripper. The arm is the authority on whether
        # anything is held; only the name is bookkeeping.
        self.held_object: Optional[str] = None
        # Where the held tool's working end sits relative to the grasp, as the
        # pick_up that grasped it measured off the point cloud. Not a property
        # of the tool -- it moves with the grasp -- so it is re-measured every
        # time something is picked up and forgotten the moment it is put down.
        self.held_tool_offset: Optional[List[float]] = None
        self.history: List[StepOutcome] = []

    # ------------------------------------------------------------- narration
    def _say(self, message: str) -> None:
        if self.verbose:
            print(message)

    # ------------------------------------------------------------ the run
    def run(
        self,
        task: Optional[str] = None,
        *,
        instruction_image: Optional[str] = None,
        experiment_name: Optional[str] = None,
        follow_steps: bool = False,
        resume: Optional[dict] = None,
        from_step: Optional[int] = None,
    ) -> TaskOutcome:
        """
        Run one task from a description (or an instruction photo) to a verdict.

        ``resume`` is an earlier run's record: its goal and its last plan are
        taken as they were, the sub-tasks before ``from_step`` (default: the
        one that failed) are not run again, and what they left behind -- what
        is held, where each object was picked from, the held tool's measured
        offset -- is restored from their recorded results. The bench must
        still be as that run left it.

        Never raises for an ordinary failure: a missing API key, an infeasible
        plan, a skill that could not find its target and a spent retry budget all
        come back as a reported outcome with a reason.
        """
        started = time.time()
        self.history = []
        self.held_object = None
        self.held_tool_offset = None
        record: Dict[str, Any] = {
            "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            "models": agent_config.describe(),
            "dry_run": self.dry_run,
            "verify": self.verify,
            "max_replans": self.max_replans,
            "provenance": _provenance(),
            "events": [],
        }

        # --- the goal ----------------------------------------------------
        if resume is not None:
            task = str(resume.get("goal") or "")
            instruction_image = None
            record["resumed_from"] = {"started": resume.get("started"),
                                      "log_path": resume.get("log_path")}
        if instruction_image:
            self._say(f"[goal] reading instructions from {instruction_image}")
            try:
                parsed = self.vision.instruction_parser.parse_instruction_image(
                    instruction_image
                )
            except Exception as exc:
                return self._blocked(record, "instruction_parse", str(exc), None, started)
            record["instruction"] = parsed
            task = parsed.get("goal") or task
            steps = [str(x).strip() for x in (parsed.get("steps") or []) if str(x).strip()]
            if follow_steps and task and steps:
                # Off by default: the research design hands the planner the goal
                # alone and lets it decompose. To EXECUTE a written procedure,
                # the planner needs the procedure -- given only "prepare a citric
                # acid mixture", it dumped into the beaker instead of the cup the
                # sheet named and never stirred (sim, 2026-10-02).
                task = (f"{task} Follow the instruction sheet's steps in order, "
                        f"as far as this bench allows: "
                        + " ".join(f"({i}) {t}" for i, t in enumerate(steps, 1)))
            record["follow_steps"] = bool(follow_steps)
        if not task:
            return self._blocked(
                record, "goal", "no task description and no instruction image", None, started
            )
        record["goal"] = task
        self._say(f"[goal] {task}")

        # --- the scene ---------------------------------------------------
        try:
            scene = scene_agent.comprehend_scene(
                self.vision, task, profile=self.profile, client=self.llm
            )
        except MissingAPIKeyError as exc:
            return self._blocked(record, "scene_understanding", str(exc), task, started)
        except (LLMResponseError, RuntimeError) as exc:
            return self._blocked(record, "scene_understanding", str(exc), task, started)
        record["scene"] = scene.as_dict()
        self._say(f"[scene] {len(scene.objects)} objects: "
                  f"{', '.join(scene.names) or '(none)'}")
        for name in scene.unresolvable:
            self._say(f"[scene] WARNING: '{name}' is not a name this cell can locate")

        # --- the plan ----------------------------------------------------
        if resume is not None:
            plan = _plan_from_record(resume)
        else:
            try:
                plan = planner_agent.plan_goal(
                    task, scene, profile=self.profile, client=self.llm
                )
            except MissingAPIKeyError as exc:
                return self._blocked(record, "planning", str(exc), task, started)
            except LLMResponseError as exc:
                return self._blocked(record, "planning", str(exc), task, started)
            # Not on a resume: --from-step counts in the stored plan.
            edits = drop_needless_regrasps(plan) + fix_stir_grip(plan)
            for note in edits:
                self._say(f"[plan] {note}")
            if edits:
                record["plan_edits"] = edits
        record["plans"] = [plan.as_dict()]
        self._announce_plan(plan)

        if not plan.feasible:
            return self._finish(
                record, False, "failed", task,
                plan.infeasible_reason or "the planner reported the goal infeasible",
                0, [], started,
            )

        # --- reach, before anything moves ---------------------------------
        if self.preflight is not None and not self.dry_run:
            skip = set()
            if resume is not None:
                start = int(from_step) if from_step else _failed_step(resume)
                skip = {s.index for s in plan.subtasks if s.index < start}
            ahead = replace(plan, subtasks=[s for s in plan.subtasks if s.index not in skip])
            try:
                report = self.preflight.run(self.preflight.items_from_plan(ahead))
            except Exception as exc:
                report = {"warnings": [f"preflight failed: {type(exc).__name__}: {exc}"],
                          "moved": [], "blocked": None}
                self._say(f"[preflight] {report['warnings'][0]}; going on without it")
            record["preflight"] = report
            if report.get("blocked"):
                return self._blocked(record, "preflight", report["blocked"], task, started)

        # --- execute, verify, replan -------------------------------------
        # Four camera captures, so only when something will compare against them.
        before = self._frames() if (self.verify and not self.dry_run) else []
        steps: List[StepRecord] = []
        completed: List[SubTask] = []
        attempt = 0
        replans = 0
        active = plan
        reason = ""
        if resume is not None:
            start = int(from_step) if from_step else _failed_step(resume)
            completed = [s for s in plan.subtasks if s.index < start]
            active = replace(plan, subtasks=[s for s in plan.subtasks if s.index >= start])
            self._restore(resume, start)
            record["resumed_from"]["from_step"] = start
            # So a resume of this run knows what came before it too.
            record["resumed_steps"] = self._resumed_steps
            self._say(f"[resume] the plan of {resume.get('started')}: skipping sub-tasks "
                      f"1-{start - 1}, running {start}-{plan.subtasks[-1].index if plan.subtasks else start}")

        while True:
            ok, failed_subtask, failure, blocker = self._execute_plan(
                active, scene, steps, completed, attempt
            )
            if blocker is not None:
                return self._blocked(record, blocker[0], blocker[1], task, started,
                                     replans=replans, steps=steps)

            if ok and self._skipped:
                return self._finish(
                    record, False, "finished_with_failures", task,
                    f"ran every sub-task; {len(self._skipped)} failed and were passed "
                    f"over: " + " | ".join(self._skipped),
                    replans, steps, started,
                )

            if ok and self.dry_run:
                return self._finish(
                    record, True, "success", task,
                    "dry run: every sub-task resolved to a valid skill call; "
                    "nothing was executed",
                    replans, steps, started,
                )

            if ok and self.verify:
                verdict = self._verify(active, before)
                record.setdefault("verifications", []).append(verdict)
                self._say(f"[verify] {'PASS' if verdict.get('success') else 'FAIL'} "
                          f"({verdict.get('verification_type')}) "
                          f"{verdict.get('details', '')}")
                if verdict.get("success"):
                    return self._finish(record, True, "success", task,
                                        str(verdict.get("details", "verified")),
                                        replans, steps, started)
                reason = (f"every sub-task executed but the outcome was not observed: "
                          f"{verdict.get('details', 'no detail')}")
            elif ok:
                return self._finish(
                    record, True, "success", task,
                    "every sub-task executed; chemistry verification was not run",
                    replans, steps, started,
                )
            else:
                reason = failure or "a sub-task could not be carried out"

            if attempt >= self.max_replans:
                break

            attempt += 1
            replans += 1
            self._say(f"\n[replan] attempt {attempt}/{self.max_replans}: {reason}")
            try:
                active = planner_agent.replan(
                    task, scene, active,
                    failed_subtask=failed_subtask,
                    completed_subtasks=completed,
                    failure_reason=reason,
                    held_object=self._held_description(),
                    attempt=attempt,
                    max_attempts=self.max_replans,
                    profile=self.profile,
                    client=self.llm,
                )
            except MissingAPIKeyError as exc:
                return self._blocked(record, "replanning", str(exc), task, started,
                                     replans=replans, steps=steps)
            except LLMResponseError as exc:
                return self._blocked(record, "replanning", str(exc), task, started,
                                     replans=replans, steps=steps)
            record["plans"].append(active.as_dict())
            if active.diagnosis:
                self._say(f"[replan] diagnosis: {active.diagnosis}")
            self._announce_plan(active)
            if not active.feasible:
                return self._finish(
                    record, False, "failed", task,
                    f"the planner gave up during correction: {active.infeasible_reason}",
                    replans, steps, started,
                )

        return self._finish(
            record, False, "failed", task,
            f"exhausted {self.max_replans} corrective attempts; last failure was: {reason}",
            replans, steps, started,
        )

    # ------------------------------------------------------------ internals
    def _announce_plan(self, plan: Plan) -> None:
        self._say(f"[plan] {len(plan.subtasks)} sub-tasks")
        for s in plan.subtasks:
            self._say(f"   {s.index}. {s.description}")
        if plan.expected_observation:
            self._say(f"[plan] expecting: {plan.expected_observation}")
        for w in plan.capability_workarounds:
            self._say(f"[capability] {w.constraint} -> {w.adopted_approach}")

    def _execute_plan(self, plan: Plan, scene, steps: List[StepRecord],
                      completed: List[SubTask], attempt: int):
        """
        Resolve and run every sub-task of ``plan``.

        Returns ``(all_ok, failed_subtask, reason, blocker)``. ``blocker`` is set
        only for a stage that could not run at all (no API key), which is not a
        failure of the plan and must not be replanned around.
        """
        if len(plan.subtasks) > MAX_SUBTASKS:
            return (False, None,
                    f"the planner emitted {len(plan.subtasks)} sub-tasks, more than the "
                    f"{MAX_SUBTASKS} this loop will run", None)

        for subtask in plan.subtasks:
            record = StepRecord(attempt=attempt, subtask_index=subtask.index,
                                subtask=subtask.description)
            started = time.time()

            try:
                call = skill_planner.plan_skill_call(
                    subtask, scene,
                    held_object=self._held_description(),
                    history=self.history,
                    profile=self.profile,
                    client=self.llm,
                )
            except MissingAPIKeyError as exc:
                return False, subtask, str(exc), ("skill_planning", str(exc))
            except LLMResponseError as exc:
                return False, subtask, str(exc), ("skill_planning", str(exc))
            except InfeasibleSkill as exc:
                record.success = False
                record.failure_kind = "planning"
                record.reason = exc.reason
                record.seconds = time.time() - started
                steps.append(record)
                self._say(f"[step {subtask.index}] INFEASIBLE: {exc.reason}")
                if self.keep_going:
                    self._skipped.append(f"{subtask.index} (no skill call): {exc.reason}")
                    self._say(f"   [keep-going] passing over sub-task {subtask.index}; "
                              f"going on to the next")
                    continue
                return (False, subtask,
                        f"sub-task {subtask.index} ({subtask.description!r}) could not be "
                        f"expressed as a skill call: {exc.reason}", None)

            record.adjusted = self._keep_some_for_later(plan, subtask, call)
            record.skill = call.skill
            record.params = dict(call.params)
            self._say(f"\n[step {subtask.index}] {subtask.description}")
            self._say(f"   -> {call.as_command()}")
            if call.rationale:
                self._say(f"   ({call.rationale})")
            if call.speed_reason and "speed" in call.params:
                self._say(f"   (speed {call.params['speed']}: {call.speed_reason})")

            if self.dry_run:
                record.success = True
                record.reason = "dry run: not executed"
                record.seconds = time.time() - started
                steps.append(record)
                self.history.append(StepOutcome(call, True, "dry run"))
                self._apply_effect(call, True)   # no measurement without a grasp
                completed.append(subtask)
                continue

            asked = dict(call.params)
            if self.confirm is not None and not self.confirm(subtask, call):
                record.reason = "stopped by the operator before it ran"
                record.seconds = time.time() - started
                steps.append(record)
                return (False, subtask, record.reason,
                        ("operator", f"stopped by the operator before sub-task "
                                     f"{subtask.index} ({subtask.description!r})"))

            if call.params != asked:
                changed = {k: v for k, v in call.params.items() if asked.get(k) != v}
                record.params = dict(call.params)
                record.adjusted = "; ".join(filter(None, [
                    record.adjusted, f"changed by the operator at the step prompt: {changed}"]))
                self._say(f"   [operator] {changed}")
            success, result = self.skills.execute(call.skill, dict(call.params))
            if not success and self.keep_going and call.skill in RETRY_SKILLS:
                self._say(f"   FAILED: {result.get('error', 'skill reported failure')}"
                          f"\n   [keep-going] trying sub-task {subtask.index} once more")
                success, result = self.skills.execute(call.skill, dict(call.params))
            record.success = bool(success)
            record.result = _jsonable(result)
            record.reason = (
                "" if success else str(result.get("error", "skill reported failure"))
            )
            record.failure_kind = None if success else "execution"
            record.seconds = time.time() - started
            if success and self.snapshot is not None and call.skill in SNAPSHOT_AFTER:
                try:
                    record.photos = [str(p) for p in (self.snapshot(subtask, call) or [])]
                    self._say(f"   [photos] {len(record.photos)} of the bench after "
                              f"sub-task {subtask.index}")
                except Exception as exc:
                    self._say(f"   [photos] none taken: {type(exc).__name__}: {exc}")
            if success and self.step_checker is not None:
                try:
                    record.check = self.step_checker.check(call, result)
                except Exception as exc:
                    record.check = {"status": "skipped",
                                    "detail": f"{type(exc).__name__}: {exc}"}
                if record.check is not None:
                    self._say(f"   [check] {record.check['status']}"
                              f" ({record.check.get('seconds', 0)}s): "
                              f"{record.check.get('detail', '')}")
                    if record.check.get("fails_step"):
                        success = False
                        record.success = False
                        record.failure_kind = "check"
                        record.reason = (f"{call.skill} ran, but the target looked "
                                         f"wrong afterwards: {record.check.get('detail')}")
            steps.append(record)
            self.history.append(
                StepOutcome(call, bool(success), record.reason or "ok")
            )
            self._apply_effect(call, bool(success), record.result)
            self._say(f"   {'ok' if success else 'FAILED'}"
                      + (f": {record.reason}" if record.reason else ""))

            if not success and self.keep_going:
                self._skipped.append(f"{subtask.index} {call.skill}: {record.reason}")
                self._say(f"   [keep-going] passing over sub-task {subtask.index}; "
                          f"going on to the next")
                continue
            if not success:
                return (False, subtask,
                        f"sub-task {subtask.index} ({subtask.description!r}) failed: "
                        f"{call.skill} reported {record.reason}", None)
            completed.append(subtask)

        return True, None, "", None

    @staticmethod
    def _pours_from(plan: Plan, source: str) -> List[int]:
        """
        The sub-tasks of the plan that pour out of ``source``: a pour that
        names it ("pour from plastic beaker into ..."), or one made while it is
        held, following the plan's pick-ups and put-downs.
        """
        held, out = "", []
        for st in plan.subtasks:
            text = st.description.lower()
            picked = re.search(r"\bpick(?:_up|\s+up)?\s+(?:the\s+)?(.+)", text)
            if picked:
                held = picked.group(1).strip()
            elif re.search(r"\b(place|put|return|set)\b", text) and not re.search(
                    r"\bpour(s|ing)?\b", text):
                held = ""
            if re.search(r"\bpour(s|ing)?\b", text):
                named = re.search(r"\bfrom\s+(?:the\s+)?(.+?)\s+(?:into|to|over|in)\b", text)
                if _same_container(named.group(1) if named else held, source):
                    out.append(st.index)
        return out

    @staticmethod
    def _pours_into(plan: Plan, target: str) -> List[int]:
        """The sub-tasks of the plan that pour into ``target``."""
        out = []
        for st in plan.subtasks:
            text = st.description.lower()
            if not re.search(r"\bpour(s|ing)?\b", text):
                continue
            into = str(st.target_container or "").strip()
            if not into or into.lower() == "none":
                named = re.search(r"\binto\s+(?:the\s+)?(.+?)(?:\s+at\s+\d.*)?$", text)
                into = named.group(1) if named else ""
            if _same_container(into, target):
                out.append(st.index)
        return out

    @staticmethod
    def _pours_again_unknown(plan: Plan, subtask: SubTask) -> bool:
        """With no held object known: does the next pour come before a put-down?"""
        for later in plan.subtasks:
            if later.index <= subtask.index:
                continue
            text = later.description.lower()
            if re.search(r"\bpour(s|ing)?\b", text):
                return True
            if re.search(r"\b(place|put|return|set|pick|pick_up|grasp)\b", text):
                return False
        return False

    def _keep_some_for_later(self, plan: Plan, subtask: SubTask, call: SkillCall) -> str:
        """
        Pours that belong together: the user's rule, "the first time 60, the
        second 90". The last at POUR_LAST_DEG, the ones before it lower,
        whatever the model chose, for

          * a container that pours more than once (the beaker into A, then B),
            whether or not it is put down in between: POUR_KEEP_SOME_DEG, and
          * a container that is poured into more than once (A, then B, into
            C): POUR_FIRST_INTO_SHARED_DEG (65; "step 29 should also be 60",
            then 65 after the fizz estimate).

        2026-10-08 the rule was "pours again before it is put down"; on
        2026-10-15 the planner wrote pick, pour A, place, pick, pour B, and the
        beaker's first pour ran at 80. A lone pour is left to the model. Says
        what it changed, or returns ''.
        """
        if call.skill != "pour":
            return ""
        source = str(self.held_object or "")
        target = str(call.params.get("target_container") or "")
        pours = self._pours_from(plan, source) if source else []
        if source and subtask.index not in pours:
            pours = sorted(set(pours) | {subtask.index})
        fills = self._pours_into(plan, target) if target else []
        if target and subtask.index not in fills:
            fills = sorted(set(fills) | {subtask.index})
        pours_later = [i for i in pours if i > subtask.index]
        fills_later = [i for i in fills if i > subtask.index]
        source_name = source or "the container"
        if pours_later:
            want = POUR_KEEP_SOME_DEG
            why = (f"{source_name} pours again at sub-task {pours_later[0]}, "
                   f"so this pour must not empty it")
        elif fills_later:
            want = POUR_FIRST_INTO_SHARED_DEG
            why = (f"{target} is poured into again at sub-task {fills_later[0]}: "
                   f"the first pour into it goes at {POUR_FIRST_INTO_SHARED_DEG:g}")
        elif len(pours) >= 2:
            want = POUR_LAST_DEG
            why = (f"the last of {source_name}'s {len(pours)} pours "
                   f"(sub-tasks {pours}) empties it")
        elif len(fills) >= 2:
            want = POUR_LAST_DEG
            why = (f"the last of the {len(fills)} pours into {target} "
                   f"(sub-tasks {fills}) empties {source_name}")
        elif not source and self._pours_again_unknown(plan, subtask):
            want = POUR_KEEP_SOME_DEG
            why = f"{source_name} pours again, so this pour must not empty it"
        else:
            return ""
        try:
            angle = float(call.params.get("pour_angle", 90.0))
        except (TypeError, ValueError):
            angle = 90.0
        if abs(angle - want) < 0.5:
            return ""
        call.params["pour_angle"] = want
        note = f"pour_angle {angle:g} -> {want:g}: {why}"
        self._say(f"   [adjusted] {note}")
        return note

    def _apply_effect(self, call: SkillCall, success: bool, result=None) -> None:
        """Update what we believe the gripper holds, from the call's declared effect."""
        if not success:
            return
        if call.skill == "pick_up":
            self.held_object = call.params.get("object_name")
            offset = (result or {}).get("suggested_tool_offset")
            self.held_tool_offset = (
                [float(v) for v in offset] if offset is not None else None
            )
        elif call.skill == "pick_pipette":
            # 2026-10-21: missing, so after pick_pipette + dispense the loop
            # believed the jaws held "something unidentified" and refused to
            # put the pipette back.
            self.held_object = (call.params.get("object_name")
                                or (result or {}).get("grasped_object") or "pipette")
            self.held_tool_offset = None
        elif call.skill in ("place", "open_gripper"):
            self.held_object = None
            self.held_tool_offset = None

    def _restore(self, resume: dict, start: int) -> None:
        """
        Replay the bookkeeping of an earlier run's steps before ``start``,
        without moving: the executor's pick sites and held tool, and this
        loop's held object and history.
        """
        replayed = 0
        carried = []
        # A record that was itself a resume carries the steps before it.
        for st in list(resume.get("resumed_steps") or []) + list(resume.get("steps") or []):
            if not st.get("success") or int(st.get("subtask_index") or 0) >= start:
                continue
            carried.append(st)
            skill = str(st.get("skill") or "")
            params = dict(st.get("params") or {})
            result = st.get("result") or {}
            names = getattr(self.skills, "_bench_names", None)
            if callable(names):
                params = names(params)
            for hook in ("_remember_pick_site", "_track_held"):
                fn = getattr(self.skills, hook, None)
                if callable(fn):
                    fn(skill, params, result)
            remember = getattr(self.vision, "remember_position", None)
            if callable(remember):
                # Where containers were last seen, to break label-vote ties.
                if skill == "pour" and result.get("lip_xy"):
                    remember(params.get("target_container"), result["lip_xy"])
                elif skill == "place" and result.get("place_position"):
                    remember(self.held_object, result["place_position"])
            track = getattr(self.vision, "track", None)
            if callable(track):
                # Where the arm set each tool down, as the live run tracked
                # it: a resume at "pick up the spoon" looks there first.
                if skill in ("pick_up", "pick_pipette"):
                    track(params.get("object_name") or result.get("grasped_object"), None)
                elif skill == "place" and self.held_object and result.get("place_position"):
                    track(self.held_object, result["place_position"])
            call = SkillCall(skill=skill, params=params,
                             subtask_index=int(st.get("subtask_index") or 0),
                             subtask=str(st.get("subtask") or ""))
            self.history.append(StepOutcome(call, True, "done in the earlier run"))
            self._apply_effect(call, True, result)
            replayed += 1
        self._resumed_steps = carried
        sites = sorted(getattr(self.skills, "pick_sites", {}) or {})
        self._say(f"[resume] restored {replayed} earlier steps: holding "
                  f"{self.held_object or 'nothing'}; pick sites known for "
                  f"{', '.join(sites) or 'nothing'}")

    def _held_description(self) -> Optional[str]:
        """
        What the gripper holds, with the arm's own reading folded in.

        The name is bookkeeping and can be wrong -- a dropped tool leaves it
        stale. The jaw width is measured. When the two disagree, say so: that
        disagreement is exactly what a replanner needs to see.
        """
        name = self.held_object
        if self.robot is None or self.dry_run:
            return self._with_offset(name)
        try:
            width = float(self.robot.get_gripper_width())
        except Exception:
            return self._with_offset(name)
        holding = 0.001 < width < 0.075
        if holding and name:
            return self._with_offset(f"{name} (jaws at {width * 1000:.0f} mm)")
        if holding:
            return f"something unidentified (jaws at {width * 1000:.0f} mm)"
        if name:
            return (f"nothing -- the jaws read {width * 1000:.0f} mm, so the {name} it "
                    f"was holding has been dropped or was never grasped")
        return None

    def _with_offset(self, description: Optional[str]) -> Optional[str]:
        """Append the measured tool offset, so the model can pass it on verbatim."""
        if description and self.dry_run:
            # A dry run never grasps, so nothing is measured. gpt-6-astra
            # refused the scoop over the missing measurement on 2026-10-20
            # and replanned into multi-skill sub-tasks; on the robot the
            # pick_up reports it.
            return (f"{description}. DRY RUN: nothing was grasped, so no tool_offset "
                    f"was measured. Leave tool_offset out; on the robot the pick_up "
                    f"supplies it")
        if not description or self.held_tool_offset is None:
            return description
        x, y, z = self.held_tool_offset
        return (
            f"{description}. Its working end was measured at "
            f"tool_offset = [{x:.4f}, {y:.4f}, {z:.4f}] metres from the grasp point, "
            f"in the tool frame. Pass this verbatim to any skill that takes "
            f"tool_offset. Do not use it as a tool_length: for the stirrer that "
            f"measurement is far too short (the rod is hidden in its holder at the "
            f"pick), so leave tool_length out and the CAD length is used. The z "
            f"is a lower bound -- the cage looks down, so the underside of a bowl is "
            f"occluded and the cloud stops at its rim"
        )

    def _frames(self) -> List[np.ndarray]:
        """Camera frames in BGR, which is what the verifier's detectors expect."""
        frames = self.vision.capture_scene() or []
        if getattr(self.vision, "frame_color_order", "bgr") == "rgb":
            import cv2
            frames = [cv2.cvtColor(np.asarray(f), cv2.COLOR_RGB2BGR) for f in frames]
        return list(frames)

    def _verify(self, plan: Plan, before: List[np.ndarray]) -> dict:
        if self._verifier is None:
            from robochem.verification.chemistry_verifier import ChemistryVerifier
            self._verifier = ChemistryVerifier()
        after = self._frames()
        expected = plan.expected_observation or plan.goal
        try:
            return self._verifier.verify_chemistry_outcome(expected, after, before)
        except Exception as exc:
            return {
                "success": False,
                "verification_type": "error",
                "details": f"verification could not run: {exc}",
            }

    # -------------------------------------------------------------- endings
    def _blocked(self, record, stage, reason, goal, started,
                 *, replans=0, steps=None) -> TaskOutcome:
        """A stage that could not run at all, named explicitly."""
        record.setdefault("events", []).append({"blocked_at": stage, "reason": reason})
        self._say(f"[blocked] {stage}: {reason}")
        return self._finish(record, False, "blocked", goal,
                            f"pipeline blocked at {stage}: {reason}",
                            replans, steps or [], started)

    def _finish(self, record, success, outcome, goal, reason,
                replans, steps, started) -> TaskOutcome:
        record["outcome"] = outcome
        record["success"] = success
        record["reason"] = reason
        record["replans"] = replans
        record["seconds"] = round(time.time() - started, 1)
        record["steps"] = [s.as_dict() for s in steps]
        if steps and self.snapshot is not None:
            record["final_photos"] = self._final_photos(steps)
        path = self._write_log(record)
        self._say(f"\n[{outcome}] {reason}")
        if path:
            self._say(f"[log] {path}")
        return TaskOutcome(success, outcome, goal, reason, replans, list(steps),
                           record, path)

    def _final_photos(self, steps) -> List[str]:
        """
        One photo per camera of the bench once the run is over, as
        s<NN>_final_cam<k>.jpg after the last sub-task. Photos were only taken
        after pours, so the jellyfish run, which ends with dispense and putting
        the pipette back, had no picture of its result (2026-11-05). The arm
        goes home first, out of the cameras' view, but only if the last step
        succeeded: after a failure it may be stuck, and is left where it is.
        """
        last = steps[-1]
        if last.success:
            try:
                self.skills.go_home()
            except Exception as exc:
                self._say(f"   [photos] could not home before the final photo: {exc}")
        try:
            paths = [str(p) for p in (self.snapshot(
                SimpleNamespace(index=last.subtask_index + 1),
                SimpleNamespace(skill="final")) or [])]
            self._say(f"   [photos] {len(paths)} of the bench at the end of the run")
            return paths
        except Exception as exc:
            self._say(f"   [photos] no final photo: {type(exc).__name__}: {exc}")
            return []

    def _write_log(self, record: dict) -> Optional[str]:
        if not self.log_dir:
            return None
        try:
            out = Path(self.log_dir)
            out.mkdir(parents=True, exist_ok=True)
            path = out / f"agent_run_{time.strftime('%Y%m%d_%H%M%S')}.json"
            path.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
            return str(path)
        except OSError as exc:
            self._say(f"[log] could not write the trial record: {exc}")
            return None


def _plan_from_record(record: dict) -> Plan:
    """The last plan of a run record, rebuilt."""
    p = (record.get("plans") or [{}])[-1]
    workarounds = []
    for w in p.get("capability_workarounds") or []:
        try:
            workarounds.append(CapabilityWorkaround(**w))
        except TypeError:
            pass
    return Plan(
        goal=str(p.get("goal") or record.get("goal") or ""),
        subtasks=[SubTask(**s) for s in p.get("subtasks") or []],
        observation_target=str(p.get("observation_target") or ""),
        expected_observation=str(p.get("expected_observation") or ""),
        capability_workarounds=workarounds,
        feasible=bool(p.get("feasible", True)),
        infeasible_reason=str(p.get("infeasible_reason") or ""),
        diagnosis=str(p.get("diagnosis") or ""),
        is_correction=bool(p.get("is_correction", False)),
    )


def _failed_step(record: dict) -> int:
    """The sub-task a run record stopped at: its failed step, else the next one."""
    steps = record.get("steps") or []
    for st in steps:
        if not st.get("success"):
            return int(st.get("subtask_index") or 1)
    done = [int(st.get("subtask_index") or 0) for st in steps]
    return (max(done) + 1) if done else 1


def _provenance() -> dict:
    """
    How motion was produced, recorded on every run.

    robomail_Aliyah's definition of done says "no hand-scripted or
    fixed-trajectory motion code anywhere; all motion comes from the LLM Step
    Planner". That does not hold here and must not be quietly inherited: the
    model chooses the skill and its arguments, and the trajectory inside each
    skill is hand-written and grounded by SAM 3. That is a deliberate trade --
    real manipulation for a weaker autonomy claim -- and it belongs in the log
    so the paper's claim matches the code that ran. The same wording is in
    :func:`robochem.integration.plato_bridge.executor_provenance`.
    """
    return {
        "orchestrator": "robochem.orchestrator.agent_orchestrator.AgentOrchestrator",
        "is_fake": False,
        "motion_source": "robochem parameterised skills (hand-written, SAM 3 grounded)",
        "llm_authors_trajectory": False,
        "llm_authors_skill_and_arguments": True,
        "caveat": (
            "The 'no hand-scripted motion code' criterion in "
            "robomail_Aliyah/docs/progress.md does not hold under this "
            "orchestrator. The LLM selects the skill and its arguments; the "
            "trajectory inside each skill is written by hand."
        ),
    }


def _jsonable(value):
    """Strip numpy and point clouds out of a skill result before it is logged."""
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items() if k != "points"}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value][:32]
    if isinstance(value, np.ndarray):
        return value.tolist() if value.size <= 32 else f"<ndarray {value.shape}>"
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value

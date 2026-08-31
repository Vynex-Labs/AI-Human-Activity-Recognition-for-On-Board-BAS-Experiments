"""Experiment model: loads config/experiment.yaml and validates the procedure.

This is the *single* place that interprets the experiment definition.
The dataset generator, HAR trainer, FSM, and tests all consume this model —
no experiment logic is hard-coded elsewhere (MASTER_PROMPT.md §16).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class ExperimentError(RuntimeError):
    """Raised when the experiment definition is inconsistent."""


@dataclass(frozen=True)
class ObjectDef:
    id: str
    cls: str
    description: str = ""


@dataclass(frozen=True)
class ActionDef:
    name: str
    step: int | None          # None = off-procedure vocabulary class
    description: str = ""

    @property
    def is_step(self) -> bool:
        return self.step is not None


@dataclass(frozen=True)
class StepDef:
    step: int
    action: str
    title: str
    voice_complete: str
    voice_next_hint: str | None
    min_duration_s: float
    max_duration_s: float


@dataclass
class Experiment:
    exp_id: str
    name: str
    description: str
    fps: int
    objects: list[ObjectDef]
    actions: list[ActionDef]
    steps: list[StepDef]
    unknown_label: str
    fsm: dict[str, Any]
    scenarios: list[dict[str, str]]
    speeds: list[float]
    raw: dict[str, Any] = field(repr=False, compare=False)

    # --- vocabulary -------------------------------------------------------
    @property
    def detection_classes(self) -> list[str]:
        seen: list[str] = []
        for o in self.objects:
            if o.cls not in seen:
                seen.append(o.cls)
        return seen

    @property
    def har_classes(self) -> list[str]:
        """Step actions (in step order) + off-procedure classes."""
        out = [s.action for s in self.steps]
        out += [a.name for a in self.actions if a.step is None]
        return out

    def action(self, name: str) -> ActionDef:
        for a in self.actions:
            if a.name == name:
                return a
        raise ExperimentError(f"unknown action '{name}'")

    def object_ids_of_class(self, cls: str) -> list[str]:
        return [o.id for o in self.objects if o.cls == cls]

    # --- procedure --------------------------------------------------------
    def step_by_number(self, n: int) -> StepDef:
        for s in self.steps:
            if s.step == n:
                return s
        raise ExperimentError(f"unknown step {n}")

    def step_by_action(self, action: str) -> StepDef | None:
        for s in self.steps:
            if s.action == action:
                return s
        return None

    @property
    def first_step(self) -> StepDef:
        return self.steps[0]

    @property
    def last_step(self) -> StepDef:
        return self.steps[-1]

    def next_step(self, n: int) -> StepDef | None:
        for s in self.steps:
            if s.step == n + 1:
                return s
        return None

    def prev_step(self, n: int) -> StepDef | None:
        for s in self.steps:
            if s.step == n - 1:
                return s
        return None

    def step_number_of(self, action: str) -> int | None:
        s = self.step_by_action(action)
        return s.step if s else None

    # --- scenario plan helpers (dataset generation + Phase 4 tests) -------
    def canonical_plan(self) -> list[str]:
        """Ordered list of step-action names for a correct sequence."""
        return [s.action for s in self.steps]


def _validate(exp: Experiment) -> None:
    if not exp.steps:
        raise ExperimentError("experiment defines no steps")
    # Step numbers strictly increasing 1..N
    for i, s in enumerate(exp.steps, start=1):
        if s.step != i:
            raise ExperimentError(f"steps must be numbered 1..N in order; found {s.step} at position {i}")
    # Every step action exists in the action vocabulary
    action_names = {a.name for a in exp.actions}
    for s in exp.steps:
        if s.action not in action_names:
            raise ExperimentError(f"step {s.step} references undefined action '{s.action}'")
        if s.max_duration_s <= s.min_duration_s:
            raise ExperimentError(f"step {s.step}: max_duration_s must exceed min_duration_s")
        if not s.voice_complete:
            raise ExperimentError(f"step {s.step} missing voice_complete")
    # Action-to-step mapping is unique
    seen: set[int] = set()
    for a in exp.actions:
        if a.step is not None:
            if a.step in seen:
                raise ExperimentError(f"step {a.step} mapped by multiple actions")
            seen.add(a.step)
    # Every step number has exactly one action
    if seen != {s.step for s in exp.steps}:
        raise ExperimentError("step/action mapping mismatch between 'actions' and 'steps'")
    # Off-procedure classes present
    if "standby" not in action_names or "irrelevant" not in action_names:
        raise ExperimentError("vocabulary must include 'standby' and 'irrelevant'")
    if exp.unknown_label in action_names:
        raise ExperimentError("'unknown' label must not be part of the training vocabulary")
    # Scenario & speed presence
    if not exp.scenarios:
        raise ExperimentError("no scenarios defined")
    if not exp.speeds or 1.0 not in [round(s, 6) for s in exp.speeds]:
        raise ExperimentError("speeds must be defined and include 1.0")


def load_experiment(path: str | Path) -> Experiment:
    """Load and validate the experiment definition."""
    path = Path(path)
    if not path.exists():
        raise ExperimentError(f"experiment definition not found: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ExperimentError(f"experiment file must be a mapping: {path}")

    meta = raw.get("experiment", {})
    objects = [
        ObjectDef(id=o["id"], cls=o["class"], description=o.get("description", ""))
        for o in raw.get("objects", [])
    ]
    actions = [
        ActionDef(name=a["name"], step=a.get("step"), description=a.get("description", ""))
        for a in raw.get("actions", [])
    ]
    steps = [
        StepDef(
            step=s["step"],
            action=s["action"],
            title=s.get("title", s["action"]),
            voice_complete=s["voice_complete"],
            voice_next_hint=s.get("voice_next_hint"),
            min_duration_s=float(s.get("min_duration_s", 1.0)),
            max_duration_s=float(s.get("max_duration_s", 30.0)),
        )
        for s in raw.get("steps", [])
    ]
    exp = Experiment(
        exp_id=meta.get("id", "UNKNOWN"),
        name=meta.get("name", "UNKNOWN"),
        description=meta.get("description", ""),
        fps=int(meta.get("fps", 30)),
        objects=objects,
        actions=actions,
        steps=steps,
        unknown_label=raw.get("unknown_label", "unknown"),
        fsm=raw.get("fsm", {}),
        scenarios=raw.get("scenarios", []),
        speeds=sorted(float(s) for s in raw.get("speeds", [1.0])),
        raw=raw,
    )
    _validate(exp)
    return exp

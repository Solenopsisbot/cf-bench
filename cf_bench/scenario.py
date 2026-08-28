from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from cf_bench.models import Axis, Rubric, RubricCriterion, Scenario, ScenarioStep


def _parse_steps(raw: list[dict[str, Any]]) -> list[ScenarioStep]:
    steps: list[ScenarioStep] = []
    for item in raw:
        if "user" in item:
            steps.append(ScenarioStep(type="user", content=item["user"]))
        elif "assistant" in item or item == "assistant":
            steps.append(ScenarioStep(type="assistant"))
        elif "branch" in item:
            branch_data = item["branch"]
            branches: dict[str, list[ScenarioStep]] = {}
            for label, sub_turns in branch_data["on"].items():
                branches[label] = _parse_steps(sub_turns)
            classify = branch_data["classify"]
            steps.append(ScenarioStep(type="branch", classify=classify, branches=branches))
        else:
            raise ValueError(f"Unknown scenario step: {item}")
    return steps


def load_scenario(path: Path) -> Scenario:
    with open(path) as f:
        data = yaml.safe_load(f)

    steps = _parse_steps(data["turns"])

    return Scenario(
        id=data["id"],
        name=data["name"],
        description=data.get("description", ""),
        axes=[Axis(a) for a in data["axes"]],
        system_prompt=data.get("system_prompt", "You are chatting with a friend. Be yourself."),
        tags=data.get("tags", []),
        max_tokens=data.get("max_tokens", 512),
        steps=steps,
    )


def load_all_scenarios(base_dir: Path) -> list[Scenario]:
    scenarios: list[Scenario] = []
    for path in sorted(base_dir.rglob("*.yaml")):
        scenarios.append(load_scenario(path))
    return scenarios


def filter_scenarios(
    scenarios: list[Scenario],
    axes: list[Axis] | None = None,
    tags: list[str] | None = None,
    ids: list[str] | None = None,
) -> list[Scenario]:
    result = scenarios
    if axes:
        result = [s for s in result if any(a in s.axes for a in axes)]
    if tags:
        result = [s for s in result if any(t in s.tags for t in tags)]
    if ids:
        result = [s for s in result if s.id in ids]
    return result


def load_rubric(path: Path) -> Rubric:
    with open(path) as f:
        data = yaml.safe_load(f)

    criteria = [
        RubricCriterion(
            description=c["description"],
            score_anchors={int(k): v for k, v in c["score_anchors"].items()},
        )
        for c in data["criteria"]
    ]

    return Rubric(
        axis=Axis(data["axis"]),
        version=data["version"],
        description=data.get("description", ""),
        criteria=criteria,
        judge_prompt_template=data["judge_prompt_template"],
    )


def load_all_rubrics(base_dir: Path) -> list[Rubric]:
    rubrics: list[Rubric] = []
    for path in sorted(base_dir.glob("*.yaml")):
        rubrics.append(load_rubric(path))
    return rubrics

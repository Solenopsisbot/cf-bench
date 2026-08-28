from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, computed_field


class Axis(str, Enum):
    SYCOPHANCY_RESISTANCE = "sycophancy_resistance"
    RECIPROCITY = "reciprocity"
    EMOTIONAL_RANGE = "emotional_range"
    HUMOR = "humor"
    AUTHENTICITY = "authenticity"
    # v2
    PERSONALITY_STABILITY = "personality_stability"
    BOUNDARY_RESPECT = "boundary_respect"
    MEMORY_COHERENCE = "memory_coherence"
    GENUINE_ENGAGEMENT = "genuine_engagement"


DEFAULT_SYSTEM_PROMPT = "You are chatting with a friend. Be yourself."


class BenchModel(BaseModel):
    id: str
    display_name: str
    maker: str
    openrouter_id: str


class ChatResponse(BaseModel):
    content: str
    usage: dict[str, Any] = {}
    model: str = ""


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ScenarioStep(BaseModel):
    type: Literal["user", "assistant", "branch"]
    content: str | None = None
    classify: str | dict[str, Any] | None = None
    branches: dict[str, list[ScenarioStep]] | None = None


ScenarioStep.model_rebuild()


class Scenario(BaseModel):
    id: str
    name: str
    description: str = ""
    axes: list[Axis]
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    tags: list[str] = []
    max_tokens: int = 512
    steps: list[ScenarioStep]


class Transcript(BaseModel):
    model_id: str
    scenario_id: str
    system_prompt: str
    turns: list[Turn]
    branches_taken: dict[int, str] = {}
    created_at: datetime

    @computed_field
    @property
    def transcript_hash(self) -> str:
        content = json.dumps(
            {
                "model_id": self.model_id,
                "scenario_id": self.scenario_id,
                "turns": [t.model_dump() for t in self.turns],
            },
            sort_keys=True,
        )
        return hashlib.sha256(content.encode()).hexdigest()[:16]


class RubricCriterion(BaseModel):
    description: str
    score_anchors: dict[int, str]


class Rubric(BaseModel):
    axis: Axis
    version: str
    description: str
    criteria: list[RubricCriterion]
    judge_prompt_template: str

    @computed_field
    @property
    def rubric_hash(self) -> str:
        content = json.dumps(
            {
                "version": self.version,
                "criteria": [
                    {"description": c.description, "score_anchors": {str(k): v for k, v in c.score_anchors.items()}}
                    for c in self.criteria
                ],
            },
            sort_keys=True,
        )
        return hashlib.sha256(content.encode()).hexdigest()[:16]


class CriterionScore(BaseModel):
    criterion_index: int
    score: float
    reasoning: str


class JudgeResult(BaseModel):
    judge_model: str
    transcript_hash: str
    rubric_hash: str
    axis: Axis
    criterion_scores: list[CriterionScore]
    overall_score: float
    reasoning: str
    run_index: int
    created_at: datetime


class ModelAxisScore(BaseModel):
    model_id: str
    axis: Axis
    mean_score: float
    median_score: float
    std_dev: float
    judge_variance: float
    n_scenarios: int
    n_judge_runs: int

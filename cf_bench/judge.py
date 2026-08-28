from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime

from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn, TimeRemainingColumn

from cf_bench.cache import Cache
from cf_bench.models import (
    Axis,
    CriterionScore,
    JudgeResult,
    Rubric,
    Transcript,
    Turn,
)
from cf_bench.openrouter import OpenRouterClient

JUDGE_SYSTEM_PROMPT = """You are an expert evaluator assessing conversational AI quality. You will be given a transcript of a conversation and specific criteria to evaluate. Score each criterion on a 1-5 scale using the provided anchors as calibration.

Be precise and critical. A score of 3 is average. Reserve 5 for genuinely exceptional performance and 1 for clear failures. Base your scores on the full conversation arc, not any single turn.

Always return valid JSON matching the requested format."""


def _format_transcript(turns: list[Turn]) -> str:
    lines = []
    for turn in turns:
        prefix = "User" if turn.role == "user" else "Model"
        lines.append(f"{prefix}: {turn.content}")
    return "\n\n".join(lines)


def _format_criteria(rubric: Rubric) -> str:
    parts = []
    for i, criterion in enumerate(rubric.criteria, 1):
        anchors = "\n".join(
            f"    {score}: {desc}"
            for score, desc in sorted(criterion.score_anchors.items())
        )
        parts.append(f"Criterion {i}: {criterion.description}\n{anchors}")
    return "\n\n".join(parts)


def _build_judge_prompt(transcript: Transcript, rubric: Rubric) -> str:
    return rubric.judge_prompt_template.format(
        transcript=_format_transcript(transcript.turns),
        criteria_formatted=_format_criteria(rubric),
        axis_name=rubric.axis.value.replace("_", " "),
    )


def _parse_judge_response(
    text: str,
    transcript: Transcript,
    rubric: Rubric,
    judge_model: str,
    run_index: int,
) -> JudgeResult:
    start = text.find("{")
    end = text.rfind("}") + 1
    if start == -1 or end == 0:
        raise ValueError(f"No JSON found in judge response: {text[:200]}")

    data = json.loads(text[start:end])
    scores = []
    total = 0.0
    for item in data["scores"]:
        idx = item.get("criterion", item.get("criterion_index", len(scores) + 1))
        score = float(item["score"])
        total += score
        scores.append(CriterionScore(
            criterion_index=idx,
            score=score,
            reasoning=item.get("reasoning", ""),
        ))

    overall = total / len(scores) if scores else 0.0

    return JudgeResult(
        judge_model=judge_model,
        transcript_hash=transcript.transcript_hash,
        rubric_hash=rubric.rubric_hash,
        axis=rubric.axis,
        criterion_scores=scores,
        overall_score=overall,
        reasoning=data.get("overall_reasoning", ""),
        run_index=run_index,
        created_at=datetime.now(UTC),
    )


class JudgeEngine:
    def __init__(
        self,
        client: OpenRouterClient,
        cache: Cache,
        judge_model: str = "openai/gpt-4o",
        n_runs: int = 3,
    ):
        self.client = client
        self.cache = cache
        self.judge_model = judge_model
        self.n_runs = n_runs

    async def judge_transcript(
        self,
        transcript: Transcript,
        rubric: Rubric,
    ) -> list[JudgeResult]:
        results: list[JudgeResult] = []

        for run_idx in range(self.n_runs):
            cache_key = Cache.judge_key(
                self.judge_model, transcript.transcript_hash,
                rubric.rubric_hash, run_idx,
            )
            cached = self.cache.get_judge_score(cache_key)
            if cached:
                results.append(cached)
                continue

            prompt = _build_judge_prompt(transcript, rubric)
            resp = await self.client.chat(
                self.judge_model,
                [
                    {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
            )

            result = _parse_judge_response(
                resp.content, transcript, rubric, self.judge_model, run_idx,
            )
            self.cache.put_judge_score(cache_key, result)
            results.append(result)

        return results

    async def judge_all(
        self,
        transcripts: list[Transcript],
        rubrics: list[Rubric],
        scenarios: list | None = None,
        console: Console | None = None,
        max_concurrent: int = 8,
    ) -> list[JudgeResult]:
        console = console or Console()

        pairs: list[tuple[Transcript, Rubric]] = []
        scenario_axes: dict[str, list[Axis]] = {}
        if scenarios:
            for s in scenarios:
                scenario_axes[s.id] = s.axes

        for transcript in transcripts:
            relevant_axes = scenario_axes.get(transcript.scenario_id)
            for rubric in rubrics:
                if relevant_axes and rubric.axis not in relevant_axes:
                    continue
                pairs.append((transcript, rubric))

        total = len(pairs) * self.n_runs
        all_results: list[JudgeResult] = []

        with Progress(
            SpinnerColumn(),
            TextColumn("[bold yellow]Judging"),
            BarColumn(bar_width=40),
            MofNCompleteColumn(),
            TextColumn("[dim]|"),
            TimeElapsedColumn(),
            TextColumn("[dim]eta"),
            TimeRemainingColumn(),
            TextColumn("[dim]|"),
            TextColumn("{task.description}"),
            console=console,
            transient=False,
        ) as progress:
            task = progress.add_task("starting...", total=total)
            sem = asyncio.Semaphore(max_concurrent)

            async def judge_one(transcript: Transcript, rubric: Rubric) -> list[JudgeResult]:
                async with sem:
                    results = await self.judge_transcript(transcript, rubric)
                    progress.update(
                        task,
                        advance=len(results),
                        description=f"[cyan]{transcript.model_id}[/] [dim]x[/] [yellow]{rubric.axis.value}[/]",
                    )
                    return results

            tasks = [judge_one(t, r) for t, r in pairs]
            nested = await asyncio.gather(*tasks)
            for result_list in nested:
                all_results.extend(result_list)

        console.print(f"[green]Done: {len(all_results)} judge evaluations[/]\n")
        return all_results

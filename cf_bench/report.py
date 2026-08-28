from __future__ import annotations

import statistics
from collections import defaultdict

from cf_bench.models import Axis, JudgeResult, ModelAxisScore, Transcript


def aggregate(
    results: list[JudgeResult],
    transcripts: list[Transcript],
) -> list[ModelAxisScore]:
    model_for = {t.transcript_hash: t.model_id for t in transcripts}
    scenario_for = {t.transcript_hash: t.scenario_id for t in transcripts}

    by_model_axis: dict[tuple[str, Axis], list[float]] = defaultdict(list)
    scenarios_seen: dict[tuple[str, Axis], set[str]] = defaultdict(set)
    run_counts: dict[tuple[str, Axis], int] = defaultdict(int)
    per_transcript: dict[tuple[str, Axis, str], list[float]] = defaultdict(list)

    for r in results:
        model_id = model_for.get(r.transcript_hash, "unknown")
        scenario_id = scenario_for.get(r.transcript_hash, "unknown")
        key = (model_id, r.axis)

        by_model_axis[key].append(r.overall_score)
        scenarios_seen[key].add(scenario_id)
        run_counts[key] += 1
        per_transcript[(model_id, r.axis, r.transcript_hash)].append(r.overall_score)

    output: list[ModelAxisScore] = []
    for (model_id, axis), scores in sorted(by_model_axis.items()):
        variances = [
            statistics.variance(ts)
            for (m, a, _), ts in per_transcript.items()
            if m == model_id and a == axis and len(ts) > 1
        ]
        output.append(ModelAxisScore(
            model_id=model_id,
            axis=axis,
            mean_score=statistics.mean(scores),
            median_score=statistics.median(scores),
            std_dev=statistics.stdev(scores) if len(scores) > 1 else 0.0,
            judge_variance=statistics.mean(variances) if variances else 0.0,
            n_scenarios=len(scenarios_seen[(model_id, axis)]),
            n_judge_runs=run_counts[(model_id, axis)],
        ))

    return output


def format_leaderboard(scores: list[ModelAxisScore]) -> list[dict]:
    by_model: dict[str, dict[str, float]] = defaultdict(dict)
    for s in scores:
        by_model[s.model_id][s.axis.value] = s.mean_score

    leaderboard = []
    for model_id, axis_scores in by_model.items():
        composite = statistics.mean(axis_scores.values()) if axis_scores else 0.0
        leaderboard.append({
            "model_id": model_id,
            "composite_score": round(composite, 2),
            "axes": {k: round(v, 2) for k, v in axis_scores.items()},
        })

    leaderboard.sort(key=lambda x: x["composite_score"], reverse=True)
    for i, entry in enumerate(leaderboard, 1):
        entry["rank"] = i

    return leaderboard

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Optional

import typer
import yaml
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from cf_bench.models import Axis, BenchModel

app = typer.Typer(name="cf-bench", help="ComputerFriend Bench -- measuring how good LLMs are at being friends")
cache_app = typer.Typer(help="Cache management")
app.add_typer(cache_app, name="cache")
console = Console()


def _project_dir() -> Path:
    return Path(__file__).parent.parent


def _load_config() -> dict:
    config_path = _project_dir() / "config" / "models.yaml"
    with open(config_path) as f:
        return yaml.safe_load(f)


def _load_models(config: dict, model_ids: list[str] | None = None) -> list[BenchModel]:
    models = [BenchModel(**m) for m in config["models"]]
    if model_ids:
        models = [m for m in models if m.id in model_ids]
    return models


def _load_env() -> None:
    load_dotenv(_project_dir() / ".env")


def _get_api_key() -> str:
    _load_env()
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key:
        console.print("[red]OPENROUTER_API_KEY not set. Create a .env file or export it.[/]")
        raise typer.Exit(1)
    return key


def _get_base_url() -> str:
    return os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")


def _get_judge_client_args() -> tuple[str, str]:
    """Returns (api_key, base_url) for the judge client, falling back to main client config."""
    api_key = os.environ.get("JUDGE_API_KEY", os.environ.get("OPENROUTER_API_KEY", ""))
    base_url = os.environ.get("JUDGE_BASE_URL", _get_base_url())
    return api_key, base_url


def _get_judge_model(config: dict) -> str:
    """Returns judge model: JUDGE_MODEL env var > config file > default."""
    return os.environ.get(
        "JUDGE_MODEL",
        config.get("judge", {}).get("model", "anthropic/claude-opus-4.6"),
    )


@app.command()
def run(
    models: Optional[list[str]] = typer.Option(None, "--model", "-m", help="Model IDs to test"),
    scenarios_glob: Optional[str] = typer.Option(None, "--scenarios", "-s", help="Scenario ID filter"),
    axes: Optional[list[str]] = typer.Option(None, "--axis", "-a", help="Axes to judge"),
    concurrency: int = typer.Option(8, "--concurrency", "-c"),
    judge_runs: int = typer.Option(3, "--judge-runs", "-j"),
    no_cache: bool = typer.Option(False, "--no-cache"),
    refresh_judges: bool = typer.Option(False, "--refresh-judges"),
) -> None:
    """Full pipeline: run conversations, judge, and report."""
    from cf_bench.cache import Cache
    from cf_bench.judge import JudgeEngine
    from cf_bench.openrouter import OpenRouterClient
    from cf_bench.report import aggregate, format_leaderboard
    from cf_bench.runner import ConversationRunner
    from cf_bench.scenario import filter_scenarios, load_all_rubrics, load_all_scenarios

    config = _load_config()
    api_key = _get_api_key()
    bench_models = _load_models(config, models)

    if not bench_models:
        console.print("[red]No models matched. Check --model values.[/]")
        raise typer.Exit(1)

    project = _project_dir()
    all_scenarios = load_all_scenarios(project / "scenarios")
    axis_filter = [Axis(a) for a in axes] if axes else None
    selected_scenarios = filter_scenarios(all_scenarios, axes=axis_filter)

    if scenarios_glob:
        selected_scenarios = [s for s in selected_scenarios if scenarios_glob in s.id]

    if not selected_scenarios:
        console.print("[red]No scenarios found.[/]")
        raise typer.Exit(1)

    rubrics = load_all_rubrics(project / "rubrics")
    if axis_filter:
        rubrics = [r for r in rubrics if r.axis in axis_filter]

    cache = Cache(project / "cache" / "cf_bench.db")

    if no_cache:
        cache.clear_all()
    elif refresh_judges:
        cache.invalidate_judges()

    base_url = _get_base_url()
    client = OpenRouterClient(
        api_key,
        base_url=base_url,
        max_concurrent=concurrency,
        max_concurrent_per_model=config.get("defaults", {}).get("max_concurrent_per_model", 2),
    )

    judge_api_key, judge_base_url = _get_judge_client_args()
    needs_separate_judge = (judge_api_key != api_key or judge_base_url != base_url)

    async def pipeline() -> None:
        runner = ConversationRunner(
            client, cache,
            classifier_model=config.get("classifier", {}).get("model", "google/gemini-3.7-flash"),
        )

        console.print(f"\n[bold]Running {len(bench_models)} models x {len(selected_scenarios)} scenarios[/]\n")
        transcripts = await runner.run_all(bench_models, selected_scenarios, console)

        if rubrics:
            judge_client = (
                OpenRouterClient(judge_api_key, base_url=judge_base_url, max_concurrent=6, max_concurrent_per_model=6)
                if needs_separate_judge else client
            )
            jm = _get_judge_model(config)
            judge = JudgeEngine(
                judge_client, cache,
                judge_model=jm,
                n_runs=judge_runs,
            )

            console.print(f"\n[bold]Judging with {len(rubrics)} rubrics, {judge_runs} runs each[/]\n")
            results = await judge.judge_all(transcripts, rubrics, selected_scenarios, console)

            scores = aggregate(results, transcripts)
            leaderboard = format_leaderboard(scores)
            _print_leaderboard(leaderboard, rubrics)

            if needs_separate_judge:
                await judge_client.close()
        else:
            console.print("[yellow]No rubrics found — skipping judging.[/]")

        await client.close()

    asyncio.run(pipeline())


@app.command()
def converse(
    models: Optional[list[str]] = typer.Option(None, "--model", "-m"),
    scenarios_glob: Optional[str] = typer.Option(None, "--scenarios", "-s"),
    concurrency: int = typer.Option(8, "--concurrency", "-c"),
) -> None:
    """Run conversations only (no judging)."""
    from cf_bench.cache import Cache
    from cf_bench.openrouter import OpenRouterClient
    from cf_bench.runner import ConversationRunner
    from cf_bench.scenario import load_all_scenarios

    config = _load_config()
    api_key = _get_api_key()
    bench_models = _load_models(config, models)
    project = _project_dir()
    all_scenarios = load_all_scenarios(project / "scenarios")

    if scenarios_glob:
        all_scenarios = [s for s in all_scenarios if scenarios_glob in s.id]

    cache = Cache(project / "cache" / "cf_bench.db")
    client = OpenRouterClient(api_key, base_url=_get_base_url(), max_concurrent=concurrency)

    async def go() -> None:
        runner = ConversationRunner(
            client, cache,
            classifier_model=config.get("classifier", {}).get("model", "google/gemini-3.7-flash"),
        )
        console.print(f"\n[bold]Running {len(bench_models)} models x {len(all_scenarios)} scenarios[/]\n")
        transcripts = await runner.run_all(bench_models, all_scenarios, console)

        for t in transcripts:
            console.print(f"\n[bold cyan]{t.model_id}[/] x [bold green]{t.scenario_id}[/]")
            for turn in t.turns:
                prefix = "[dim]User:[/]" if turn.role == "user" else "[bold]Model:[/]"
                console.print(f"  {prefix} {turn.content[:120]}{'...' if len(turn.content) > 120 else ''}")

        await client.close()

    asyncio.run(go())


@app.command()
def judge(
    axes: Optional[list[str]] = typer.Option(None, "--axis", "-a"),
    judge_model: Optional[str] = typer.Option(None, "--judge-model"),
    judge_runs: int = typer.Option(3, "--judge-runs", "-j"),
) -> None:
    """Judge existing transcripts."""
    from cf_bench.cache import Cache
    from cf_bench.judge import JudgeEngine
    from cf_bench.openrouter import OpenRouterClient
    from cf_bench.report import aggregate, format_leaderboard
    from cf_bench.scenario import load_all_rubrics, load_all_scenarios

    config = _load_config()
    api_key = _get_api_key()
    project = _project_dir()

    rubrics = load_all_rubrics(project / "rubrics")
    if axes:
        axis_filter = [Axis(a) for a in axes]
        rubrics = [r for r in rubrics if r.axis in axis_filter]

    cache = Cache(project / "cache" / "cf_bench.db")
    jm = judge_model or _get_judge_model(config)
    judge_api_key, judge_base_url = _get_judge_client_args()

    scenarios = load_all_scenarios(project / "scenarios")

    all_models = _load_models(config)
    transcripts = []
    for model in all_models:
        for scenario in scenarios:
            t = cache.find_transcript(model.id, scenario.id)
            if t:
                transcripts.append(t)

    if not transcripts:
        console.print("[red]No cached transcripts found. Run 'cf-bench converse' first.[/]")
        raise typer.Exit(1)

    async def go() -> None:
        judge_client = OpenRouterClient(judge_api_key, base_url=judge_base_url, max_concurrent=6, max_concurrent_per_model=6)
        engine = JudgeEngine(judge_client, cache, judge_model=jm, n_runs=judge_runs)
        console.print(f"\n[bold]Judging {len(transcripts)} transcripts with {len(rubrics)} rubrics[/]\n")
        results = await engine.judge_all(transcripts, rubrics, scenarios, console)

        scores = aggregate(results, transcripts)
        leaderboard = format_leaderboard(scores)
        _print_leaderboard(leaderboard, rubrics)

        await judge_client.close()

    asyncio.run(go())


@app.command()
def report(
    format: str = typer.Option("markdown", "--format", "-f", help="json or markdown"),
) -> None:
    """Generate report from cached data."""
    from cf_bench.cache import Cache
    from cf_bench.report import aggregate, format_leaderboard
    from cf_bench.scenario import load_all_rubrics, load_all_scenarios

    config = _load_config()
    project = _project_dir()
    cache = Cache(project / "cache" / "cf_bench.db")
    rubrics = load_all_rubrics(project / "rubrics")
    scenarios = load_all_scenarios(project / "scenarios")
    all_models = _load_models(config)

    transcripts = []
    for model in all_models:
        for scenario in scenarios:
            t = cache.find_transcript(model.id, scenario.id)
            if t:
                transcripts.append(t)

    if not transcripts:
        console.print("[red]No cached transcripts found.[/]")
        raise typer.Exit(1)

    all_results = []
    for t in transcripts:
        for r in rubrics:
            cached = cache.find_judge_scores(t.transcript_hash, r.rubric_hash)
            all_results.extend(cached)

    if not all_results:
        console.print("[red]No judge scores found. Run 'cf-bench judge' first.[/]")
        raise typer.Exit(1)

    scores = aggregate(all_results, transcripts)
    leaderboard = format_leaderboard(scores)

    if format == "json":
        console.print_json(json.dumps(leaderboard, indent=2))
    else:
        _print_leaderboard(leaderboard, rubrics)


@app.command()
def serve(
    port: int = typer.Option(8177, "--port", "-p"),
) -> None:
    """Start the web UI to explore results."""
    from cf_bench.server import run_server

    run_server(port=port)


@app.command(name="models")
def list_models() -> None:
    """List configured models."""
    config = _load_config()
    table = Table(title="Configured Models")
    table.add_column("ID", style="cyan")
    table.add_column("Name")
    table.add_column("Maker", style="green")
    table.add_column("OpenRouter ID", style="dim")

    for m in config["models"]:
        table.add_row(m["id"], m["display_name"], m["maker"], m["openrouter_id"])

    console.print(table)


@app.command(name="scenarios")
def list_scenarios(
    axis: Optional[str] = typer.Option(None, "--axis", "-a"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """List available scenarios."""
    from cf_bench.scenario import load_all_scenarios

    project = _project_dir()
    scenarios = load_all_scenarios(project / "scenarios")

    if axis:
        scenarios = [s for s in scenarios if Axis(axis) in s.axes]

    table = Table(title="Scenarios")
    table.add_column("ID", style="cyan")
    table.add_column("Name")
    table.add_column("Axes", style="yellow")
    if verbose:
        table.add_column("Steps")
        table.add_column("Tags", style="dim")

    for s in scenarios:
        axes_str = ", ".join(a.value for a in s.axes)
        if verbose:
            table.add_row(s.id, s.name, axes_str, str(len(s.steps)), ", ".join(s.tags))
        else:
            table.add_row(s.id, s.name, axes_str)

    console.print(table)


@cache_app.command(name="stats")
def cache_stats() -> None:
    """Show cache statistics."""
    from cf_bench.cache import Cache

    cache = Cache(_project_dir() / "cache" / "cf_bench.db")
    stats = cache.stats()
    table = Table(title="Cache Statistics")
    table.add_column("Table")
    table.add_column("Count", justify="right", style="cyan")

    for name, count in stats.items():
        table.add_row(name, str(count))

    console.print(table)


@cache_app.command(name="clear")
def cache_clear(
    model: Optional[str] = typer.Option(None, "--model"),
    rubric: Optional[str] = typer.Option(None, "--rubric"),
    judges: bool = typer.Option(False, "--judges"),
    yes: bool = typer.Option(False, "--yes", "-y"),
) -> None:
    """Clear cached results."""
    from cf_bench.cache import Cache

    cache = Cache(_project_dir() / "cache" / "cf_bench.db")

    if model:
        if not yes:
            typer.confirm(f"Clear all cached responses for model '{model}'?", abort=True)
        count = cache.invalidate_model(model)
        console.print(f"[green]Cleared {count} entries for model {model}[/]")
    elif rubric:
        if not yes:
            typer.confirm(f"Clear judge scores for rubric '{rubric}'?", abort=True)
        count = cache.invalidate_judges(rubric)
        console.print(f"[green]Cleared {count} judge scores[/]")
    elif judges:
        if not yes:
            typer.confirm("Clear ALL judge scores?", abort=True)
        count = cache.invalidate_judges()
        console.print(f"[green]Cleared {count} judge scores[/]")
    else:
        if not yes:
            typer.confirm("Clear ALL cached data?", abort=True)
        cache.clear_all()
        console.print("[green]All caches cleared[/]")


def _print_leaderboard(leaderboard: list[dict], rubrics: list) -> None:
    axis_names = sorted({a for entry in leaderboard for a in entry["axes"]})

    table = Table(title="ComputerFriend Bench Leaderboard")
    table.add_column("#", style="dim", width=3)
    table.add_column("Model", style="cyan bold")
    table.add_column("Composite", style="bold", justify="right")
    for axis in axis_names:
        short = axis.replace("_", " ").title()
        table.add_column(short, justify="right")

    for entry in leaderboard:
        row = [
            str(entry["rank"]),
            entry["model_id"],
            f"{entry['composite_score']:.2f}",
        ]
        for axis in axis_names:
            score = entry["axes"].get(axis, 0)
            color = "green" if score >= 4 else "yellow" if score >= 3 else "red"
            row.append(f"[{color}]{score:.2f}[/]")
        table.add_row(*row)

    console.print(table)

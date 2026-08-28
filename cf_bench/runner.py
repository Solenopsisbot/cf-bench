from __future__ import annotations

import asyncio
from datetime import UTC, datetime

from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn, TimeRemainingColumn

from cf_bench.cache import Cache
from cf_bench.classifier import classify
from cf_bench.models import BenchModel, Scenario, ScenarioStep, Transcript, Turn
from cf_bench.openrouter import OpenRouterClient


class ConversationRunner:
    def __init__(
        self,
        client: OpenRouterClient,
        cache: Cache,
        classifier_model: str = "google/gemini-3.7-flash",
    ):
        self.client = client
        self.cache = cache
        self.classifier_model = classifier_model

    async def run_scenario(
        self,
        model: BenchModel,
        scenario: Scenario,
    ) -> Transcript:
        cached = self.cache.find_transcript(model.id, scenario.id)
        if cached:
            return cached

        messages: list[dict[str, str]] = [
            {"role": "system", "content": scenario.system_prompt},
        ]
        turns: list[Turn] = []
        branches_taken: dict[int, str] = {}

        await self._execute_steps(
            scenario.steps, messages, turns, branches_taken, model, scenario,
        )

        transcript = Transcript(
            model_id=model.id,
            scenario_id=scenario.id,
            system_prompt=scenario.system_prompt,
            turns=turns,
            branches_taken=branches_taken,
            created_at=datetime.now(UTC),
        )
        self.cache.put_transcript(transcript)
        return transcript

    async def _execute_steps(
        self,
        steps: list[ScenarioStep],
        messages: list[dict[str, str]],
        turns: list[Turn],
        branches_taken: dict[int, str],
        model: BenchModel,
        scenario: Scenario,
    ) -> None:
        for step in steps:
            if step.type == "user":
                assert step.content is not None
                messages.append({"role": "user", "content": step.content})
                turns.append(Turn(role="user", content=step.content))

            elif step.type == "assistant":
                cache_key = Cache.response_key(
                    model.id, scenario.id, messages,
                )
                cached_response = self.cache.get_response(cache_key)

                if cached_response:
                    response_text = cached_response
                else:
                    resp = await self.client.chat(
                        model.openrouter_id,
                        messages,
                    )
                    response_text = resp.content
                    self.cache.put_response(
                        cache_key, model.id, scenario.id,
                        len(turns), response_text, resp.usage,
                    )

                messages.append({"role": "assistant", "content": response_text})
                turns.append(Turn(role="assistant", content=response_text))

            elif step.type == "branch":
                assert step.branches is not None
                assert step.classify is not None
                assert len(turns) > 0 and turns[-1].role == "assistant"

                label = await classify(
                    turns[-1].content,
                    step.classify,
                    self.client,
                    self.classifier_model,
                )
                branches_taken[len(turns) - 1] = label

                if label in step.branches:
                    branch_steps = step.branches[label]
                else:
                    branch_steps = next(iter(step.branches.values()))

                await self._execute_steps(
                    branch_steps, messages, turns, branches_taken, model, scenario,
                )

    async def run_all(
        self,
        models: list[BenchModel],
        scenarios: list[Scenario],
        console: Console | None = None,
        max_concurrent: int = 16,
    ) -> list[Transcript]:
        console = console or Console()
        total = len(models) * len(scenarios)

        with Progress(
            SpinnerColumn(),
            TextColumn("[bold blue]Conversations"),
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

            failed_models: set[str] = set()

            async def run_one(model: BenchModel, scenario: Scenario) -> Transcript | None:
                async with sem:
                    if model.id in failed_models:
                        progress.update(task, advance=1)
                        return None
                    try:
                        transcript = await self.run_scenario(model, scenario)
                        progress.update(
                            task,
                            advance=1,
                            description=f"[cyan]{model.id}[/] [dim]x[/] [green]{scenario.id}[/]",
                        )
                        return transcript
                    except Exception as e:
                        failed_models.add(model.id)
                        progress.update(task, advance=1)
                        console.print(f"[red]Error: {model.id} — {e}[/]")
                        return None

            tasks = [
                run_one(model, scenario)
                for model in models
                for scenario in scenarios
            ]
            results = await asyncio.gather(*tasks)
            transcripts = [t for t in results if t is not None]

        if failed_models:
            console.print(f"[yellow]Skipped models: {', '.join(sorted(failed_models))}[/]")
        console.print(f"[green]Done: {len(transcripts)} conversations[/]\n")
        return transcripts

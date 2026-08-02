import uuid
from datetime import datetime, timezone

import anthropic
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn

from .config import DriftConfig
from .storage import LLMResponse, ResponseStorage
from .metrics import compute_drift_score, compute_distribution_drift, aggregate_drift

console = Console()


class DriftCalculator:
    def __init__(self, config: DriftConfig):
        self.config = config
        self.client = anthropic.Anthropic()
        self.storage = ResponseStorage(config.storage_path)

    # ------------------------------------------------------------------
    # LLM querying
    # ------------------------------------------------------------------

    def _query_llm(self, prompt: str, run_id: str) -> LLMResponse:
        """Stream a single prompt to Claude and return a structured response."""
        with self.client.messages.stream(
            model=self.config.model,
            max_tokens=self.config.max_tokens,
            messages=[{"role": "user", "content": prompt}],
        ) as stream:
            final = stream.get_final_message()

        text = "".join(
            block.text for block in final.content if hasattr(block, "text")
        )
        return LLMResponse(
            prompt=prompt,
            response_text=text,
            model=self.config.model,
            timestamp=datetime.now(timezone.utc).isoformat(),
            run_id=run_id,
            prompt_tokens=final.usage.input_tokens,
            output_tokens=final.usage.output_tokens,
        )

    def _query_all_prompts(self, run_id: str, label: str) -> list[LLMResponse]:
        """Query every benchmark prompt and show a progress bar."""
        responses: list[LLMResponse] = []
        prompts = self.config.benchmark_prompts

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            console=console,
        ) as progress:
            task = progress.add_task(label, total=len(prompts))
            for i, prompt in enumerate(prompts, 1):
                progress.update(task, description=f"{label} [{i}/{len(prompts)}]")
                resp = self._query_llm(prompt, run_id)
                responses.append(resp)
                progress.advance(task)

        return responses

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def capture_baseline(self) -> None:
        """Query every benchmark prompt and store the result as the baseline."""
        run_id = f"baseline-{uuid.uuid4().hex[:8]}"
        console.print(
            f"\n[bold cyan]Capturing baseline[/bold cyan] "
            f"(model=[yellow]{self.config.model}[/yellow], "
            f"prompts={len(self.config.benchmark_prompts)})"
        )
        responses = self._query_all_prompts(run_id, "Querying baseline")
        self.storage.save_baseline(responses)
        total_tokens = sum(r.prompt_tokens + r.output_tokens for r in responses)
        console.print(
            f"[green]Baseline saved[/green] → "
            f"{self.config.storage_path}/baseline.json  "
            f"(~{total_tokens:,} total tokens)"
        )

    def measure_drift(self) -> dict:
        """Query all prompts, compare to baseline, and return the drift report."""
        baseline = self.storage.load_baseline()
        if not baseline:
            raise RuntimeError(
                "No baseline found. Run `capture-baseline` first."
            )

        run_id = uuid.uuid4().hex[:8]
        console.print(
            f"\n[bold cyan]Measuring drift[/bold cyan] "
            f"(run=[yellow]{run_id}[/yellow], "
            f"model=[yellow]{self.config.model}[/yellow])"
        )
        new_responses = self._query_all_prompts(run_id, "Querying current run")

        # Build a lookup from prompt text → baseline response
        baseline_map = {r.prompt: r for r in baseline}

        per_prompt_metrics: list[dict] = []
        for new_resp in new_responses:
            base_resp = baseline_map.get(new_resp.prompt)
            if base_resp is None:
                continue  # prompt not in baseline; skip
            metrics = compute_drift_score(
                base_resp.response_text,
                new_resp.response_text,
                semantic_weight=self.config.semantic_weight,
                lexical_weight=self.config.lexical_weight,
                length_weight=self.config.length_weight,
            )
            per_prompt_metrics.append(
                {
                    "prompt": new_resp.prompt,
                    "baseline_word_count": len(base_resp.response_text.split()),
                    "new_word_count": len(new_resp.response_text.split()),
                    "is_drifted": metrics["drift_score"] > self.config.drift_threshold,
                    **metrics,
                }
            )

        # Distribution-level drift (response lengths)
        baseline_lengths = [len(r.response_text.split()) for r in baseline]
        new_lengths = [len(r.response_text.split()) for r in new_responses]
        distribution = compute_distribution_drift(baseline_lengths, new_lengths)

        aggregate = aggregate_drift(per_prompt_metrics, self.config.drift_threshold)

        report = {
            "run_id": run_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model": self.config.model,
            "baseline_timestamp": baseline[0].timestamp if baseline else None,
            "per_prompt_metrics": per_prompt_metrics,
            "distribution_drift": distribution,
            "aggregate": aggregate,
        }
        self.storage.save_run(run_id, report)
        return report

"""llama-bench's live stderr, read as progress: which test and run is going, and each result.

With ``--progress`` llama-bench writes ``llama-bench: benchmark 1/2: prompt run 3/5`` before
each run, and with ``-oe jsonl`` one JSON row per finished test. Each test is a warm-up run
plus its repetitions, so a measurement of two tests with 5 repetitions has 12 steps. This
only describes what llama-bench reports; nothing here is measured or estimated.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

_BENCHMARK = re.compile(r"llama-bench: benchmark (\d+)/(\d+): (.+?)\s*$")
_RUN = re.compile(r"(warmup )?(prompt|generation) run(?: (\d+)/(\d+))?$")


@dataclass(frozen=True)
class BenchProgress:
    """One thing worth telling: a step that starts, or a test that finished."""

    message: str
    step: int | None = None
    steps: int | None = None
    #: A finished test: ``prompt`` (reading) or ``generation`` (writing), and its mean speed.
    finished: str | None = None
    tokens_per_second: float | None = None


class LlamaBenchProgress:
    """Turns llama-bench stderr lines into ``BenchProgress``; other lines give ``None``."""

    def __init__(self, repetitions: int) -> None:
        self._runs_per_test = repetitions + 1  # the warm-up, then the repetitions

    def read(self, line: str) -> BenchProgress | None:
        text = line.strip()
        if text.startswith("{"):
            return self._finished(text)
        match = _BENCHMARK.match(text)
        if match is None:
            return None
        test, tests, what = int(match.group(1)), int(match.group(2)), match.group(3)
        steps = tests * self._runs_per_test
        first = (test - 1) * self._runs_per_test
        if what == "starting":
            return BenchProgress(f"Test {test} of {tests}: loading the model", first, steps)
        run = _RUN.match(what)
        if run is None:
            return BenchProgress(f"Test {test} of {tests}: {what}", first, steps)
        warmup, kind = run.group(1) is not None, run.group(2)
        doing = "Reading the prompt" if kind == "prompt" else "Writing"
        if warmup:
            return BenchProgress(f"{doing}: warm-up run (not counted)", first, steps)
        number, total = int(run.group(3) or 1), run.group(4)
        return BenchProgress(f"{doing}: run {number} of {total or '?'}", first + number, steps)

    @staticmethod
    def _finished(text: str) -> BenchProgress | None:
        try:
            row = json.loads(text)
        except ValueError:
            return None
        if not isinstance(row, dict) or not isinstance(row.get("avg_ts"), int | float):
            return None
        speed = float(row["avg_ts"])
        if row.get("n_gen", 0) == 0 and row.get("n_prompt", 0) > 0:
            return BenchProgress(f"Reading the prompt: {speed:.1f} tok/s", finished="prompt",
                                 tokens_per_second=speed)
        if row.get("n_prompt", 0) == 0 and row.get("n_gen", 0) > 0:
            return BenchProgress(f"Writing: {speed:.1f} tok/s", finished="generation",
                                 tokens_per_second=speed)
        return None


__all__ = ["BenchProgress", "LlamaBenchProgress"]

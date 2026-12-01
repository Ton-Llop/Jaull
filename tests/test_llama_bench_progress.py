"""llama-bench's live stderr read as progress (llama.cpp b11889, captured 2026-12-01)."""

from __future__ import annotations

from jaull.runtime.llama_bench_progress import LlamaBenchProgress

LINES = [
    "load_backend: loaded CPU backend from ggml-cpu-haswell.dll",
    "llama-bench: benchmark 1/2: starting",
    "llama-bench: benchmark 1/2: warmup prompt run",
    "llama-bench: benchmark 1/2: prompt run 1/5",
    "llama-bench: benchmark 1/2: prompt run 5/5",
    '{"n_prompt": 512, "n_gen": 0, "avg_ts": 226.289175, "stddev_ts": 2.1}',
    "llama-bench: benchmark 2/2: starting",
    "llama-bench: benchmark 2/2: warmup generation run",
    "llama-bench: benchmark 2/2: generation run 3/5",
    '{"n_prompt": 0, "n_gen": 128, "avg_ts": 63.470663, "stddev_ts": 0.4}',
]


def test_each_line_says_what_runs_and_how_far_along() -> None:
    reader = LlamaBenchProgress(repetitions=5)
    updates = [reader.read(line) for line in LINES]

    assert updates[0] is None  # llama.cpp's own logging is not progress
    told = [(u.message, u.step, u.steps)
            for u in updates[1:] if u is not None and u.step is not None]
    assert told == [
        ("Test 1 of 2: loading the model", 0, 12),
        ("Reading the prompt: warm-up run (not counted)", 0, 12),
        ("Reading the prompt: run 1 of 5", 1, 12),
        ("Reading the prompt: run 5 of 5", 5, 12),
        ("Test 2 of 2: loading the model", 6, 12),
        ("Writing: warm-up run (not counted)", 6, 12),
        ("Writing: run 3 of 5", 9, 12),
    ]


def test_a_finished_test_reports_its_own_speed() -> None:
    reader = LlamaBenchProgress(repetitions=5)
    prompt, generation = reader.read(LINES[5]), reader.read(LINES[9])

    assert prompt is not None and generation is not None
    assert (prompt.finished, prompt.message) == ("prompt", "Reading the prompt: 226.3 tok/s")
    assert (generation.finished, generation.tokens_per_second) == ("generation", 63.470663)
    assert reader.read("{not json") is None

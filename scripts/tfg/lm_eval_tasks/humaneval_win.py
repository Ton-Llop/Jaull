"""pass@1 for humaneval_instruct_win: each program runs in its own Python process."""

from __future__ import annotations

import subprocess
import sys
import tempfile

TIMEOUT_S = 10


def passes(program: str) -> bool:
    with tempfile.TemporaryDirectory() as folder:
        try:
            run = subprocess.run([sys.executable, "-I", "-c", program], cwd=folder,
                                 capture_output=True, timeout=TIMEOUT_S, check=False)
        except subprocess.TimeoutExpired:
            return False
    return run.returncode == 0


def pass_at_k(references: list[str], predictions: list[list[str]],
              k: list[int] | None = None) -> dict[str, float]:
    """With one sample per problem, pass@1 is the share of problems whose first sample passes."""
    solved = [passes(f"{candidates[0]}\n{test}") for test, candidates in
              zip(references, predictions, strict=True)]
    return {"pass@1": sum(solved) / len(solved)}


def build_predictions_instruct(resps: list[list[str]], docs: list[dict]) -> list[list[str]]:
    return [[doc["prompt"] + (r if r.find("```") == -1 else r[: r.find("```")]) for r in resp]
            for resp, doc in zip(resps, docs, strict=True)]


def chat_program(response: str, prompt: str) -> str:
    """The program in a chat answer: the first ```python block if it defines the function.

    Through the chat API the answer repeats the prefix ("Here is the completed function:")
    and the whole function inside a code block, so cutting at the first ``` as the original
    filter does would keep only the prefix.
    """
    start = response.find("```python")
    if start != -1:
        code = response[start + len("```python"):].lstrip("\n")
        end = code.find("```")
        code = code if end == -1 else code[:end]
        return code if "def " in code else prompt + code
    end = response.find("```")
    return prompt + (response if end == -1 else response[:end])


def build_predictions_chat(resps: list[list[str]], docs: list[dict]) -> list[list[str]]:
    return [[chat_program(r, doc["prompt"]) for r in resp]
            for resp, doc in zip(resps, docs, strict=True)]

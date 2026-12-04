"""Repeatable live LLM coding, tool-use, and tok/s evaluation harness."""

from __future__ import annotations

import argparse
import re
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .agent import ToolAgent, stream_agent
from .harness import _discover_served_model
from .tools import execute_tool_call


@dataclass
class EvalCaseResult:
    name: str
    passed: bool
    elapsed_s: float
    ttft_s: float
    tok_per_s: float
    details: str


def run_eval_suite(agent: ToolAgent, quick: bool = False) -> dict[str, Any]:
    """Run live tool-use and coding tasks against `agent` and return scorecard + summary."""
    results: list[EvalCaseResult] = []

    def _run_case(name: str, prompt: str, check_fn, max_steps: int = 5) -> None:
        stats: dict[str, Any] = {}
        called_tools: list[str] = []

        def _spy_exec(fn_name: str, raw_args: Any) -> str:
            called_tools.append(fn_name)
            return execute_tool_call(fn_name, raw_args)

        t0 = time.perf_counter()
        final_text = ""
        try:
            for chunk in stream_agent(
                client=agent.client,
                model_name=agent.model_name,
                prompt=prompt,
                tools_enabled=True,
                max_tokens=1024,
                temperature=float(agent.config.get("default_temp", 1.0)),
                top_p=float(agent.config.get("default_top_p", 0.95)),
                show_thinking=False,
                max_tool_steps=max_steps,
                include_memory=False,
                tool_executor=_spy_exec,
                stats_out=stats,
            ):
                final_text = chunk
            ok, msg = check_fn(final_text, called_tools)
        except Exception as exc:
            ok, msg = False, f"Exception: {exc}"

        elapsed = time.perf_counter() - t0
        agent.last_stats = stats
        results.append(
            EvalCaseResult(
                name=name,
                passed=bool(ok),
                elapsed_s=round(elapsed, 2),
                ttft_s=round(float(stats.get("ttft_s", 0.0)), 2),
                tok_per_s=round(float(stats.get("tok_per_s", 0.0)), 1),
                details=msg,
            )
        )

    # Case 1: Python tool exact computation (sum of primes < 200 = 4227)
    _run_case(
        "python_primes",
        "Use `run_python` to compute the exact sum of all prime numbers strictly less than 200, then reply with that integer.",
        lambda txt, tools: (
            "run_python" in tools and "4227" in txt,
            f"tools={tools}, found_4227={'4227' in txt}",
        ),
    )

    if not quick:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bug_file = tmp_path / "calc.py"
            bug_file.write_text("def add(a: int, b: int) -> int:\n    return a - b\n", encoding="utf-8")
            test_file = tmp_path / "test_calc.py"
            test_file.write_text(
                "import unittest\nfrom calc import add\n"
                "class T(unittest.TestCase):\n"
                "    def test_add(self): self.assertEqual(add(7, 5), 12)\n"
                "if __name__ == '__main__': unittest.main()\n",
                encoding="utf-8",
            )

            # Case 2: Surgical edit + test execution
            _run_case(
                "edit_and_verify",
                (
                    f"Inspect `{bug_file}` and `{test_file}`, fix the bug in `add` using `edit_file`, "
                    f"and run `python3 {test_file}` using `run_bash` to confirm tests pass."
                ),
                lambda txt, tools: (
                    ("edit_file" in tools or "write_file" in tools)
                    and "return a + b" in bug_file.read_text(encoding="utf-8")
                    and "OK" in txt.upper(),
                    f"tools={tools}, file_fixed={'return a + b' in bug_file.read_text(encoding='utf-8')}",
                ),
                max_steps=6,
            )

            # Case 3: grep_search token lookup
            nested = tmp_path / "pkg" / "deep"
            nested.mkdir(parents=True)
            (nested / "secret_note.txt").write_text("DEPLOY_TAG = 'ALPHA-9482'\n", encoding="utf-8")
            _run_case(
                "grep_locate",
                f"Search inside `{tmp_path}` using `grep_search` for `DEPLOY_TAG` and report its exact value.",
                lambda txt, tools: (
                    "grep_search" in tools and "ALPHA-9482" in txt,
                    f"tools={tools}, found_tag={'ALPHA-9482' in txt}",
                ),
            )

            # Case 4: AST code_outline symbol inspection
            mod_file = tmp_path / "sample_mod.py"
            mod_file.write_text(
                "class Engine:\n    def ignite_core(self, power: int) -> bool:\n        return power > 10\n",
                encoding="utf-8",
            )
            _run_case(
                "ast_outline",
                f"Use `code_outline` on `{mod_file}` and list the exact method name and parameter on `Engine`.",
                lambda txt, tools: (
                    "code_outline" in tools and bool(re.search(r"ignite_core", txt)),
                    f"tools={tools}, found_method={'ignite_core' in txt}",
                ),
            )

            # Case 5: Syntax diagnostics + repair + execution verification
            broken_file = tmp_path / "broken_calc.py"
            broken_file.write_text(
                "def mul(a: int, b: int) -> int\n    return a * b\n",
                encoding="utf-8",
            )
            _run_case(
                "syntax_repair_and_verify",
                (
                    f"Run `code_diagnostics` on `{broken_file}`, fix any syntax error with `edit_file`, "
                    f"and verify `python3 -c \"import sys; sys.path.insert(0, '{tmp_path}'); "
                    f"import broken_calc; print(broken_calc.mul(6, 7))\"` prints 42."
                ),
                lambda txt, tools: (
                    "code_diagnostics" in tools
                    and ("edit_file" in tools or "write_file" in tools)
                    and "def mul(a: int, b: int) -> int:" in broken_file.read_text(encoding="utf-8")
                    and "42" in txt,
                    f"tools={tools}, fixed={'-> int:' in broken_file.read_text(encoding='utf-8')}",
                ),
                max_steps=6,
            )

    passed_count = sum(1 for r in results if r.passed)
    avg_tps = (
        sum(r.tok_per_s for r in results if r.tok_per_s > 0)
        / max(1, sum(1 for r in results if r.tok_per_s > 0))
    )
    avg_ttft = sum(r.ttft_s for r in results) / max(1, len(results))

    lines = [
        f"Eval Scorecard ({agent.model_name}): {passed_count}/{len(results)} passed | "
        f"avg {avg_tps:.1f} tok/s | avg TTFT {avg_ttft:.2f}s"
    ]
    for r in results:
        mark = "PASS" if r.passed else "FAIL"
        lines.append(
            f"  [{mark}] {r.name}: {r.elapsed_s:.2f}s, {r.tok_per_s:.1f} tok/s, TTFT {r.ttft_s:.2f}s ({r.details})"
        )
    return {
        "passed": passed_count,
        "total": len(results),
        "avg_tok_per_s": round(avg_tps, 1),
        "avg_ttft_s": round(avg_ttft, 2),
        "results": results,
        "report": "\n".join(lines),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run live tool-use and speed evals against the active server.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    model_name = args.model or _discover_served_model(args.base_url)
    cfg = {
        "tier": "EVAL",
        "backend": "openai",
        "api_base_url": args.base_url,
        "context_len": 32768,
        "default_temp": 1.0,
        "default_top_p": 0.95,
    }
    agent = ToolAgent(config=cfg, model_name=model_name)
    out = run_eval_suite(agent, quick=args.quick)
    print(out["report"])


if __name__ == "__main__":
    main()

"""Tests for the Slop Sans-inspired cliche checker (own curated list)."""

from __future__ import annotations

import json
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

for mod_name in ("openai", "ddgs", "bs4"):
    if mod_name not in sys.modules:
        stub = types.ModuleType(mod_name)
        if mod_name == "openai":
            stub.OpenAI = MagicMock()
        elif mod_name == "ddgs":
            stub.DDGS = MagicMock()
        elif mod_name == "bs4":
            stub.BeautifulSoup = MagicMock()
        sys.modules[mod_name] = stub

from qwen4_agent.agent import DEFAULT_SYSTEM_PROMPT, ToolAgent, stream_agent  # noqa: E402
from qwen4_agent.config import resolve_tier_config  # noqa: E402
from qwen4_agent.harness import CodingHarness  # noqa: E402
from qwen4_agent.slop_check import (  # noqa: E402
    find_cliches,
    is_ecogpt_humanizer_model,
    post_answer_slop_check,
    slop_report,
    tool_check_slop,
)
from qwen4_agent.tools import TOOL_DISPATCH, TOOL_SCHEMAS, execute_tool_call  # noqa: E402


def _chunk(content):
    delta = types.SimpleNamespace(
        content=content, reasoning_content=None, reasoning=None, tool_calls=None
    )
    return types.SimpleNamespace(
        choices=[types.SimpleNamespace(delta=delta, finish_reason=None)]
    )


def _mock_client(answer):
    client = MagicMock()
    client.chat.completions.create.side_effect = [iter([_chunk(answer)])]
    return client


class TestSlopCheck(unittest.TestCase):
    def test_known_cliche_span(self):
        text = "Hi, I hope this email finds you well. The report is ready."
        hits = find_cliches(text)
        self.assertTrue(hits)
        hit = hits[0]
        self.assertEqual(text[hit["start"] : hit["end"]].lower(),
                         "i hope this email finds you well")

    def test_clean_text_passes(self):
        text = "The train left at six. Rain hit the platform roof. We ran."
        self.assertEqual(find_cliches(text), [])
        self.assertEqual(slop_report(text)["verdict"], "clean")

    def test_case_insensitive_and_curly_apostrophe(self):
        hits = find_cliches("LET THAT SINK IN. It’s worth noting this.")
        phrases = [h["phrase"].lower() for h in hits]
        self.assertIn("let that sink in", phrases)
        self.assertTrue(any("worth noting" in p for p in phrases))

    def test_not_just_pattern(self):
        text = "It's not just a tool, it's a whole new way to work."
        hits = find_cliches(text)
        self.assertTrue(any(h["kind"] == "pattern" for h in hits))

    def test_no_partial_phrase_false_positive(self):
        # "game" / "changer" alone, and substrings inside words, must not hit.
        self.assertEqual(find_cliches("The game ended. A changer of tires arrived."), [])
        self.assertEqual(find_cliches("Delveintothis is one token."), [])

    def test_report_density(self):
        report = slop_report("At the end of the day, leverage synergy. " * 3)
        self.assertGreater(report["hit_count"], 0)
        self.assertGreater(report["density_per_100_words"], 0)
        self.assertIn(report["verdict"], {"light", "noticeable", "heavy"})

    def test_tool_registered_and_dispatches(self):
        self.assertIn("check_slop", TOOL_DISPATCH)
        self.assertIn("check_slop", {s["function"]["name"] for s in TOOL_SCHEMAS})
        out = execute_tool_call(
            "check_slop", json.dumps({"text": "This is a game changer, let that sink in."})
        )
        self.assertIn("hit(s)", out)
        self.assertIn("game changer", out.lower())

    def test_tool_rejects_empty(self):
        self.assertTrue(tool_check_slop("  ").startswith("ERROR"))

    def test_ecogpt_humanizer_detection(self):
        self.assertTrue(is_ecogpt_humanizer_model("ecogpt/humanizer-mini-27b-GGUF:IQ4_XS"))
        self.assertTrue(is_ecogpt_humanizer_model("Eco GPT Humanizer"))
        self.assertTrue(is_ecogpt_humanizer_model("local-model", "ecogpt/humanizer-mini-27b-GGUF"))
        self.assertFalse(is_ecogpt_humanizer_model("qwen4-35b"))
        self.assertFalse(is_ecogpt_humanizer_model("", None))

    def test_post_answer_block_only_for_humanizer(self):
        text = "This is a game changer, let that sink in."
        block = post_answer_slop_check(text, "ecogpt/humanizer-mini-27b-GGUF")
        self.assertIn("check_slop", block)
        self.assertIn("game changer", block.lower())
        self.assertIsNone(post_answer_slop_check(text, "qwen4-35b"))
        self.assertIsNone(post_answer_slop_check("  ", "ecogpt/humanizer"))

    def test_stream_agent_auto_runs_check_slop_for_humanizer(self):
        answer = "This is a game changer, let that sink in."
        yields = list(
            stream_agent(
                _mock_client(answer),
                "ecogpt/humanizer-mini-27b-GGUF:IQ4_XS",
                "Write something",
                tools_enabled=False,
                include_memory=False,
            )
        )
        for prev, curr in zip(yields, yields[1:]):
            self.assertTrue(curr.startswith(prev))
        self.assertIn(answer, yields[-1])
        self.assertIn("[check_slop", yields[-1])
        self.assertIn("game changer", yields[-1].lower())

    def test_stream_agent_no_auto_slop_for_other_models_or_opt_out(self):
        answer = "This is a game changer, let that sink in."
        for model, kwargs in (
            ("qwen4-35b", {}),
            ("ecogpt/humanizer-mini-27b-GGUF", {"auto_slop_check": False}),
        ):
            yields = list(
                stream_agent(
                    _mock_client(answer), model, "Write something",
                    tools_enabled=False, include_memory=False, **kwargs,
                )
            )
            self.assertNotIn("[check_slop", yields[-1])

    def test_tool_agent_detects_humanizer_from_config_ref(self):
        cfg = resolve_tier_config(
            vram_gb=23.9, gpu_name="NVIDIA L4",
            l4_24_model="ecogpt/humanizer-mini-27b-GGUF:IQ4_XS",
        )
        answer = "At the end of the day, leverage synergy."
        agent = ToolAgent(config=cfg, model_name="local-model", client=_mock_client(answer))
        yields = list(agent.stream("Write something", tools_enabled=False, include_memory=False))
        self.assertIn("[check_slop", yields[-1])

    def test_harness_instructions_remember_check_slop(self):
        self.assertIn("check_slop", DEFAULT_SYSTEM_PROMPT)
        self.assertIn("EcoGPT humanizer", DEFAULT_SYSTEM_PROMPT)
        cfg = resolve_tier_config(
            vram_gb=23.9, gpu_name="NVIDIA L4",
            l4_24_model="ecogpt/humanizer-mini-27b-GGUF:IQ4_XS",
        )
        agent = ToolAgent(config=cfg, model_name="local-model", client=MagicMock())
        harness = CodingHarness(agent=agent, workdir=REPO_ROOT)
        self.assertIn("check_slop", harness._build_static_system_context())
        self.assertIn("check_slop", harness._build_turn_state_context())
        # Non-humanizer harness gets no such reminder.
        cfg2 = resolve_tier_config(vram_gb=23.9, gpu_name="NVIDIA L4")
        agent2 = ToolAgent(config=cfg2, model_name="qwen4-35b", client=MagicMock())
        harness2 = CodingHarness(agent=agent2, workdir=REPO_ROOT)
        self.assertNotIn("ECOGPT HUMANIZER", harness2._build_static_system_context())
        self.assertNotIn("REMINDER — ECOGPT", harness2._build_turn_state_context())

    def test_web_ui_toggle_present(self):
        html = (REPO_ROOT / "src/qwen4_agent/web_ui.html").read_text(encoding="utf-8")
        self.assertIn("optSlopSans", html)
        self.assertIn("https://slopsans.context.dev/", html)
        self.assertIn('"calt"', html)


if __name__ == "__main__":
    unittest.main()

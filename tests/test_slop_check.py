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

from qwen4_agent.slop_check import find_cliches, slop_report, tool_check_slop  # noqa: E402
from qwen4_agent.tools import TOOL_DISPATCH, TOOL_SCHEMAS, execute_tool_call  # noqa: E402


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

    def test_web_ui_toggle_present(self):
        html = (REPO_ROOT / "src/qwen4_agent/web_ui.html").read_text(encoding="utf-8")
        self.assertIn("optSlopSans", html)
        self.assertIn("https://slopsans.context.dev/", html)
        self.assertIn('"calt"', html)


if __name__ == "__main__":
    unittest.main()

"""Offline unit tests for tier config, tool dispatch, agent streaming loop, and notebook generation."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

# Provide lightweight module stubs if optional runtime deps are absent locally
for mod_name in ("openai", "ddgs", "bs4", "gradio"):
    if mod_name not in sys.modules:
        stub = types.ModuleType(mod_name)
        if mod_name == "openai":
            stub.OpenAI = MagicMock()
        elif mod_name == "ddgs":
            stub.DDGS = MagicMock()
        elif mod_name == "bs4":
            stub.BeautifulSoup = MagicMock()
        elif mod_name == "gradio":
            stub.ChatInterface = MagicMock()
            stub.Textbox = MagicMock()
            stub.Checkbox = MagicMock()
            stub.Slider = MagicMock()
        sys.modules[mod_name] = stub

from inkling_agent.agent import extract_fallback_tool_calls, stream_agent  # noqa: E402
from inkling_agent.agent_stack import (  # noqa: E402
    AGENT_STACK_CONFIG,
    configure_agent_stack,
    load_skills_index_context,
    maybe_sync_agent_stack,
    sync_agent_stack,
)
from inkling_agent.config import resolve_tier_config  # noqa: E402
from inkling_agent.mcp_hub import MCP_HUB  # noqa: E402
from inkling_agent.memory import MEMORY_CONFIG, configure_memory, load_memory_context  # noqa: E402
from inkling_agent.server import build_server_command  # noqa: E402
from inkling_agent.tools import TOOL_DISPATCH, TOOL_SCHEMAS, execute_tool_call  # noqa: E402


def _make_chunk(content=None, reasoning=None, tool_calls=None):
    fn_objs = []
    for tc in tool_calls or []:
        fn_objs.append(
            types.SimpleNamespace(
                index=tc.get("index", 0),
                id=tc.get("id"),
                function=types.SimpleNamespace(
                    name=tc.get("name"),
                    arguments=tc.get("arguments"),
                ),
            )
        )
    delta = types.SimpleNamespace(
        content=content,
        reasoning_content=reasoning,
        reasoning=None,
        tool_calls=fn_objs or None,
    )
    return types.SimpleNamespace(choices=[types.SimpleNamespace(delta=delta)])


class TestTierAndServerConfig(unittest.TestCase):
    def test_l4_tier_selects_inkling_and_jinja(self):
        cfg = resolve_tier_config(vram_gb=23.9, gpu_name="NVIDIA L4")
        self.assertEqual(cfg["tier"], "L4_24GB")
        self.assertEqual(cfg["backend"], "llama")
        self.assertEqual(cfg["model_ref"], "nokeepai/Inkling-2-Mini-Unbound-GGUF:Q4_K_M")
        self.assertEqual(cfg["default_temp"], 0.6)
        self.assertEqual(cfg["default_top_p"], 1.0)

        cmd, health_url, env = build_server_command(cfg)
        self.assertIn("--jinja", cmd)
        self.assertIn("-hf", cmd)
        self.assertEqual(health_url, "http://127.0.0.1:8000/health")
        self.assertIsNone(env)

    def test_a100_40_tier(self):
        cfg = resolve_tier_config(vram_gb=42.4, gpu_name="NVIDIA A100-SXM4-40GB")
        self.assertEqual(cfg["tier"], "A100_40GB")
        self.assertEqual(cfg["backend"], "llama")
        self.assertIn("Qwen3.8-27B", cfg["model_ref"])

    def test_a100_80_vllm_enables_tool_parsers(self):
        cfg = resolve_tier_config(vram_gb=85.0, gpu_name="NVIDIA A100-SXM4-80GB")
        self.assertEqual(cfg["tier"], "A100_80GB")
        self.assertEqual(cfg["backend"], "vllm")
        cmd, _, _ = build_server_command(cfg)
        self.assertIn("--enable-auto-tool-choice", cmd)
        self.assertIn("openai", cmd)
        self.assertIn("openai_gptoss", cmd)


class TestToolsAndExecution(unittest.TestCase):
    def test_schema_matches_dispatch(self):
        schema_names = {s["function"]["name"] for s in TOOL_SCHEMAS}
        self.assertEqual(schema_names, set(TOOL_DISPATCH.keys()))

    def test_python_and_file_tools(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "hello.py"
            w_res = execute_tool_call("write_file", json.dumps({"path": str(p), "content": "x = 21 * 2\n"}))
            self.assertTrue(w_res.startswith("OK:"))

            r_res = execute_tool_call("read_file", json.dumps({"path": str(p)}))
            self.assertIn("1: x = 21 * 2", r_res)

            l_res = execute_tool_call("list_files", json.dumps({"directory": tmp}))
            self.assertIn("hello.py", l_res)

            py_res = execute_tool_call("run_python", json.dumps({"code": "val = 6 * 7\nval"}))
            self.assertIn("[return]\n42", py_res)

    def test_bad_json_returns_helpful_error(self):
        res = execute_tool_call("run_python", "{bad json")
        self.assertIn("ERROR parsing JSON arguments", res)


class TestAgentStreamingLoop(unittest.TestCase):
    def test_multi_step_tool_call_is_monotonic(self):
        round1 = [
            _make_chunk(reasoning="Need to run "),
            _make_chunk(reasoning="math."),
            _make_chunk(tool_calls=[{"index": 0, "id": "tc_1", "name": "run_python", "arguments": '{"code":'}]),
            _make_chunk(tool_calls=[{"index": 0, "arguments": ' "6 * 7"}'}]),
        ]
        round2 = [
            _make_chunk(content="The answer is "),
            _make_chunk(content="42."),
        ]

        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = [iter(round1), iter(round2)]

        yields = list(stream_agent(mock_client, "inkling-2", "Compute 6*7", temperature=0.6, top_p=1.0))
        self.assertTrue(len(yields) >= 4)

        # Every streamed emission must monotonically extend the previous string
        for prev, curr in zip(yields, yields[1:]):
            self.assertTrue(curr.startswith(prev), f"Non-monotonic yield:\nPREV: {prev!r}\nCURR: {curr!r}")

        final_text = yields[-1]
        self.assertIn("[Tool Call: `run_python`]", final_text)
        self.assertIn("42", final_text)
        self.assertIn("The answer is 42.", final_text)

    def test_fallback_raw_tool_call_parser(self):
        calls = extract_fallback_tool_calls(
            'Sure:\n<tool_call>{"name": "run_bash", "arguments": {"command": "echo hi"}}</tool_call>',
            step_idx=0,
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "run_bash")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"command": "echo hi"})


class TestLauncherNotebook(unittest.TestCase):
    def test_notebook_single_code_cell_parses(self):
        nb_path = REPO_ROOT / "colab_launcher.ipynb"
        self.assertTrue(nb_path.exists())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(code_cells), 1)
        ast.parse("".join(code_cells[0]["source"]))


class TestGitHubMemory(unittest.TestCase):
    def setUp(self):
        self._orig_repo_dir = MEMORY_CONFIG.repo_dir
        self._orig_branch = MEMORY_CONFIG.branch
        self._orig_token = MEMORY_CONFIG.github_token
        self._orig_auto_sync = MEMORY_CONFIG.auto_sync

    def tearDown(self):
        configure_memory(
            repo_dir=self._orig_repo_dir,
            branch=self._orig_branch,
            github_token=self._orig_token,
            auto_sync=self._orig_auto_sync,
        )

    def test_memory_write_read_sync_and_prompt_injection(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bare_remote = tmp_path / "remote.git"
            work_a = tmp_path / "work_a"
            work_b = tmp_path / "work_b"

            subprocess.run(["git", "init", "--bare", "-b", "main", str(bare_remote)], check=True, capture_output=True)
            subprocess.run(["git", "clone", str(bare_remote), str(work_a)], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(work_a), "checkout", "-b", "main"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(work_a), "config", "user.name", "Test"], check=True)
            subprocess.run(["git", "-C", str(work_a), "config", "user.email", "test@example.com"], check=True)
            (work_a / "memory").mkdir()
            (work_a / "memory" / "MEMORY.md").write_text("# Memory\nInitial fact.\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(work_a), "add", "."], check=True)
            subprocess.run(["git", "-C", str(work_a), "commit", "-m", "init"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(work_a), "push", "-u", "origin", "main"], check=True, capture_output=True)

            # Configure memory against clone A and save a note with auto-sync to bare remote
            configure_memory(repo_dir=work_a, branch="main", github_token=None, auto_sync=True)
            write_res = execute_tool_call(
                "memory_write",
                json.dumps({"content": "User prefers pytest over unittest.", "topic": "MEMORY", "append": True}),
            )
            self.assertIn("OK: Saved memory to memory/MEMORY.md", write_res)
            self.assertIn("Committed and pushed", write_res)

            # Topic sanitization blocks traversal and stays inside memory/
            sec_res = execute_tool_call(
                "memory_write",
                json.dumps({"content": "Safe note", "topic": "../../secrets", "append": False, "sync": False}),
            )
            self.assertIn("memory/secrets.md", sec_res)
            self.assertTrue((work_a / "memory" / "secrets.md").exists())

            # Clone B should receive pushed memory from remote and inject it into system prompt
            subprocess.run(["git", "clone", "--branch", "main", str(bare_remote), str(work_b)], check=True, capture_output=True)
            configure_memory(repo_dir=work_b, branch="main", github_token=None, auto_sync=False)
            mem_ctx = load_memory_context()
            self.assertIn("User prefers pytest over unittest.", mem_ctx)

            mock_client = MagicMock()
            mock_client.chat.completions.create.return_value = iter([_make_chunk(content="Noted!")])
            _ = list(stream_agent(mock_client, "inkling-2", "Hi", tools_enabled=False))
            sent_messages = mock_client.chat.completions.create.call_args.kwargs["messages"]
            self.assertEqual(sent_messages[0]["role"], "system")
            self.assertIn("User prefers pytest over unittest.", sent_messages[0]["content"])


class TestAgentStackSyncAndMcp(unittest.TestCase):
    def setUp(self):
        self._orig_url = AGENT_STACK_CONFIG.repo_url
        self._orig_branch = AGENT_STACK_CONFIG.branch
        self._orig_dir = AGENT_STACK_CONFIG.repo_dir
        self._orig_skills_dir = AGENT_STACK_CONFIG.skills_dir
        self._orig_token = AGENT_STACK_CONFIG.github_token
        self._orig_auto = AGENT_STACK_CONFIG.auto_check_updates
        self._orig_interval = AGENT_STACK_CONFIG.sync_interval_s

    def tearDown(self):
        configure_agent_stack(
            repo_url=self._orig_url,
            branch=self._orig_branch,
            repo_dir=self._orig_dir,
            skills_dir=self._orig_skills_dir,
            github_token=self._orig_token,
            auto_check_updates=self._orig_auto,
            sync_interval_s=self._orig_interval,
        )
        MCP_HUB.servers = {}

    def test_live_sync_detects_new_skill_and_mcp_and_loads_skills(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bare_remote = tmp_path / "agent_stack_remote.git"
            author_clone = tmp_path / "author_stack"
            runtime_clone = tmp_path / "runtime_stack"
            skills_cache = tmp_path / "skills_cache"

            subprocess.run(["git", "init", "--bare", "-b", "main", str(bare_remote)], check=True, capture_output=True)
            subprocess.run(["git", "clone", str(bare_remote), str(author_clone)], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(author_clone), "checkout", "-b", "main"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(author_clone), "config", "user.name", "Test"], check=True)
            subprocess.run(["git", "-C", str(author_clone), "config", "user.email", "test@example.com"], check=True)

            # Initial commit with 1 skill (whose frontmatter name differs from folder) and mcp.json
            (author_clone / "skills" / "react-best-practices").mkdir(parents=True)
            (author_clone / "skills" / "react-best-practices" / "SKILL.md").write_text(
                "---\nname: vercel-react-best-practices\ndescription: React perf rules.\n---\n# React\nUse memo carefully.\n",
                encoding="utf-8",
            )
            (author_clone / "data").mkdir(parents=True)
            (author_clone / "data" / "mcp.json").write_text(
                json.dumps(
                    {
                        "servers": [
                            {"name": "context7", "type": "remote", "url": "https://mcp.context7.com/mcp", "enabled": True},
                            {
                                "name": "missing_bin",
                                "type": "local",
                                "command": "/nonexistent/bin",
                                "requires": ["path:/nonexistent/bin"],
                                "enabled": True,
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            subprocess.run(["git", "-C", str(author_clone), "add", "."], check=True)
            subprocess.run(["git", "-C", str(author_clone), "commit", "-m", "initial stack"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(author_clone), "push", "-u", "origin", "main"], check=True, capture_output=True)

            configure_agent_stack(
                repo_url=str(bare_remote),
                branch="main",
                repo_dir=runtime_clone,
                skills_dir=skills_cache,
                auto_check_updates=True,
                sync_interval_s=10,
            )

            summary1 = sync_agent_stack(force=False, probe_mcp=False)
            self.assertIn("1 new/updated skills ['react-best-practices']", summary1)
            self.assertEqual(MCP_HUB.servers["context7"].status, "ready")
            self.assertEqual(MCP_HUB.servers["missing_bin"].status, "unmet_requires")

            # Frontmatter alias lookup + traversal protection
            by_fm = execute_tool_call("read_skill", json.dumps({"name": "vercel-react-best-practices"}))
            self.assertIn("Use memo carefully.", by_fm)
            trav = execute_tool_call("read_skill", json.dumps({"name": "react-best-practices", "resource_path": "../../etc/passwd"}))
            self.assertIn("forbidden", trav.lower())

            # Push a brand new skill + brand new MCP server to remote
            (author_clone / "skills" / "fresh-debug-skill").mkdir(parents=True)
            (author_clone / "skills" / "fresh-debug-skill" / "SKILL.md").write_text(
                "---\nname: fresh-debug-skill\ndescription: New debugging workflow.\n---\n# Fresh Debug\nStep 1.\n",
                encoding="utf-8",
            )
            (author_clone / "data" / "mcp.json").write_text(
                json.dumps(
                    {
                        "servers": [
                            {"name": "context7", "type": "remote", "url": "https://mcp.context7.com/mcp", "enabled": True},
                            {"name": "docs-mirror", "type": "remote", "url": "https://example.com/mcp", "enabled": True},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            subprocess.run(["git", "-C", str(author_clone), "add", "."], check=True)
            subprocess.run(["git", "-C", str(author_clone), "commit", "-m", "add fresh skill & mcp"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(author_clone), "push", "origin", "main"], check=True, capture_output=True)

            # Force interval elapsed so maybe_sync_agent_stack checks remote HEAD automatically
            AGENT_STACK_CONFIG.last_check_ts = 0.0
            update_res = maybe_sync_agent_stack()
            self.assertIsNotNone(update_res)
            self.assertIn("1 new/updated skills ['fresh-debug-skill']", update_res)
            self.assertIn("1 unchanged", update_res)
            self.assertIn("docs-mirror", MCP_HUB.servers)
            self.assertIn("fresh-debug-skill", load_skills_index_context())

            # Verify MCP tool call formatting through McpHub
            fake_mcp_res = types.SimpleNamespace(
                isError=False,
                content=[types.SimpleNamespace(text="Resolved /vercel/next.js")],
                structuredContent=None,
            )
            with patch("inkling_agent.mcp_hub._run_coro", return_value=fake_mcp_res):
                out = execute_tool_call(
                    "mcp_call",
                    json.dumps({"server": "context7", "tool": "resolve-library-id", "arguments": {"libraryName": "nextjs"}}),
                )
            self.assertEqual(out, "Resolved /vercel/next.js")


if __name__ == "__main__":
    unittest.main()

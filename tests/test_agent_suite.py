"""Offline unit tests for tier config, tool dispatch, agent streaming loop, and notebook generation."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import tempfile
import threading
import types
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

# Provide lightweight module stubs if optional runtime deps are absent locally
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

from qwen4_agent.agent import (  # noqa: E402
    ToolAgent,
    extract_fallback_tool_calls,
    extract_qwen4_tool_calls,
    stream_agent,
)
from qwen4_agent.agent_stack import (  # noqa: E402
    AGENT_STACK_CONFIG,
    configure_agent_stack,
    load_skills_index_context,
    maybe_sync_agent_stack,
    sync_agent_stack,
)
from qwen4_agent.config import resolve_tier_config  # noqa: E402
from qwen4_agent.harness import CodingHarness, load_project_instructions  # noqa: E402
from qwen4_agent.mcp_hub import MCP_HUB  # noqa: E402
from qwen4_agent.memory import MEMORY_CONFIG, configure_memory, load_memory_context  # noqa: E402
from qwen4_agent.server import build_server_command  # noqa: E402
from qwen4_agent.tools import TOOL_DISPATCH, TOOL_SCHEMAS, execute_tool_call, set_harness_hooks  # noqa: E402
from qwen4_agent.ui import create_web_server  # noqa: E402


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
    def test_l4_tier_selects_qwen4_and_jinja(self):
        cfg = resolve_tier_config(vram_gb=23.9, gpu_name="NVIDIA L4")
        self.assertEqual(cfg["tier"], "L4_24GB")
        self.assertEqual(cfg["backend"], "llama")
        self.assertEqual(cfg["model_ref"], "nokeepai/Qwen4-35B-A3B-Unbound-GGUF:IQ4_XS")
        self.assertEqual(cfg["default_temp"], 1.0)
        self.assertEqual(cfg["default_top_p"], 0.95)
        self.assertEqual(cfg["default_top_k"], 20)

        cmd, health_url, env = build_server_command(cfg)
        self.assertIn("--jinja", cmd)
        self.assertIn("-hf", cmd)
        self.assertIn("-np", cmd)
        self.assertIn("1", cmd)
        self.assertIn("-b", cmd)
        self.assertIn("2048", cmd)
        self.assertIn("-ub", cmd)
        self.assertIn("512", cmd)
        self.assertIn("-ctk", cmd)
        self.assertIn("q8_0", cmd)
        self.assertIn("-ctv", cmd)
        self.assertIn("per_layer_token_embd=CPU", cmd)
        self.assertEqual(cmd[cmd.index("--spec-draft-n-max") + 1], "2")
        self.assertEqual(health_url, "http://127.0.0.1:8000/health")
        self.assertIsNone(env)

    def test_a100_40_tier(self):
        cfg = resolve_tier_config(vram_gb=42.4, gpu_name="NVIDIA A100-SXM4-40GB")
        self.assertEqual(cfg["tier"], "A100_40GB")
        self.assertEqual(cfg["backend"], "llama")
        self.assertIn("unsloth/Qwen4-35B-A3B-GGUF", cfg["model_ref"])
        self.assertEqual(cfg["context_len"], 65536)

    def test_qwen4_model_keeps_mtp_and_engram_flags(self):
        cfg = resolve_tier_config(vram_gb=23.9, gpu_name="NVIDIA L4")
        self.assertTrue(cfg["is_qwen4"])
        self.assertEqual(cfg["mtp_draft"], 2)
        self.assertTrue(cfg["offload_engram"])
        cmd, _, _ = build_server_command(cfg)
        self.assertIn("--spec-type", cmd)
        self.assertEqual(cmd[cmd.index("--spec-draft-n-max") + 1], "2")
        self.assertIn("per_layer_token_embd=CPU", cmd)

    def test_non_qwen4_model_disables_qwen4_only_flags(self):
        for vram_gb, model_kwarg, model_ref in (
            (23.9, "l4_24_model", "ecogpt/humanizer-mini-27b-GGUF:IQ4_XS"),
            (42.4, "a100_40_model", "ecogpt/humanizer-mini-27b-GGUF:Q5_K_M"),
            (85.0, "a100_80_model", "ecogpt/humanizer-mini-27b-GGUF:Q8_0"),
        ):
            with self.subTest(model_ref=model_ref):
                cfg = resolve_tier_config(
                    vram_gb=vram_gb, gpu_name="Test GPU", **{model_kwarg: model_ref}
                )
                self.assertEqual(cfg["model_ref"], model_ref)
                self.assertFalse(cfg["is_qwen4"])
                self.assertEqual(cfg["mtp_draft"], 0)
                self.assertFalse(cfg["offload_engram"])
                cmd, _, _ = build_server_command(cfg)
                self.assertIn("--jinja", cmd)
                self.assertNotIn("--spec-type", cmd)
                self.assertNotIn("--spec-draft-n-max", cmd)
                self.assertNotIn("--load-mode", cmd)
                self.assertNotIn("per_layer_token_embd=CPU", cmd)

    def test_a100_80_default_llama_and_vllm_parsers(self):
        cfg = resolve_tier_config(vram_gb=85.0, gpu_name="NVIDIA A100-SXM4-80GB")
        self.assertEqual(cfg["tier"], "A100_80GB")
        self.assertEqual(cfg["backend"], "llama")
        self.assertIn("UD-Q8_K_XL", cfg["model_ref"])

        cfg = resolve_tier_config(
            vram_gb=85.0, gpu_name="NVIDIA A100-SXM4-80GB", a100_80_backend="vllm"
        )
        self.assertEqual(cfg["backend"], "vllm")
        cmd, _, _ = build_server_command(cfg)
        self.assertIn("--enable-auto-tool-choice", cmd)
        self.assertIn("qwen4", cmd)
        self.assertIn("--speculative-config", cmd)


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

        yields = list(stream_agent(mock_client, "qwen4-35b", "Compute 6*7", temperature=0.6, top_p=1.0))
        self.assertTrue(len(yields) >= 4)

        # Every streamed emission must monotonically extend the previous string
        for prev, curr in zip(yields, yields[1:]):
            self.assertTrue(curr.startswith(prev), f"Non-monotonic yield:\nPREV: {prev!r}\nCURR: {curr!r}")

        final_text = yields[-1]
        self.assertIn("[Tool Call: `run_python`]", final_text)
        self.assertIn("42", final_text)
        self.assertIn("The answer is 42.", final_text)

    def test_sampling_extras_use_extra_body(self):
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = [iter([_make_chunk(content="ok")])]

        list(
            stream_agent(
                mock_client,
                "qwen4-35b",
                "Hi",
                tools_enabled=False,
                include_memory=False,
                top_k=20,
                min_p=0.01,
                presence_penalty=0.5,
            )
        )

        kwargs = mock_client.chat.completions.create.call_args.kwargs
        self.assertNotIn("top_k", kwargs)
        self.assertNotIn("min_p", kwargs)
        self.assertEqual(kwargs["extra_body"], {"top_k": 20, "min_p": 0.01})
        self.assertEqual(kwargs["presence_penalty"], 0.5)

    def test_fallback_raw_tool_call_parser(self):
        calls = extract_fallback_tool_calls(
            'Sure:\n<tool_call>{"name": "run_bash", "arguments": {"command": "echo hi"}}</tool_call>',
            step_idx=0,
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "run_bash")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"command": "echo hi"})

    def test_qwen4_xml_tool_call_parser(self):
        calls = extract_qwen4_tool_calls(
            '<tool_call>\n<function=run_bash>\n<parameter=command>\necho hi\n</parameter>\n'
            '<parameter=timeout>\n5\n</parameter>\n</function>\n</tool_call>',
            step_idx=1,
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "run_bash")
        self.assertEqual(
            json.loads(calls[0]["function"]["arguments"]), {"command": "echo hi", "timeout": 5}
        )


class TestLauncherNotebook(unittest.TestCase):
    def test_notebook_single_code_cell_parses(self):
        nb_path = REPO_ROOT / "colab_launcher.ipynb"
        self.assertTrue(nb_path.exists())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(code_cells), 1)
        src = "".join(code_cells[0]["source"])
        ast.parse(src)
        self.assertIn("PUBLIC_TUNNEL = False", src)
        self.assertIn("share=PUBLIC_TUNNEL", src)
        self.assertNotIn("share=True", src)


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
            _ = list(stream_agent(mock_client, "qwen4-35b", "Hi", tools_enabled=False))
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
            with patch("qwen4_agent.mcp_hub._run_coro", return_value=fake_mcp_res):
                out = execute_tool_call(
                    "mcp_call",
                    json.dumps({"server": "context7", "tool": "resolve-library-id", "arguments": {"libraryName": "nextjs"}}),
                )
            self.assertEqual(out, "Resolved /vercel/next.js")


class TestCodingHarnessAndSurgicalTools(unittest.TestCase):
    def tearDown(self):
        set_harness_hooks(None)

    def test_edit_grep_glob_and_todo_tools(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "app.py"
            execute_tool_call("write_file", json.dumps({"path": str(p), "content": "def add(a, b):\n    return a - b\n"}))

            # Ambiguous/missing error + exact replacement unified diff
            miss = execute_tool_call(
                "edit_file",
                json.dumps({"path": str(p), "target": "return a * b", "replacement": "return a + b"}),
            )
            self.assertIn("ERROR: Target block not found", miss)

            diff_res = execute_tool_call(
                "edit_file",
                json.dumps({"path": str(p), "target": "    return a - b", "replacement": "    return a + b"}),
            )
            self.assertIn("OK: Edited", diff_res)
            self.assertIn("-    return a - b", diff_res)
            self.assertIn("+    return a + b", diff_res)

            grep_res = execute_tool_call(
                "grep_search",
                json.dumps({"pattern": r"return a \+ b", "path": tmp, "file_glob": "*.py"}),
            )
            self.assertIn("app.py:2:", grep_res)

            glob_res = execute_tool_call("glob_files", json.dumps({"pattern": "**/*.py", "directory": tmp}))
            self.assertIn("app.py", glob_res)

            todo_res = execute_tool_call(
                "todo_write",
                json.dumps({"todos": [{"title": "Fix add()", "status": "completed"}]}),
            )
            self.assertIn("[x] Fix add()", todo_res)

    def test_harness_modes_diff_undo_agents_md_and_compaction(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "AGENTS.md").write_text("Always run pytest before finishing.", encoding="utf-8")
            self.assertIn("Always run pytest", load_project_instructions(tmp_path))

            mock_client = MagicMock()
            cfg = {"tier": "L4_24GB", "backend": "llama", "api_base_url": "http://127.0.0.1:8000/v1", "context_len": 400, "default_temp": 0.6, "default_top_p": 1.0}
            agent = ToolAgent(config=cfg, model_name="qwen4-35b", client=mock_client)

            decisions = []
            harness = CodingHarness(
                agent=agent,
                workdir=tmp_path,
                mode="plan",
                approval_cb=lambda fn, args: decisions.append(fn) or "y",
                auto_compact_ratio=0.75,
            )

            # Plan mode blocks mutating tools
            blocked = harness._guarded_execute("write_file", json.dumps({"path": str(tmp_path / "x.py"), "content": "1"}))
            self.assertIn("BLOCKED (plan mode)", blocked)

            # Ask mode delegates to approval_cb
            _, mode_msg = harness.handle_command("/mode ask")
            self.assertIn("ask", mode_msg)
            allowed = harness._guarded_execute("write_file", json.dumps({"path": str(tmp_path / "x.py"), "content": "v1\n"}))
            self.assertIn("OK: Wrote", allowed)
            self.assertEqual(decisions, ["write_file"])

            # Edit then inspect /diff and revert via /undo
            harness.handle_command("/mode auto")
            harness._guarded_execute(
                "edit_file",
                json.dumps({"path": str(tmp_path / "x.py"), "target": "v1", "replacement": "v2"}),
            )
            _, diff_out = harness.handle_command("/diff")
            self.assertIn("before/x.py (new file)", diff_out)
            self.assertIn("+v2", diff_out)

            _, undo1 = harness.handle_command("/undo")
            self.assertIn("Reverted", undo1)
            self.assertEqual((tmp_path / "x.py").read_text(encoding="utf-8"), "v1\n")

            _, undo2 = harness.handle_command("/undo")
            self.assertIn("removed newly created file", undo2)
            self.assertFalse((tmp_path / "x.py").exists())

            # Compaction summarizes older turns while keeping the last 4 messages verbatim
            harness.history = [
                {"role": "user", "content": f"old user msg {i} " + ("x" * 200)}
                if i % 2 == 0
                else {"role": "assistant", "content": f"old bot msg {i}"}
                for i in range(8)
            ]
            mock_client.chat.completions.create.return_value = types.SimpleNamespace(
                choices=[types.SimpleNamespace(message=types.SimpleNamespace(content="Summarized prior work."))]
            )
            _, cmp_out = harness.handle_command("/compact")
            self.assertIn("Compacted 4 older messages", cmp_out)
            self.assertIn("Summarized prior work.", cmp_out)
            self.assertIn("[Compacted Summary:", cmp_out)
            self.assertEqual(len(harness.history), 5)
            self.assertIn("[COMPACTED SESSION SUMMARY]", harness.history[0]["content"])

            # Streaming /compact yields live chunks and exposes full summary output
            harness.history = [
                {"role": "user", "content": f"turn {i} " + ("y" * 240)}
                if i % 2 == 0
                else {"role": "assistant", "content": f"reply {i}"}
                for i in range(6)
            ]
            mock_client.chat.completions.create.return_value = iter([
                _make_chunk(reasoning="Reviewing prior edits"),
                _make_chunk(content="- Kept goal A\n"),
                _make_chunk(content="- Updated x.py"),
            ])
            streamed_compact = list(harness.stream_turn("/compact focus on edits"))
            self.assertGreaterEqual(len(streamed_compact), 3)
            self.assertIn("[Thinking]", streamed_compact[-1])
            self.assertIn("- Kept goal A", streamed_compact[-1])
            self.assertIn("[/Compacted Summary]", streamed_compact[-1])
            self.assertEqual(len(harness.history), 5)
            self.assertIn("- Kept goal A\n- Updated x.py", harness.history[0]["content"])

    def test_loop_guard_flags_repeated_failing_tool_call(self):
        round1 = [_make_chunk(tool_calls=[{"index": 0, "id": "tc1", "name": "read_file", "arguments": '{"path": "/nope"}'}])]
        round2 = [_make_chunk(tool_calls=[{"index": 0, "id": "tc2", "name": "read_file", "arguments": '{"path": "/nope"}'}])]
        round3 = [_make_chunk(content="Stopped retrying.")]

        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = [iter(round1), iter(round2), iter(round3)]

        yields = list(stream_agent(mock_client, "qwen4-35b", "Read /nope", include_memory=False))
        self.assertIn("Loop Guard", yields[-1])


class TestCustomWebWorkbench(unittest.TestCase):
    def tearDown(self):
        set_harness_hooks(None)

    def test_http_ui_status_command_sse_and_ask_approval(self):
        with tempfile.TemporaryDirectory() as tmp:
            mock_client = MagicMock()
            round1 = [_make_chunk(tool_calls=[{"index": 0, "id": "tc1", "name": "run_python", "arguments": '{"code": "6 * 7"}'}])]
            round2 = [_make_chunk(content="42 confirmed.")]
            mock_client.chat.completions.create.side_effect = [iter(round1), iter(round2)]

            cfg = {
                "tier": "L4_24GB",
                "backend": "llama",
                "api_base_url": "http://127.0.0.1:8000/v1",
                "context_len": 32768,
                "default_temp": 0.6,
                "default_top_p": 1.0,
            }
            agent = ToolAgent(config=cfg, model_name="qwen4-35b", client=mock_client)
            harness = CodingHarness(agent=agent, workdir=tmp, mode="auto")
            harness.auto_save_sessions = False
            srv = create_web_server(agent=agent, harness=harness, host="127.0.0.1", port=0, quiet=True)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()

            try:
                base = f"http://127.0.0.1:{port}"
                head_req = urllib.request.Request(f"{base}/", method="HEAD")
                with urllib.request.urlopen(head_req) as hresp:
                    self.assertEqual(hresp.status, 200)
                    self.assertEqual(hresp.headers.get("Connection"), "close")

                opt_req = urllib.request.Request(f"{base}/", method="OPTIONS")
                with urllib.request.urlopen(opt_req) as oresp:
                    self.assertEqual(oresp.status, 204)

                with urllib.request.urlopen(f"{base}/favicon.ico") as fresp:
                    self.assertEqual(fresp.status, 204)

                html = urllib.request.urlopen(f"{base}/").read().decode("utf-8")
                self.assertIn("Qwen 4", html)

                st = json.loads(urllib.request.urlopen(f"{base}/api/status").read().decode("utf-8"))
                self.assertEqual(st["tier"], "L4_24GB")
                self.assertEqual(st["mode"], "auto")

                cmd_req = urllib.request.Request(
                    f"{base}/api/command",
                    data=json.dumps({"command": "/mode ask"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                cmd_res = json.loads(urllib.request.urlopen(cmd_req).read().decode("utf-8"))
                self.assertEqual(cmd_res["status"]["mode"], "ask")

                chat_req = urllib.request.Request(
                    f"{base}/api/chat",
                    data=json.dumps({"message": "Run 6*7", "tools_enabled": True}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                events = []
                with urllib.request.urlopen(chat_req, timeout=10) as resp:
                    for raw_line in resp:
                        line = raw_line.decode("utf-8").strip()
                        if not line.startswith("data: "):
                            continue
                        ev = json.loads(line[6:])
                        events.append(ev)
                        if ev["type"] == "approval":
                            app_req = urllib.request.Request(
                                f"{base}/api/approve",
                                data=json.dumps({"id": ev["id"], "decision": "y"}).encode("utf-8"),
                                headers={"Content-Type": "application/json"},
                                method="POST",
                            )
                            urllib.request.urlopen(app_req, timeout=5).read()

                types_seen = [e["type"] for e in events]
                self.assertIn("approval", types_seen)
                self.assertIn("done", types_seen)
                chunk_events = [e for e in events if e["type"] == "chunk"]
                final_chunk = chunk_events[-1]["text"]
                self.assertIn("42 confirmed.", final_chunk)
                self.assertGreater(chunk_events[-1]["est_tokens"], 0)
                self.assertEqual(chunk_events[-1]["context_len"], 32768)
                self.assertIn("live_tok_per_s", chunk_events[-1])
                self.assertIn("live_ttft_s", chunk_events[-1])
                self.assertIn("completion_tokens", chunk_events[-1])
                done_event = [e for e in events if e["type"] == "done"][-1]
                self.assertIn("ttft_s", done_event["stats"])
                self.assertIn("tok_per_s", done_event["stats"])

                # Reload hydration: /api/status preserves user & assistant transcript + stats for reload
                st_after = json.loads(urllib.request.urlopen(f"{base}/api/status").read().decode("utf-8"))
                self.assertFalse(st_after["is_busy"])
                self.assertTrue(any(m["role"] == "user" and "Run 6*7" in m["text"] for m in st_after["messages"]))
                assistant_msgs = [m for m in st_after["messages"] if m["role"] == "assistant" and "42 confirmed." in m["text"]]
                self.assertTrue(assistant_msgs)
                self.assertIn("ttft_s", assistant_msgs[-1]["stats"])
                self.assertIn("tok_per_s", assistant_msgs[-1]["stats"])

                # /clear resets display transcript on server cleanly
                clr_req = urllib.request.Request(
                    f"{base}/api/command",
                    data=json.dumps({"command": "/clear"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                clr_res = json.loads(urllib.request.urlopen(clr_req).read().decode("utf-8"))
                self.assertEqual(clr_res["status"]["messages"], [])
            finally:
                srv.shutdown()
                srv.server_close()

    def test_followup_queue_runs_next_turn_without_erasing(self):
        import requests

        html = (REPO_ROOT / "src" / "qwen4_agent" / "web_ui.html").read_text(encoding="utf-8")
        self.assertIn("queueFollowup", html)
        self.assertIn("renderQueueStrip", html)
        self.assertIn("cancelQueuedFollowup", html)
        self.assertIn("next_turn", html)

        with tempfile.TemporaryDirectory() as tmp:
            mock_client = MagicMock()
            round1_tc = [_make_chunk(tool_calls=[{"index": 0, "id": "tc1", "name": "run_python", "arguments": '{"code": "2 + 2"}'}])]
            round1_final = [_make_chunk(content="Turn 1 done.")]
            round2_followup = [_make_chunk(content="Follow-up answered and resuming prior task.")]
            mock_client.chat.completions.create.side_effect = [
                iter(round1_tc),
                iter(round1_final),
                iter(round2_followup),
            ]

            cfg = {
                "tier": "L4_24GB",
                "backend": "llama",
                "api_base_url": "http://127.0.0.1:8000/v1",
                "context_len": 32768,
                "default_temp": 0.6,
                "default_top_p": 1.0,
            }
            agent = ToolAgent(config=cfg, model_name="qwen4-35b", client=mock_client)
            harness = CodingHarness(agent=agent, workdir=tmp, mode="ask")
            harness.auto_save_sessions = False
            srv = create_web_server(agent=agent, harness=harness, host="127.0.0.1", port=0, quiet=True)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()

            try:
                base = f"http://127.0.0.1:{port}"
                events: list[dict] = []
                resp = requests.post(
                    f"{base}/api/chat",
                    json={"message": "Start Turn 1", "tools_enabled": True},
                    stream=True,
                    timeout=10,
                )
                for raw_line in resp.iter_lines():
                    if not raw_line:
                        continue
                    line = raw_line.decode("utf-8").strip()
                    if not line.startswith("data: "):
                        continue
                    ev = json.loads(line[6:])
                    events.append(ev)
                    if ev["type"] == "approval":
                        # While Turn 1 is paused/active, queue two follow-ups and cancel one
                        q1 = requests.post(f"{base}/api/queue", json={"message": "Quick follow-up", "tools_enabled": False}, timeout=5).json()
                        q2 = requests.post(f"{base}/api/queue", json={"message": "Cancel me", "tools_enabled": False}, timeout=5).json()
                        self.assertEqual(len(q2["queued"]), 2)
                        c_res = requests.post(f"{base}/api/queue/cancel", json={"id": q2["queued"][1]["id"]}, timeout=5).json()
                        self.assertEqual(len(c_res["queued"]), 1)
                        self.assertEqual(c_res["queued"][0]["id"], q1["id"])
                        requests.post(f"{base}/api/approve", json={"id": ev["id"], "decision": "y"}, timeout=5)

                ev_types = [e["type"] for e in events]
                self.assertIn("next_turn", ev_types)
                self.assertEqual(ev_types.count("done"), 2)

                st_after = requests.get(f"{base}/api/status", timeout=5).json()
                self.assertFalse(st_after["is_busy"])
                self.assertEqual(st_after["queued_followups"], [])
                texts = [m["text"] for m in st_after["messages"]]
                self.assertTrue(any("Start Turn 1" in x for x in texts))
                self.assertTrue(any("Turn 1 done." in x for x in texts))
                self.assertTrue(any("Quick follow-up" in x for x in texts))
                self.assertTrue(any("Follow-up answered" in x for x in texts))

                # Queued follow-up prompt includes continuity hint so the model resumes prior work
                followup_call_msgs = mock_client.chat.completions.create.call_args_list[2].kwargs["messages"]
                self.assertIn("[QUEUED FOLLOW-UP]", followup_call_msgs[-1]["content"])
            finally:
                srv.shutdown()
                srv.server_close()

    def test_kv_cache_prefix_stable_and_tool_pruning(self):
        import os
        from qwen4_agent.tools import get_active_tool_schemas, set_session_todos

        prev_servers = MCP_HUB.servers
        try:
            MCP_HUB.servers = {}
            with patch.dict(os.environ, {}, clear=False):
                for k in ("SSH_HOSTS_JSON", "SSH_HOSTS", "DISCORD_BOT_TOKEN", "DISCORD_TOKEN", "JELLYFIN_URL", "JELLYFIN_API_KEY", "JELLYFIN_TOKEN"):
                    os.environ.pop(k, None)
                with patch("qwen4_agent.world.get_secret", return_value=None), \
                     patch("qwen4_agent.world._has_playwright", return_value=False), \
                     patch("qwen4_agent.world._detect_browser_binary", return_value=None), \
                     patch("qwen4_agent.world.shutil.which", return_value=None):
                    pruned = get_active_tool_schemas()
                    pruned_names = {s["function"]["name"] for s in pruned}
                    self.assertLess(len(pruned_names), len(TOOL_SCHEMAS))
                    for hidden in ("ssh_exec", "discord_send", "jellyfin_query", "render_blender_preview", "web_preview", "mcp_call"):
                        self.assertNotIn(hidden, pruned_names)
                    self.assertIn("run_python", pruned_names)

                with patch.dict(
                    os.environ,
                    {
                        "SSH_HOSTS_JSON": '{"deck": "deck@1.2.3.4"}',
                        "DISCORD_BOT_TOKEN": "tok",
                        "JELLYFIN_URL": "https://jf.example",
                        "JELLYFIN_API_KEY": "jfkey",
                    },
                    clear=False,
                ), patch("qwen4_agent.world._has_playwright", return_value=True):
                    expanded_names = {s["function"]["name"] for s in get_active_tool_schemas()}
                    for active in ("ssh_exec", "discord_send", "jellyfin_query", "render_blender_preview", "web_preview"):
                        self.assertIn(active, expanded_names)

            # Verify system prompt & tool schemas stay byte-identical across turns even when todos & mode change
            with tempfile.TemporaryDirectory() as tmp:
                mock_client = MagicMock()
                mock_client.chat.completions.create.side_effect = [
                    iter([_make_chunk(content="Turn 1 reply.")]),
                    iter([_make_chunk(content="Turn 2 reply.")]),
                ]
                cfg = {"tier": "L4_24GB", "backend": "llama", "api_base_url": "http://127.0.0.1:8000/v1", "context_len": 32768, "default_temp": 0.6, "default_top_p": 1.0}
                agent = ToolAgent(config=cfg, model_name="qwen4-35b", client=mock_client)
                harness = CodingHarness(agent=agent, workdir=tmp, mode="auto")
                harness.auto_save_sessions = False

                set_session_todos([{"title": "Step A", "status": "in_progress"}])
                _ = list(harness.stream_turn("First task"))

                set_session_todos([{"title": "Step A", "status": "completed"}, {"title": "Step B", "status": "in_progress"}])
                harness.mode = "plan"
                _ = list(harness.stream_turn("Second task"))

                call1 = mock_client.chat.completions.create.call_args_list[0].kwargs
                call2 = mock_client.chat.completions.create.call_args_list[1].kwargs
                self.assertEqual(call1["messages"][0], call2["messages"][0])
                self.assertEqual(call1["tools"], call2["tools"])
                self.assertNotIn("[ACTIVE TASK CHECKLIST]", call2["messages"][0]["content"])
                self.assertIn("[ACTIVE TASK CHECKLIST]", call2["messages"][-1]["content"])
                self.assertIn("Mode: `plan`", call2["messages"][-1]["content"])
        finally:
            set_session_todos([])
            MCP_HUB.servers = prev_servers

    def test_intelligence_upgrades_edit_truncation_masking_and_verify_gate(self):
        from qwen4_agent.agent import _mask_stale_tool_results
        from qwen4_agent.tools import _truncate

        # 1. Head+tail truncation preserves both start and trailing failure summary
        long_out = "HEAD_MARKER\n" + ("x" * 9000) + "\nTAIL_ERROR_MARKER"
        clipped = _truncate(long_out, limit=1000)
        self.assertIn("HEAD_MARKER", clipped)
        self.assertIn("TAIL_ERROR_MARKER", clipped)
        self.assertIn("truncated", clipped)

        # 1b. Per-line clipping prevents a single huge minified line from swallowing the rest of read_file/grep_search
        with tempfile.TemporaryDirectory() as tmp:
            big = Path(tmp) / "huge_line.php"
            huge_line = "utm_medium=abc&" * 1200 + "TARGET_SINK_TOKEN" + "&utm_source=xyz" * 400
            big.write_text(f"<?php\n{huge_line}\nfunction important_after_huge_line() {{}}\n", encoding="utf-8")
            rf = execute_tool_call("read_file", json.dumps({"path": str(big), "start_line": 1, "end_line": 10}))
            self.assertIn("line clipped:", rf)
            self.assertIn("3: function important_after_huge_line()", rf)
            self.assertLess(len(rf), 2000)

            gs = execute_tool_call("grep_search", json.dumps({"pattern": "TARGET_SINK_TOKEN", "path": str(big)}))
            self.assertIn("TARGET_SINK_TOKEN", gs)
            self.assertLess(len(gs), 500)

        # 2. edit_file whitespace-relaxed fallback + automatic diagnostics
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "calc.py"
            p.write_text("class Calc:\n    def add(self, a, b):\n        return a - b\n", encoding="utf-8")

            # Missing leading indentation on target still matches uniquely & preserves indentation
            edit_ok = execute_tool_call(
                "edit_file",
                json.dumps({
                    "path": str(p),
                    "target": "def add(self, a, b):\n    return a - b",
                    "replacement": "def add(self, a, b):\n    return a + b",
                }),
            )
            self.assertIn("OK: Edited", edit_ok)
            self.assertIn("[diagnostics] 0 issues", edit_ok)
            self.assertIn("        return a + b", p.read_text(encoding="utf-8"))

            # Broken syntax triggers automatic [syntax] diagnostics right inside edit_file output
            edit_bad = execute_tool_call(
                "edit_file",
                json.dumps({
                    "path": str(p),
                    "target": "def add(self, a, b):",
                    "replacement": "def add(self, a, b)",
                }),
            )
            self.assertIn("[syntax]", edit_bad)

            # 3. Verification gate catches unfixed syntax error before CodingHarness finishes
            round1 = [_make_chunk(tool_calls=[{"index": 0, "id": "t1", "name": "write_file", "arguments": json.dumps({"path": str(p), "content": "def broken(:\n    pass\n"})}])]
            round2 = [_make_chunk(content="Done!")]  # Model tries to finish with syntax error
            round3 = [_make_chunk(tool_calls=[{"index": 0, "id": "t2", "name": "write_file", "arguments": json.dumps({"path": str(p), "content": "def fixed():\n    return 1\n"})}])]
            round4 = [_make_chunk(content="Fixed syntax and verified.")]

            mock_client = MagicMock()
            mock_client.chat.completions.create.side_effect = [
                iter(round1),
                iter(round2),
                iter(round3),
                iter(round4),
            ]
            cfg = {"tier": "L4_24GB", "backend": "llama", "api_base_url": "http://127.0.0.1:8000/v1", "context_len": 32768, "default_temp": 0.6, "default_top_p": 1.0}
            agent = ToolAgent(config=cfg, model_name="qwen4-35b", client=mock_client)
            harness = CodingHarness(agent=agent, workdir=tmp, mode="auto")
            harness.auto_save_sessions = False
            out = list(harness.stream_turn("Write broken.py"))[-1]
            self.assertIn("Fixed syntax and verified.", out)
            self.assertEqual(mock_client.chat.completions.create.call_count, 4)
            nudge_msgs = mock_client.chat.completions.create.call_args_list[2].kwargs["messages"]
            self.assertTrue(any("[VERIFICATION GATE]" in str(m.get("content", "")) for m in nudge_msgs))

        # 4. Stale tool-result masking triggers only when char_budget is exceeded
        msgs = [{"role": "system", "content": "sys"}]
        for i in range(6):
            msgs.append({"role": "tool", "name": "read_file", "content": f"line0_{i}\n" + ("a" * 6000)})
        _mask_stale_tool_results(msgs, keep_recent_tools=2, char_budget=15000)
        self.assertIn("omitted", msgs[1]["content"])
        self.assertGreater(len(msgs[-1]["content"]), 5000)

    def test_whitebox_wp_and_npm_audit_tools_and_mode(self):
        import io
        import tarfile
        import zipfile
        from qwen4_agent.audit import _safe_extract_zip
        from qwen4_agent.tools import _normalize_fetch_url

        # GitHub blob URLs auto-normalize to raw.githubusercontent.com
        self.assertEqual(
            _normalize_fetch_url("https://github.com/org/repo/blob/main/index.js"),
            "https://raw.githubusercontent.com/org/repo/main/index.js",
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # 1. WordPress plugin PHP static scan + PHP code_outline
            wp_dir = tmp_path / "wp_sample"
            wp_dir.mkdir()
            plugin_php = wp_dir / "sample-plugin.php"
            plugin_php.write_text(
                "<?php\n"
                "add_action('wp_ajax_nopriv_export_data', 'handle_export');\n"
                "register_rest_route('demo/v1', '/items', ['methods' => 'GET', 'permission_callback' => '__return_true']);\n"
                "register_block_type('demo/card', ['render_callback' => 'render_card']);\n"
                "class DemoHandler {\n"
                "    public static function handle_export() {\n"
                "        global $wpdb;\n"
                "        $id = $_GET['id'];\n"
                "        $wpdb->get_results(\"SELECT * FROM wp_posts WHERE ID = $id\");\n"
                "        update_option($opt_name, $_POST['val']);\n"
                "        wp_set_auth_cookie($user_id);\n"
                "        move_uploaded_file($_FILES['f']['tmp_name'], $dst);\n"
                "        return maybe_unserialize($_POST['blob']);\n"
                "    }\n"
                "}\n",
                encoding="utf-8",
            )
            wp_scan = execute_tool_call("audit_scan_code", json.dumps({"path": str(wp_dir), "ecosystem": "wordpress", "use_semgrep": False}))
            self.assertIn("WP_UNAUTH_AJAX", wp_scan)
            self.assertIn("WP_REST_PERMISSION", wp_scan)
            self.assertIn("WP_SQL_UNPREPARED", wp_scan)
            self.assertIn("WP_FILE_UPLOAD", wp_scan)
            self.assertIn("WP_AUTH_OR_PRIV_SINK", wp_scan)
            self.assertIn("WP_ARBITRARY_OPTION_OR_META", wp_scan)
            self.assertIn("[BLOCK_TYPE]", wp_scan)
            self.assertIn("PHP_DESERIALIZE", wp_scan)

            php_outline = execute_tool_call("code_outline", json.dumps({"path": str(plugin_php)}))
            self.assertIn("DemoHandler", php_outline)
            self.assertIn("handle_export", php_outline)
            self.assertIn("add_action", php_outline)

            # 2. npm package JS static scan
            npm_dir = tmp_path / "npm_sample"
            npm_dir.mkdir()
            (npm_dir / "package.json").write_text(
                json.dumps({"name": "demo-pkg", "version": "1.0.0", "main": "index.js", "scripts": {"postinstall": "node setup.js"}}),
                encoding="utf-8",
            )
            (npm_dir / "index.js").write_text(
                "const { execSync } = require('child_process');\n"
                "function mergeDeep(target, src) {\n"
                "  for (const k in src) { target[k] = src[k]; }\n"
                "}\n"
                "function run(arg) { return execSync(`ls ${arg}`); }\n"
                "function render(el, html) { el.innerHTML = html; }\n",
                encoding="utf-8",
            )
            npm_scan = execute_tool_call("audit_scan_code", json.dumps({"path": str(npm_dir), "ecosystem": "npm", "use_semgrep": False}))
            self.assertIn("NPM_LIFECYCLE_SCRIPT", npm_scan)
            self.assertIn("JS_CMD_EXEC", npm_scan)
            self.assertIn("JS_HTML_XSS", npm_scan)
            self.assertIn("JS_DYNAMIC_PROP_ASSIGN", npm_scan)

            # 3. Safe ZIP fetch + Zip-Slip rejection
            bad_zip = io.BytesIO()
            with zipfile.ZipFile(bad_zip, "w") as zf:
                zf.writestr("../../evil.txt", "nope")
            with self.assertRaises(ValueError):
                _safe_extract_zip(bad_zip.getvalue(), tmp_path / "out_bad")

            good_zip = io.BytesIO()
            with zipfile.ZipFile(good_zip, "w") as zf:
                zf.writestr("demo-plug/demo-plug.php", "<?php // ok\n")
            meta_resp = MagicMock(status_code=200)
            meta_resp.raise_for_status.return_value = None
            meta_resp.json.return_value = {
                "name": "Demo Plug",
                "version": "2.1.0",
                "active_installs": 10000,
                "download_link": "https://downloads.wordpress.org/plugin/demo-plug.2.1.0.zip",
            }
            zip_resp = MagicMock(status_code=200, content=good_zip.getvalue())
            zip_resp.raise_for_status.return_value = None
            with patch("qwen4_agent.audit.requests.get", side_effect=[meta_resp, zip_resp]):
                wp_fetch = execute_tool_call("audit_fetch_wp_plugin", json.dumps({"slug": "demo-plug", "dest_dir": str(tmp_path / "wp_dl")}))
            self.assertIn("OK: Extracted WordPress plugin", wp_fetch)
            self.assertTrue((tmp_path / "wp_dl" / "demo-plug" / "demo-plug.php").exists())

            # Safe npm tarball fetch
            good_tgz = io.BytesIO()
            with tarfile.open(fileobj=good_tgz, mode="w:gz") as tf:
                payload = b'{"name":"demo-npm","version":"1.0.0"}'
                info = tarfile.TarInfo("package/package.json")
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))
            npm_meta = MagicMock(status_code=200)
            npm_meta.raise_for_status.return_value = None
            npm_meta.json.return_value = {
                "name": "demo-npm",
                "version": "1.0.0",
                "dist": {"tarball": "https://registry.npmjs.org/demo-npm/-/demo-npm-1.0.0.tgz"},
            }
            npm_tb = MagicMock(status_code=200, content=good_tgz.getvalue())
            npm_tb.raise_for_status.return_value = None
            with patch("qwen4_agent.audit.requests.get", side_effect=[npm_meta, npm_tb]):
                npm_fetch = execute_tool_call("audit_fetch_npm_package", json.dumps({"package": "demo-npm", "dest_dir": str(tmp_path / "npm_dl")}))
            self.assertIn("OK: Extracted npm package", npm_fetch)
            self.assertTrue((tmp_path / "npm_dl" / "package" / "package.json").exists())

            # 4. /mode audit & /audit injects guidance into turn_context (preserving static system prompt)
            mock_client = MagicMock()
            mock_client.chat.completions.create.return_value = iter([_make_chunk(content="Audit complete.")])
            cfg = {"tier": "L4_24GB", "backend": "llama", "api_base_url": "http://127.0.0.1:8000/v1", "context_len": 32768, "default_temp": 0.6, "default_top_p": 1.0}
            agent = ToolAgent(config=cfg, model_name="qwen4-35b", client=mock_client)
            harness = CodingHarness(agent=agent, workdir=tmp_path, mode="auto")
            harness.auto_save_sessions = False
            _, audit_cmd_out = harness.handle_command(f"/audit {wp_dir}")
            self.assertEqual(harness.mode, "audit")
            self.assertIn("WP_UNAUTH_AJAX", audit_cmd_out)

            _ = list(harness.stream_turn("Verify the findings"))
            sent_msgs = mock_client.chat.completions.create.call_args.kwargs["messages"]
            self.assertNotIn("WHITE-BOX OSS SECURITY AUDIT MODE", sent_msgs[0]["content"])
            self.assertIn("WHITE-BOX OSS SECURITY AUDIT MODE", sent_msgs[-1]["content"])


class TestAdvancedHarnessCapabilities(unittest.TestCase):
    def setUp(self):
        self._orig_repo_dir = MEMORY_CONFIG.repo_dir

    def tearDown(self):
        configure_memory(repo_dir=self._orig_repo_dir)
        set_harness_hooks(None)

    def test_background_process_lifecycle(self):
        start_out = execute_tool_call(
            "bg_start",
            json.dumps({"command": "python3 -c \"import time; print('bg_ready', flush=True); time.sleep(5)\"", "name": "worker"}),
        )
        self.assertIn("OK: Started", start_out)
        task_id = start_out.split("`")[1]
        try:
            import time as _time

            _time.sleep(0.25)
            logs_out = execute_tool_call("bg_logs", json.dumps({"task_id": task_id, "tail_lines": 20}))
            self.assertIn("bg_ready", logs_out)
            status_out = execute_tool_call("bg_status", "{}")
            self.assertIn(task_id, status_out)
        finally:
            stop_out = execute_tool_call("bg_stop", json.dumps({"task_id": task_id}))
            self.assertIn("Stopped", stop_out)

    def test_ast_code_intel_outline_refs_and_diagnostics(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "mod.py"
            p.write_text(
                "class Alpha:\n    def run_job(self, count: int) -> int:\n        return count + 1\n\nx = Alpha().run_job(3)\n",
                encoding="utf-8",
            )
            outline = execute_tool_call("code_outline", json.dumps({"path": str(p)}))
            self.assertIn("class Alpha", outline)
            self.assertIn("def run_job(self, count) -> int", outline)

            refs = execute_tool_call("code_references", json.dumps({"symbol": "run_job", "directory": tmp}))
            self.assertIn("[Definitions]", refs)
            self.assertIn("[References]", refs)

            clean_diag = execute_tool_call("code_diagnostics", json.dumps({"path": tmp}))
            self.assertIn("0 diagnostics", clean_diag)

            bad = Path(tmp) / "broken.py"
            bad.write_text("def oops(:\n    pass\n", encoding="utf-8")
            bad_diag = execute_tool_call("code_diagnostics", json.dumps({"path": str(bad)}))
            self.assertIn("[syntax]", bad_diag)

    def test_semantic_memory_search_and_session_save_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / ".git").mkdir()
            configure_memory(repo_dir=tmp_path, auto_sync=False)
            execute_tool_call("memory_write", json.dumps({"content": "Deploy targets SteamOS handheld via scp.", "topic": "infra", "sync": False}))
            execute_tool_call("memory_write", json.dumps({"content": "Favorite editor font is JetBrains Mono.", "topic": "prefs", "sync": False}))

            search_res = execute_tool_call("memory_search", json.dumps({"query": "handheld deploy scp"}))
            self.assertIn("infra.md", search_res)
            self.assertIn("SteamOS", search_res)

            cfg = {"tier": "L4", "backend": "llama", "api_base_url": "http://127.0.0.1:8000/v1", "context_len": 32768, "default_temp": 0.6, "default_top_p": 1.0}
            h1 = CodingHarness(agent=ToolAgent(cfg, "qwen4-35b", client=MagicMock()), workdir=tmp_path)
            h1.history = [{"role": "user", "content": "remember deploy"}, {"role": "assistant", "content": "saved"}]
            execute_tool_call("todo_write", json.dumps({"todos": [{"title": "Ship v2", "status": "in_progress"}]}))
            _, saved_msg = h1.handle_command("/save demo_sess")
            self.assertIn("Saved session `demo_sess`", saved_msg)

            h2 = CodingHarness(agent=ToolAgent(cfg, "qwen4-35b", client=MagicMock()), workdir=tmp_path)
            _, res_msg = h2.handle_command("/resume demo_sess")
            self.assertIn("Resumed `demo_sess`", res_msg)
            self.assertEqual(len(h2.history), 2)
            _, todo_out = h2.handle_command("/todo")
            self.assertIn("Ship v2", todo_out)

    def test_vision_view_image_and_telemetry_and_eval_suite(self):
        import base64

        png_1x1 = base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+X2ZkAAAAASUVORK5CYII="
        )
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "dot.png"
            img_path.write_bytes(png_1x1)

            round1 = [_make_chunk(tool_calls=[{"index": 0, "id": "v1", "name": "view_image", "arguments": json.dumps({"path": str(img_path)})}])]
            round2 = [_make_chunk(content="It is a 1x1 pixel image.")]
            mock_client = MagicMock()
            mock_client.chat.completions.create.side_effect = [iter(round1), iter(round2)]

            stats = {}
            yields = list(
                stream_agent(
                    mock_client,
                    "qwen4-35b",
                    "Inspect this image",
                    images=[str(img_path)],
                    include_memory=False,
                    stats_out=stats,
                )
            )
            self.assertIn("1x1 pixel", yields[-1])
            self.assertGreaterEqual(stats["elapsed_s"], 0.0)
            self.assertGreater(stats["tok_per_s"], 0.0)
            self.assertGreater(stats["completion_tokens"], 0)
            # Confirm multimodal image_url was attached in second call's messages
            second_msgs = mock_client.chat.completions.create.call_args_list[1].kwargs["messages"]
            has_img_url = any(
                isinstance(m.get("content"), list)
                and any(part.get("type") == "image_url" for part in m["content"])
                for m in second_msgs
            )
            self.assertTrue(has_img_url)

            # Eval quick suite verification
            from qwen4_agent.evals import run_eval_suite

            eval_r1 = [_make_chunk(tool_calls=[{"index": 0, "id": "e1", "name": "run_python", "arguments": '{"code": "sum(n for n in range(2,200) if all(n%d for d in range(2,n)))"}'}])]
            eval_r2 = [_make_chunk(content="The sum is 4227.")]
            eval_client = MagicMock()
            eval_client.chat.completions.create.side_effect = [iter(eval_r1), iter(eval_r2)]
            eval_agent = ToolAgent(
                {"tier": "L4", "backend": "llama", "api_base_url": "http://127.0.0.1:8000/v1", "context_len": 32768, "default_temp": 0.6, "default_top_p": 1.0},
                "qwen4-35b",
                client=eval_client,
            )
            score = run_eval_suite(eval_agent, quick=True)
            self.assertEqual(score["passed"], 1)
            self.assertEqual(score["total"], 1)

    def test_ssh_hosts_and_exec_uses_ephemeral_key(self):
        import os

        with patch.dict(
            os.environ,
            {
                "SSH_HOSTS_JSON": json.dumps({"deck": {"host": "192.168.1.50", "user": "deck", "port": 2222}}),
                "SSH_PRIVATE_KEY": "-----BEGIN OPENSSH PRIVATE KEY-----\\nFAKEKEY\\n-----END OPENSSH PRIVATE KEY-----",
            },
        ):
            hosts_txt = execute_tool_call("ssh_hosts", "{}")
            self.assertIn("deck (secret SSH_HOSTS_JSON)", hosts_txt)
            self.assertIn("secret_key=set", hosts_txt)

            captured = {}

            def _fake_run(cmd, **kwargs):
                captured["cmd"] = cmd
                idx = cmd.index("-i")
                key_path = Path(cmd[idx + 1])
                captured["key_existed_during_call"] = key_path.exists()
                captured["key_path"] = key_path
                return types.SimpleNamespace(returncode=0, stdout="steamdeck\n", stderr="")

            with patch("qwen4_agent.proc_ssh.subprocess.run", side_effect=_fake_run):
                res = execute_tool_call("ssh_exec", json.dumps({"host": "deck", "command": "hostname"}))

            self.assertIn("steamdeck", res)
            self.assertTrue(captured["key_existed_during_call"])
            self.assertFalse(captured["key_path"].exists())  # Cleaned up immediately after call
            self.assertIn("deck@192.168.1.50", captured["cmd"])
            self.assertIn("2222", captured["cmd"])

    def test_finish_reason_length_warns_and_history_strips_thinking(self):
        # Simulate model hitting max_tokens mid-thinking without producing answer or tool_call
        chunk1 = _make_chunk(reasoning="Very deep reasoning that gets cut off")
        chunk1.choices[0].finish_reason = "length"
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = iter([chunk1])

        out = list(stream_agent(mock_client, "qwen4-35b", "Solve hard task", max_tokens=2048, include_memory=False))[-1]
        self.assertIn("Truncated at max_tokens=2048", out)

        # Verify CodingHarness strips [Thinking]...[/Thinking] from stored history
        turn1 = [
            _make_chunk(reasoning="Internal chain of thought"),
            _make_chunk(content="Clean final answer."),
        ]
        mock_client.chat.completions.create.return_value = iter(turn1)
        cfg = {"tier": "L4", "backend": "llama", "api_base_url": "http://127.0.0.1:8000/v1", "context_len": 32768, "default_temp": 0.6, "default_top_p": 1.0}
        h = CodingHarness(agent=ToolAgent(cfg, "qwen4-35b", client=mock_client))
        h.auto_save_sessions = False
        _ = list(h.stream_turn("Hi", tools_enabled=False))
        self.assertEqual(h.history[-1]["content"], "Clean final answer.")
        self.assertNotIn("[Thinking]", h.history[-1]["content"])

    def test_web_ui_stacked_layout_and_sidebar_invariants(self):
        html = (REPO_ROOT / "src" / "qwen4_agent" / "web_ui.html").read_text(encoding="utf-8")
        self.assertIn("parseAgentBlocks", html)
        self.assertIn("renderStackedBlocks", html)
        self.assertIn("deriveActivityReport", html)
        self.assertIn("activityStatus", html)
        self.assertIn("userToggled", html)
        self.assertIn("max-height: 520px;", html)
        self.assertIn("renderMarkdownChunk", html)
        self.assertIn("formatInlineMd", html)
        self.assertIn("compact-block", html)
        self.assertIn("Compacted Summary", html)
        self.assertIn("streamChatRequest", html)
        self.assertIn("visual-block", html)
        self.assertIn("Visual Feedback:", html)
        self.assertIn("runCommand('/world')", html)
        self.assertIn("runCommand('/reflect')", html)
        self.assertIn("<table>", html)
        self.assertIn("min-height: 0;", html)
        self.assertIn("display: block;", html)
        self.assertNotIn("text-transform: uppercase", html)

    def test_public_tunnel_verifies_url_and_falls_back(self):
        from qwen4_agent.ui import _extract_localhost_run_url, _start_public_tunnel, _verify_url_reachable

        self.assertIsNone(_extract_localhost_run_url("To set up and manage custom domains go to https://admin.localhost.run/"))
        self.assertIsNone(_extract_localhost_run_url("create a free tunnel at https://localhost.run/docs/faq"))
        self.assertEqual(
            _extract_localhost_run_url("2270c2be92b250.app.lhr.life tunneled with tls termination, https://2270c2be92b250.app.lhr.life"),
            "https://2270c2be92b250.app.lhr.life",
        )

        html_resp = MagicMock(status_code=200, headers={"Content-Type": "text/html; charset=utf-8"})
        json_resp = MagicMock(status_code=200, headers={"Content-Type": "application/json; charset=utf-8"})
        with patch("qwen4_agent.ui.requests.get", side_effect=[html_resp, json_resp]):
            self.assertTrue(_verify_url_reachable("https://ok.lhr.life", timeout_s=3.0))

        fake_cf = MagicMock()
        fake_cf.poll.return_value = None
        fake_lhr = MagicMock()
        fake_lhr.poll.return_value = None
        fake_pinggy = MagicMock()
        fake_pinggy.poll.return_value = None

        # Prefer Pinggy over localhost.run when Cloudflare fails verification
        with patch("qwen4_agent.ui._start_cloudflared_tunnel", return_value=(fake_cf, "https://dead.trycloudflare.com")), \
             patch("qwen4_agent.ui._verify_url_stable", return_value=False), \
             patch("qwen4_agent.ui._start_pinggy_tunnel", return_value=(fake_pinggy, "https://ok.free.pinggy.net")) as m_pinggy, \
             patch("qwen4_agent.ui._start_localhost_run_tunnel", return_value=(fake_lhr, "https://ok.lhr.life")) as m_lhr:
            prov: list[str] = []
            proc, url = _start_public_tunnel(7860, settle_s=0.0, provider_out=prov)

        fake_cf.terminate.assert_called_once()
        m_pinggy.assert_called_once()
        m_lhr.assert_not_called()
        self.assertEqual(url, "https://ok.free.pinggy.net")
        self.assertIs(proc, fake_pinggy)
        self.assertEqual(prov, ["pinggy"])

        # Only fall back to localhost.run when both Cloudflare and Pinggy fail
        fake_cf2 = MagicMock()
        fake_cf2.poll.return_value = None
        with patch("qwen4_agent.ui._start_cloudflared_tunnel", return_value=(fake_cf2, "https://dead.trycloudflare.com")), \
             patch("qwen4_agent.ui._verify_url_stable", return_value=False), \
             patch("qwen4_agent.ui._start_pinggy_tunnel", return_value=(None, None)), \
             patch("qwen4_agent.ui._start_localhost_run_tunnel", return_value=(fake_lhr, "https://ok.lhr.life")):
            prov2: list[str] = []
            proc2, url2 = _start_public_tunnel(7860, settle_s=0.0, provider_out=prov2)

        fake_cf2.terminate.assert_called_once()
        self.assertEqual(url2, "https://ok.lhr.life")
        self.assertIs(proc2, fake_lhr)
        self.assertEqual(prov2, ["localhost.run"])

    def test_launch_ui_colab_links_secret_caching_and_relative_api_paths(self):
        import requests
        from qwen4_agent.memory import clear_secret_cache
        from qwen4_agent.ui import launch_ui, stop_ui

        html = (REPO_ROOT / "src" / "qwen4_agent" / "web_ui.html").read_text(encoding="utf-8")
        self.assertIn('fetch("api/status")', html)
        self.assertIn('fetch("api/command"', html)
        self.assertIn('fetch("api/approve"', html)
        self.assertIn('fetch("api/chat"', html)
        self.assertIn("formatTelemetryStats", html)
        self.assertIn("msg-stats", html)

        fake_output = types.SimpleNamespace(
            eval_js=MagicMock(return_value="https://mock-proxy.colab.googleusercontent.com/"),
            serve_kernel_port_as_iframe=MagicMock(),
        )
        userdata_calls: list[str] = []

        class _FakeUserdata:
            @staticmethod
            def get(key: str):
                userdata_calls.append(key)
                return ""

        fake_colab = types.ModuleType("google.colab")
        fake_colab.output = fake_output
        fake_colab.userdata = _FakeUserdata
        fake_google = types.ModuleType("google")
        fake_google.colab = fake_colab

        cfg = {"tier": "L4_24GB", "backend": "llama", "api_base_url": "http://127.0.0.1:8000/v1", "context_len": 32768, "default_temp": 0.6, "default_top_p": 1.0}
        agent = ToolAgent(cfg, "qwen4-35b", client=MagicMock())
        harness = CodingHarness(agent=agent, mode="auto")
        harness.auto_save_sessions = False

        clear_secret_cache()
        try:
            with patch.dict(sys.modules, {"google": fake_google, "google.colab": fake_colab}), \
                 patch("qwen4_agent.ui._start_public_tunnel", return_value=(None, "https://mock.trycloudflare.com")):
                info = launch_ui(agent, harness=harness, share=True, port=0, block=False)
                self.assertEqual(info["public_url"], "https://mock.trycloudflare.com")
                self.assertEqual(info["colab_proxy_url"], "https://mock-proxy.colab.googleusercontent.com/")
                fake_output.serve_kernel_port_as_iframe.assert_not_called()

                calls_after_launch = len(userdata_calls)
                self.assertGreater(calls_after_launch, 0)

                # Subsequent HTTP /api/status requests in worker threads must hit cache with 0 userdata IPCs
                for _ in range(3):
                    r = requests.get(f"{info['local_url']}/api/status", timeout=2)
                    self.assertEqual(r.status_code, 200)
                self.assertEqual(len(userdata_calls), calls_after_launch)
        finally:
            stop_ui()
            clear_secret_cache()

    def test_workbench_health_endpoint_204_headers_and_500_guard(self):
        import requests
        from qwen4_agent.ui import create_web_server

        cfg = {"tier": "L4_24GB", "backend": "llama", "api_base_url": "http://127.0.0.1:8000/v1", "context_len": 32768, "default_temp": 0.6, "default_top_p": 1.0}
        agent = ToolAgent(cfg, "qwen4-35b", client=MagicMock())
        harness = CodingHarness(agent=agent, mode="auto")
        harness.auto_save_sessions = False
        srv = create_web_server(agent=agent, harness=harness, host="127.0.0.1", port=0, quiet=True)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        base = f"http://127.0.0.1:{port}"
        try:
            for path in ("/api/health", "/api/health/", "/healthz"):
                r = requests.get(f"{base}{path}", timeout=2)
                self.assertEqual(r.status_code, 200)
                self.assertEqual(r.json(), {"ok": True, "service": "qwen4-workbench"})

            # RFC 9110: 204 responses must not include Content-Length or Content-Type
            for method, path in (("OPTIONS", "/api/status"), ("GET", "/favicon.ico")):
                r = requests.request(method, f"{base}{path}", timeout=2)
                self.assertEqual(r.status_code, 204)
                self.assertNotIn("Content-Length", r.headers)
                self.assertNotIn("Content-Type", r.headers)

            # Handler exceptions return JSON 500 rather than dropping socket
            with patch("qwen4_agent.ui.build_status_payload", side_effect=RuntimeError("boom")):
                r = requests.get(f"{base}/api/status", timeout=2)
                self.assertEqual(r.status_code, 500)
                self.assertIn("boom", r.json()["error"])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_verify_url_reachable_strict_json_404_fallback_and_dead_proc(self):
        from qwen4_agent.ui import _is_dns_error, _verify_url_reachable

        self.assertTrue(_is_dns_error("ConnectionError: Failed to resolve ([Errno -2] Name or service not known)"))
        self.assertFalse(_is_dns_error("HTTP 530 (text/html)"))

        # Dead process aborts immediately with reason
        dead_proc = MagicMock(returncode=255)
        dead_proc.poll.return_value = 255
        reasons: list[str] = []
        with patch("qwen4_agent.ui.requests.get") as mget:
            self.assertFalse(_verify_url_reachable("https://dead.lhr.life", timeout_s=5.0, proc=dead_proc, reason_out=reasons))
        mget.assert_not_called()
        self.assertIn("exited with code 255", reasons[0])

        # Invalid JSON body rejected; 404 on /api/health falls back to /api/status; Pinggy header sent
        bad_json = MagicMock(status_code=200, headers={"Content-Type": "application/json"}, text="not-json")
        not_found = MagicMock(status_code=404, headers={"Content-Type": "application/json"}, text="{}")
        ok_status = MagicMock(status_code=200, headers={"Content-Type": "application/json"}, text='{"mode":"auto"}')
        with patch("qwen4_agent.ui.requests.get", side_effect=[bad_json, not_found, ok_status]) as mget:
            self.assertTrue(_verify_url_reachable("https://ok.a.free.pinggy.link", timeout_s=5.0))
        called_urls = [c.args[0] for c in mget.call_args_list]
        self.assertEqual(
            called_urls,
            [
                "https://ok.a.free.pinggy.link/api/health",
                "https://ok.a.free.pinggy.link/api/health",
                "https://ok.a.free.pinggy.link/api/status",
            ],
        )
        self.assertEqual(mget.call_args_list[0].kwargs["headers"]["X-Pinggy-No-Screen"], "1")

    def test_cloudflared_flags_wait_registered_and_retry(self):
        import io
        from qwen4_agent.ui import _start_cloudflared_tunnel

        cmds: list[list[str]] = []

        def _fake_popen(cmd, **kwargs):
            cmds.append(cmd)
            p = MagicMock()
            if len(cmds) == 1:
                p.stdout = io.StringIO("ERR failed to connect\n")
                p.poll.return_value = 1
                p.returncode = 1
            else:
                p.stdout = io.StringIO(
                    "INF Your quick Tunnel has been created! https://good-test.trycloudflare.com\n"
                    "INF Registered tunnel connection connIndex=0 protocol=http2\n"
                )
                p.poll.return_value = None
                p.returncode = None
            return p

        with patch("qwen4_agent.ui._ensure_cloudflared_binary", return_value="/usr/local/bin/cloudflared"), \
             patch("qwen4_agent.ui.subprocess.Popen", side_effect=_fake_popen), \
             patch("qwen4_agent.ui._wait_for_public_dns", return_value=True) as mdns:
            proc, url = _start_cloudflared_tunnel(7860, timeout_s=2.0, register_grace_s=2.0, attempts=2)

        self.assertIsNotNone(proc)
        self.assertEqual(url, "https://good-test.trycloudflare.com")
        self.assertEqual(len(cmds), 2)
        self.assertIn("--config", cmds[1])
        self.assertIn("/dev/null", cmds[1])
        self.assertIn("--edge-ip-version", cmds[1])
        self.assertIn("4", cmds[1])
        self.assertIn("--protocol", cmds[1])
        self.assertIn("http2", cmds[1])
        mdns.assert_called_once_with("good-test.trycloudflare.com", timeout_s=8.0)

    def test_localhost_run_ansi_port_443_fallback_and_pinggy_domains(self):
        import io
        from qwen4_agent.ui import (
            _extract_localhost_run_url,
            _extract_pinggy_url,
            _start_localhost_run_tunnel,
        )

        self.assertEqual(
            _extract_localhost_run_url("\x1b[32mabc123.lhr.life tunneled, https://abc123.lhr.life\x1b[0m"),
            "https://abc123.lhr.life",
        )
        self.assertEqual(
            _extract_localhost_run_url("xyz.lhr.rocks tunneled https://xyz.lhr.rocks"),
            "https://xyz.lhr.rocks",
        )
        self.assertEqual(
            _extract_pinggy_url("\x1b[33mhttps://foo-123.a.free.pinggy.link\x1b[0m"),
            "https://foo-123.a.free.pinggy.link",
        )
        self.assertEqual(_extract_pinggy_url("https://bar.free.pinggy.link"), "https://bar.free.pinggy.link")
        self.assertIsNone(_extract_pinggy_url("https://pinggy.io/docs"))

        cmds: list[list[str]] = []

        def _fake_popen(cmd, **kwargs):
            cmds.append(cmd)
            p = MagicMock()
            if "-p" not in cmd:
                p.stdout = io.StringIO("ssh: connect to host localhost.run port 22: Connection timed out\n")
                p.poll.return_value = 255
            else:
                p.stdout = io.StringIO("abc999.lhr.life tunneled with tls termination, https://abc999.lhr.life\n")
                p.poll.return_value = None
            return p

        with patch("qwen4_agent.ui.shutil.which", return_value="/usr/bin/ssh"), \
             patch("qwen4_agent.ui.subprocess.Popen", side_effect=_fake_popen), \
             patch("qwen4_agent.ui._verify_url_reachable", return_value=True):
            proc, url = _start_localhost_run_tunnel(7860, timeout_s=2.0, settle_s=0.0)

        self.assertIsNotNone(proc)
        self.assertEqual(url, "https://abc999.lhr.life")
        self.assertEqual(len(cmds), 2)
        self.assertIn("-F", cmds[0])
        self.assertIn("/dev/null", cmds[0])
        self.assertIn("ExitOnForwardFailure=yes", cmds[0])
        self.assertIn("ServerAliveInterval=15", cmds[0])
        self.assertIn("ServerAliveCountMax=3", cmds[0])
        self.assertIn("TCPKeepAlive=yes", cmds[0])
        self.assertIn("IPQoS=none", cmds[0])
        self.assertIn("443", cmds[1])

    def test_verify_url_stable_spaced_double_check_and_disconnect_detection(self):
        from qwen4_agent.ui import _is_hard_tunnel_failure, _is_ssh_disconnect_line, _verify_url_stable

        self.assertTrue(_is_hard_tunnel_failure("HTTP 502 (text/html)"))
        self.assertTrue(_is_hard_tunnel_failure("HTTP 200 tunnel disconnected page"))
        self.assertTrue(_is_hard_tunnel_failure("tunnel process exited with code 255"))
        self.assertFalse(_is_hard_tunnel_failure("ReadTimeout: timed out"))
        self.assertTrue(_is_ssh_disconnect_line("This tunnel isn't connected"))
        self.assertTrue(_is_ssh_disconnect_line("client_loop: send disconnect: Broken pipe"))

        ok_json = MagicMock(status_code=200, headers={"Content-Type": "application/json"}, text='{"ok":true}')
        bad_502 = MagicMock(
            status_code=502,
            headers={"Content-Type": "text/html"},
            text="<html>This tunnel isn't connected</html>",
        )
        live_proc = MagicMock()
        live_proc.poll.return_value = None

        # Passes only when both spaced probes return 200 JSON, and sends no-cache + Connection: close
        sleeps: list[float] = []
        with patch("qwen4_agent.ui.requests.get", side_effect=[ok_json, ok_json]) as mget, \
             patch("qwen4_agent.ui.time.sleep", side_effect=lambda s: sleeps.append(s)):
            self.assertTrue(_verify_url_stable("https://good.trycloudflare.com", settle_s=0.02, proc=live_proc))
        self.assertEqual(mget.call_count, 2)
        for call in mget.call_args_list:
            hdrs = call.kwargs["headers"]
            self.assertEqual(hdrs["Cache-Control"], "no-cache")
            self.assertEqual(hdrs["Connection"], "close")
            self.assertEqual(hdrs["X-Pinggy-No-Screen"], "1")

        # Rejects flaky tunnel that passes probe 1 then serves 502 / "This tunnel isn't connected" on probe 2
        reasons: list[str] = []
        with patch("qwen4_agent.ui.requests.get", side_effect=[ok_json, bad_502]) as mget2:
            self.assertFalse(
                _verify_url_stable("https://flaky.lhr.life", settle_s=0.01, proc=live_proc, reason_out=reasons)
            )
        self.assertEqual(mget2.call_count, 2)
        self.assertIn("second check failed", reasons[0])
        self.assertIn("502", reasons[0])

        # Aborts immediately during stability wait when process dies
        dying_proc = MagicMock(returncode=255)
        dying_proc.poll.side_effect = [None, 255]
        reasons2: list[str] = []
        with patch("qwen4_agent.ui.requests.get", return_value=ok_json) as mget3:
            self.assertFalse(
                _verify_url_stable("https://dying.lhr.life", settle_s=0.5, proc=dying_proc, reason_out=reasons2)
            )
        self.assertEqual(mget3.call_count, 1)
        self.assertIn("during stability wait", reasons2[0])

        # Aborts when SSH reader signals disconnect
        disc_ev = threading.Event()
        disc_ev.set()
        reasons3: list[str] = []
        with patch("qwen4_agent.ui.requests.get", return_value=ok_json):
            self.assertFalse(
                _verify_url_stable(
                    "https://disc.lhr.life",
                    settle_s=0.0,
                    proc=live_proc,
                    disconnected_event=disc_ev,
                    reason_out=reasons3,
                )
            )
        self.assertIn("disconnect", reasons3[0])

    def test_ssh_tunnel_cmd_keepalive_and_pinggy_cleanup_ownership(self):
        from qwen4_agent.ui import _ssh_tunnel_cmd, _start_pinggy_tunnel, _get_active_web

        cmd = _ssh_tunnel_cmd(
            ssh_port=443,
            remote_spec="0:127.0.0.1:7860",
            target="free@a.pinggy.io",
            key_path=Path("/tmp/k"),
            batch_mode=False,
        )
        for tok in (
            "-F",
            "/dev/null",
            "-p",
            "443",
            "ServerAliveInterval=15",
            "ServerAliveCountMax=3",
            "TCPKeepAlive=yes",
            "IPQoS=none",
            "ExitOnForwardFailure=yes",
        ):
            self.assertIn(tok, cmd)
        self.assertNotIn("BatchMode=yes", cmd)

        # Pinggy retries attempt 2, verifies twice, and passes cleanup to caller cleanup_out
        seen_cmds: list[list[str]] = []
        cleanup_calls: list[Any] = []
        active = _get_active_web()
        prev_cleanups = list(active.get("cleanup") or [])

        read_counts: dict[int, int] = {}

        def _fake_openpty():
            return (101, 102)

        def _fake_read(fd, n):
            idx = len(seen_cmds)
            count = read_counts.get(idx, 0)
            read_counts[idx] = count + 1
            if count > 0:
                return b""
            if idx == 1:
                return b"connection closed\n"
            return b"https://retry-ok.a.free.pinggy.link\n"

        def _fake_popen(c, **kwargs):
            seen_cmds.append(c)
            p = MagicMock()
            p.poll.return_value = 1 if len(seen_cmds) == 1 else None
            p.returncode = 1 if len(seen_cmds) == 1 else None
            return p

        with patch("qwen4_agent.ui.shutil.which", return_value="/usr/bin/ssh"), \
             patch("qwen4_agent.ui.subprocess.run"), \
             patch("pty.openpty", side_effect=_fake_openpty), \
             patch("qwen4_agent.ui.select.select", side_effect=lambda r, w, x, t: (r, [], [])), \
             patch("qwen4_agent.ui.os.read", side_effect=_fake_read), \
             patch("qwen4_agent.ui.os.close"), \
             patch("qwen4_agent.ui.subprocess.Popen", side_effect=_fake_popen), \
             patch("qwen4_agent.ui._verify_url_stable", return_value=True) as mstable:
            proc, url = _start_pinggy_tunnel(7860, timeout_s=1.0, attempts=2, settle_s=0.0, cleanup_out=cleanup_calls)

        self.assertIsNotNone(proc)
        self.assertEqual(url, "https://retry-ok.a.free.pinggy.link")
        self.assertEqual(len(seen_cmds), 2)
        self.assertIn("ServerAliveInterval=15", seen_cmds[1])
        mstable.assert_called_once()
        self.assertEqual(len(cleanup_calls), 1)
        self.assertEqual(active.get("cleanup"), prev_cleanups)
        # Invoke cleanup twice to ensure idempotency
        cleanup_calls[0]()
        cleanup_calls[0]()

    def test_tunnel_supervisor_auto_restarts_dead_and_502_and_stops_cleanly(self):
        from qwen4_agent.ui import _TunnelSupervisor, _get_active_web

        active = _get_active_web()
        old_proc = MagicMock(returncode=None)
        old_proc.poll.return_value = None
        new_proc = MagicMock(returncode=None)
        new_proc.poll.return_value = None
        old_cleaned: list[bool] = []
        restarted_events: list[tuple[str | None, str | None]] = []

        sup = _TunnelSupervisor(
            port=7860,
            proc=old_proc,
            public_url="https://old.lhr.life",
            provider="localhost.run",
            cleanups=[lambda: old_cleaned.append(True)],
            check_interval_s=60.0,
            fail_threshold=2,
            on_restart=lambda u, p: restarted_events.append((u, p)),
        )

        # Single soft timeout does NOT restart (fail_threshold=2)
        def _soft_fail(*args, **kwargs):
            kwargs["reason_out"].append("ReadTimeout: temporary glitch")
            return False

        with patch("qwen4_agent.ui._verify_url_reachable", side_effect=_soft_fail), \
             patch("qwen4_agent.ui._start_public_tunnel") as mstart:
            self.assertTrue(sup.check_once())
        mstart.assert_not_called()
        self.assertEqual(sup.consecutive_failures, 1)

        # Hard 502 triggers immediate restart, cleans up old proc + cleanups, updates _ACTIVE_WEB
        def _hard_502(*args, **kwargs):
            kwargs["reason_out"].append("HTTP 502 tunnel disconnected (text/html)")
            return False

        def _fake_start_tunnel(port, *, provider_out=None, cleanup_out=None):
            if provider_out is not None:
                provider_out.append("cloudflared")
            return new_proc, "https://fresh.trycloudflare.com"

        with patch("qwen4_agent.ui._verify_url_reachable", side_effect=_hard_502), \
             patch("qwen4_agent.ui._start_public_tunnel", side_effect=_fake_start_tunnel):
            self.assertFalse(sup.check_once())

        old_proc.terminate.assert_called_once()
        self.assertEqual(old_cleaned, [True])
        self.assertEqual(sup.restart_count, 1)
        self.assertEqual(sup.public_url, "https://fresh.trycloudflare.com")
        self.assertEqual(sup.provider, "cloudflared")
        self.assertIs(active["tunnel"], new_proc)
        self.assertEqual(active["public_url"], "https://fresh.trycloudflare.com")
        self.assertEqual(active["tunnel_provider"], "cloudflared")
        self.assertEqual(restarted_events, [("https://fresh.trycloudflare.com", "cloudflared")])

        # Dead process triggers immediate restart
        new_proc.poll.return_value = 255
        new_proc.returncode = 255
        proc3 = MagicMock(returncode=None)
        proc3.poll.return_value = None

        def _fake_start_tunnel_2(port, *, provider_out=None, cleanup_out=None):
            if provider_out is not None:
                provider_out.append("pinggy")
            return proc3, "https://backup.a.free.pinggy.link"

        with patch("qwen4_agent.ui._start_public_tunnel", side_effect=_fake_start_tunnel_2):
            self.assertFalse(sup.check_once())
        self.assertEqual(sup.restart_count, 2)
        self.assertEqual(sup.public_url, "https://backup.a.free.pinggy.link")
        self.assertEqual(sup.provider, "pinggy")

        # Race safety: stopping while restart is in flight terminates new tunnel without installing it
        race_proc = MagicMock(returncode=None)
        race_proc.poll.return_value = None
        race_cleaned: list[bool] = []

        def _slow_restart_stopped(port, *, provider_out=None, cleanup_out=None):
            sup._stop_event.set()
            if provider_out is not None:
                provider_out.append("cloudflared")
            if cleanup_out is not None:
                cleanup_out.append(lambda: race_cleaned.append(True))
            return race_proc, "https://discard.trycloudflare.com"

        with patch("qwen4_agent.ui._start_public_tunnel", side_effect=_slow_restart_stopped):
            self.assertFalse(sup._restart("forced test"))
        race_proc.terminate.assert_called_once()
        self.assertEqual(race_cleaned, [True])
        self.assertNotEqual(active["public_url"], "https://discard.trycloudflare.com")
        sup.stop()

    def test_launch_ui_colab_iframe_fallback_port_bind_and_proxy_norm(self):
        import socket
        from qwen4_agent.memory import clear_secret_cache
        from qwen4_agent.ui import _find_free_port, _get_active_web, _normalize_proxy_url, launch_ui, stop_ui

        self.assertEqual(_find_free_port(0), 0)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied:
            occupied.bind(("127.0.0.1", 0))
            occupied.listen(1)
            busy_port = occupied.getsockname()[1]
            chosen = _find_free_port(busy_port, host="127.0.0.1")
            self.assertNotEqual(chosen, busy_port)

        self.assertEqual(_normalize_proxy_url(" https://abc.prod.r.colab.dev "), "https://abc.prod.r.colab.dev/")
        self.assertIsNone(_normalize_proxy_url("not-a-url"))
        self.assertIs(_get_active_web(), _get_active_web())

        fake_output = types.SimpleNamespace(
            eval_js=MagicMock(return_value="https://mock-proxy.prod.r.colab.dev"),
            serve_kernel_port_as_iframe=MagicMock(),
        )
        fake_colab = types.ModuleType("google.colab")
        fake_colab.output = fake_output
        fake_google = types.ModuleType("google")
        fake_google.colab = fake_colab

        cfg = {"tier": "L4_24GB", "backend": "llama", "api_base_url": "http://127.0.0.1:8000/v1", "context_len": 32768, "default_temp": 0.6, "default_top_p": 1.0}
        agent = ToolAgent(cfg, "qwen4-35b", client=MagicMock())
        harness = CodingHarness(agent=agent, mode="auto")
        harness.auto_save_sessions = False

        clear_secret_cache()
        try:
            with patch.dict(sys.modules, {"google": fake_google, "google.colab": fake_colab}), \
                 patch("qwen4_agent.ui._start_public_tunnel", return_value=(None, None)):
                info = launch_ui(agent, harness=harness, share=True, port=0, block=False)
                self.assertIsNone(info["public_url"])
                self.assertTrue(info["iframe_shown"])
                self.assertEqual(info["colab_proxy_url"], "https://mock-proxy.prod.r.colab.dev/")
                fake_output.serve_kernel_port_as_iframe.assert_called_once_with(
                    info["port"], width="100%", height="780"
                )
        finally:
            stop_ui()
            clear_secret_cache()

        html = (REPO_ROOT / "src" / "qwen4_agent" / "web_ui.html").read_text(encoding="utf-8")
        self.assertIn("if (!res.ok)", html)

    def test_launch_ui_defaults_to_colab_iframe_and_no_public_tunnel(self):
        import io
        from contextlib import redirect_stdout
        from qwen4_agent.memory import clear_secret_cache
        from qwen4_agent.ui import launch_ui, stop_ui

        fake_output = types.SimpleNamespace(
            eval_js=MagicMock(return_value="https://mock-proxy.prod.r.colab.dev"),
            serve_kernel_port_as_iframe=MagicMock(),
        )
        fake_colab = types.ModuleType("google.colab")
        fake_colab.output = fake_output
        fake_google = types.ModuleType("google")
        fake_google.colab = fake_colab

        cfg = {"tier": "L4_24GB", "backend": "llama", "api_base_url": "http://127.0.0.1:8000/v1", "context_len": 32768, "default_temp": 0.6, "default_top_p": 1.0}
        agent = ToolAgent(cfg, "qwen4-35b", client=MagicMock())
        harness = CodingHarness(agent=agent, mode="auto")
        harness.auto_save_sessions = False

        clear_secret_cache()
        try:
            # Default in Colab: inline iframe, public tunnel helper never called.
            buf_colab = io.StringIO()
            with patch.dict(sys.modules, {"google": fake_google, "google.colab": fake_colab}), \
                 patch("qwen4_agent.ui._start_public_tunnel") as mock_tunnel, \
                 redirect_stdout(buf_colab):
                info = launch_ui(agent, harness=harness, port=0, block=False)
                mock_tunnel.assert_not_called()
                self.assertIsNone(info["public_url"])
                self.assertIsNone(info["tunnel_provider"])
                self.assertTrue(info["iframe_shown"])
                self.assertEqual(info["colab_proxy_url"], "https://mock-proxy.prod.r.colab.dev/")
                fake_output.serve_kernel_port_as_iframe.assert_called_once_with(
                    info["port"], width="100%", height="780"
                )
            out_colab = buf_colab.getvalue()
            self.assertIn("inline via Colab iframe", out_colab)
            self.assertNotIn("Public tunnels unreachable", out_colab)
        finally:
            stop_ui()
            clear_secret_cache()

        # Default outside Colab: no public tunnel, local loopback only.
        buf_local = io.StringIO()
        try:
            with patch.dict(sys.modules, {"google.colab": None}), \
                 patch("qwen4_agent.ui._start_public_tunnel") as mock_tunnel, \
                 redirect_stdout(buf_local):
                # Remove google.colab key completely so "google.colab" in sys.modules is False.
                sys.modules.pop("google.colab", None)
                info_local = launch_ui(agent, harness=harness, port=0, block=False)
                mock_tunnel.assert_not_called()
                self.assertIsNone(info_local["public_url"])
                self.assertFalse(info_local["iframe_shown"])
            self.assertIn("Public tunnel disabled", buf_local.getvalue())
        finally:
            stop_ui()

    def test_bootstrap_share_defaults_false_and_cli_opt_in(self):
        import inspect
        from qwen4_agent import bootstrap

        self.assertIs(inspect.signature(bootstrap.run_all).parameters["share"].default, False)

        fake_agent = MagicMock()
        fake_agent.harness = MagicMock()
        with patch.object(bootstrap, "bootstrap_setup", return_value=fake_agent), \
             patch.object(bootstrap, "launch_ui") as mock_launch_ui:
            bootstrap.run_all()
            mock_launch_ui.assert_called_once_with(fake_agent, harness=fake_agent.harness, share=False, debug=False)

        with patch.object(bootstrap, "run_all") as mock_run_all, \
             patch.object(sys, "argv", ["qwen4-bootstrap"]):
            bootstrap.main()
            self.assertFalse(mock_run_all.call_args.kwargs["share"])

        with patch.object(bootstrap, "run_all") as mock_run_all, \
             patch.object(sys, "argv", ["qwen4-bootstrap", "--share"]):
            bootstrap.main()
            self.assertTrue(mock_run_all.call_args.kwargs["share"])

        with patch.object(bootstrap, "run_all") as mock_run_all, \
             patch.object(sys, "argv", ["qwen4-bootstrap", "--no-share"]):
            bootstrap.main()
            self.assertFalse(mock_run_all.call_args.kwargs["share"])

    def test_living_continuity_private_store_profile_facts_journal(self):
        from qwen4_agent.memory import (
            MEMORY_CONFIG,
            configure_memory,
            load_memory_context,
            memory_fact_set,
            memory_journal_add,
            memory_journal_recent,
            memory_profile_get,
            memory_profile_set,
            memory_search,
            memory_sync,
        )

        prev_repo = MEMORY_CONFIG.repo_dir
        prev_custom = MEMORY_CONFIG.custom_memory_dir
        prev_priv = MEMORY_CONFIG.is_private_store
        prev_url = MEMORY_CONFIG.memory_repo_url
        prev_sync = MEMORY_CONFIG.auto_sync
        try:
            with tempfile.TemporaryDirectory() as tmp:
                custom_dir = Path(tmp) / "private_drive_memory"
                cfg = configure_memory(memory_dir=custom_dir, auto_sync=False)
                self.assertTrue(cfg.is_private_store)
                self.assertEqual(cfg.memory_dir, custom_dir.resolve())

                self.assertIn("OK:", memory_profile_set("machines", "deck", "CachyOS workstation", sync=False))
                self.assertIn("CachyOS", memory_profile_get("machines"))

                self.assertIn("Recorded", memory_fact_set("spade_bot_lang", "Python", tags=["discord"], sync=False))
                self.assertIn("Superseded", memory_fact_set("spade_bot_lang", "Python 3.12 + discord.py", tags=["discord"], sync=False))
                facts_data = json.loads((custom_dir / "facts.json").read_text(encoding="utf-8"))
                self.assertEqual(len(facts_data["facts"]["spade_bot_lang"]["history"]), 1)

                self.assertIn(
                    "OK:",
                    memory_journal_add(
                        summary="Wired private memory and world reach bridges.",
                        projects=["colab-qwen4-agent", "Spade-Bot"],
                        decisions=["Use private memory store"],
                        open_threads=["Connect Cloudflare SSH to deck"],
                        sync=False,
                    ),
                )
                self.assertIn("Spade-Bot", memory_journal_recent(limit=3))

                ctx = load_memory_context()
                self.assertIn("PRIVATE", ctx)
                self.assertIn("Living Identity Profile", ctx)
                self.assertIn("Recent Session Continuity", ctx)
                self.assertIn("Active open threads", ctx)
                self.assertIn("Active Living Facts", ctx)

                hit = memory_search("discord.py")
                self.assertIn("facts.json", hit)
                self.assertIn("direct disk/Drive persistence", memory_sync())
        finally:
            MEMORY_CONFIG.repo_dir = prev_repo
            MEMORY_CONFIG.custom_memory_dir = prev_custom
            MEMORY_CONFIG.is_private_store = prev_priv
            MEMORY_CONFIG.memory_repo_url = prev_url
            MEMORY_CONFIG.auto_sync = prev_sync

    def test_world_reach_ssh_proxy_discord_jellyfin(self):
        import os
        from qwen4_agent.proc_ssh import tool_ssh_hosts, tool_ssh_read_file
        from qwen4_agent.world import tool_discord_inspect, tool_discord_send, tool_jellyfin_query, tool_world_status

        hosts_json = json.dumps(
            {
                "deck": {
                    "host": "ssh.deck.example",
                    "user": "deck",
                    "port": 2222,
                    "proxy_command": "cloudflared access ssh --hostname %h",
                    "projects": {"spade_bot": "~/Spade-Bot", "blender": "~/Blender"},
                }
            }
        )
        env_patch = {
            "SSH_HOSTS_JSON": hosts_json,
            "SSH_PRIVATE_KEY": "-----BEGIN OPENSSH PRIVATE KEY-----\nTEST\n-----END OPENSSH PRIVATE KEY-----",
            "DISCORD_BOT_TOKEN": "fake-bot-token",
            "JELLYFIN_URL": "https://jf.example",
            "JELLYFIN_API_KEY": "fake-jf-key",
        }
        with patch.dict(os.environ, env_patch, clear=False):
            hosts_out = tool_ssh_hosts()
            self.assertIn("ProxyCommand", hosts_out)
            self.assertIn("spade_bot=~/Spade-Bot", hosts_out)

            ws = tool_world_status()
            self.assertIn("SSH Reach      : READY", ws)
            self.assertIn("Discord Bridge : READY", ws)
            self.assertIn("Jellyfin Bridge: READY", ws)

            fake_proc = MagicMock(returncode=0, stdout="1: print('hi')\n", stderr="")
            with patch("qwen4_agent.proc_ssh.subprocess.run", return_value=fake_proc) as mrun:
                rf = tool_ssh_read_file("deck", "~/Spade-Bot/bot.py", 1, 10)
                self.assertIn("print('hi')", rf)
                cmd_used = mrun.call_args[0][0]
                self.assertIn("ProxyCommand=cloudflared access ssh --hostname %h", cmd_used)

            mock_resp = MagicMock()
            mock_resp.raise_for_status.return_value = None
            mock_resp.json.return_value = {"username": "SpadeBot", "discriminator": "0", "id": "42"}
            with patch("qwen4_agent.world.requests.get", return_value=mock_resp):
                self.assertIn("SpadeBot", tool_discord_inspect("me"))

            mock_post = MagicMock()
            mock_post.raise_for_status.return_value = None
            mock_post.json.return_value = {"id": "999"}
            with patch("qwen4_agent.world.requests.post", return_value=mock_post):
                self.assertIn("id=999", tool_discord_send("12345", "Hello from Colab"))

            mock_jf = MagicMock()
            mock_jf.raise_for_status.return_value = None
            mock_jf.json.return_value = {"ServerName": "HomeJellyfin", "Version": "10.9.0", "OperatingSystem": "Linux", "Id": "jf1"}
            with patch("qwen4_agent.world.requests.get", return_value=mock_jf):
                self.assertIn("HomeJellyfin", tool_jellyfin_query("status"))

    def test_visual_feedback_artifact_endpoint_and_self_reflection(self):
        import threading
        import requests
        from qwen4_agent.agent import ToolAgent, stream_agent
        from qwen4_agent.feedback import queue_visual_feedback
        from qwen4_agent.harness import CodingHarness
        from qwen4_agent.memory import MEMORY_CONFIG, configure_memory
        from qwen4_agent.telemetry import load_self_knowledge_context, tool_self_log_lesson, tool_self_reflect
        from qwen4_agent.tools import execute_tool_call
        from qwen4_agent.ui import create_web_server

        prev_repo = MEMORY_CONFIG.repo_dir
        prev_custom = MEMORY_CONFIG.custom_memory_dir
        prev_priv = MEMORY_CONFIG.is_private_store
        prev_sync = MEMORY_CONFIG.auto_sync
        try:
            with tempfile.TemporaryDirectory() as tmp:
                configure_memory(repo_dir=tmp, auto_sync=False)
                # 1x1 transparent PNG
                png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
                data_url = f"data:image/png;base64,{png_b64}"
                meta = queue_visual_feedback(data_url, label="Test Render")

                # Verify artifact HTTP endpoint serves raw PNG bytes
                cfg = {"tier": "L4", "backend": "llama", "api_base_url": "http://127.0.0.1:8000/v1", "context_len": 32768, "default_temp": 0.6, "default_top_p": 1.0}
                agent = ToolAgent(cfg, "qwen4-35b", client=MagicMock())
                harness = CodingHarness(agent=agent, mode="auto")
                harness.auto_save_sessions = False
                srv = create_web_server(agent, harness=harness, host="127.0.0.1", port=0, quiet=True)
                port = srv.server_address[1]
                t = threading.Thread(target=srv.serve_forever, daemon=True)
                t.start()
                try:
                    r = requests.get(f"http://127.0.0.1:{port}{meta['url']}", timeout=5)
                    self.assertEqual(r.status_code, 200)
                    self.assertEqual(r.headers.get("Content-Type"), "image/png")
                    self.assertTrue(r.content.startswith(b"\x89PNG"))

                    st = requests.get(f"http://127.0.0.1:{port}/api/status", timeout=5).json()
                    self.assertIn("world", st)
                finally:
                    srv.shutdown()
                    srv.server_close()

                # Verify empirical telemetry + self-reflection + slash commands
                self.assertIn("2", execute_tool_call("run_python", {"code": "1 + 1"}))
                self.assertTrue(execute_tool_call("read_file", {"path": "/nonexistent_xyz_999.txt"}).startswith("ERROR"))
                self.assertIn("OK:", tool_self_log_lesson("visual", "Use web_preview after UI edits", "Verified layout", sync=False))

                report = tool_self_reflect("all")
                self.assertIn("run_python", report)
                self.assertIn("read_file", report)
                self.assertIn("Use web_preview after UI edits", report)

                digest = load_self_knowledge_context()
                self.assertIn("EMPIRICAL SELF-KNOWLEDGE", digest)
                self.assertIn("run_python", digest)

                _, world_cmd_out = harness.handle_command("/world")
                self.assertIn("World Reach & Continuity Status", world_cmd_out)
                _, reflect_cmd_out = harness.handle_command("/reflect")
                self.assertIn("Honest Self-Knowledge", reflect_cmd_out)

                # Verify stream_agent emits [Visual Feedback: ...](/api/artifact/...)
                png_file = Path(tmp) / "frame.png"
                import base64
                png_file.write_bytes(base64.b64decode(png_b64))

                tc_chunk = MagicMock()
                tc_chunk.usage = None
                tc_delta = MagicMock()
                tc_delta.index = 0
                tc_delta.id = "call_vis_1"
                tc_delta.function = MagicMock()
                tc_delta.function.name = "view_image"
                tc_delta.function.arguments = json.dumps({"path": str(png_file)})
                tc_chunk.choices = [MagicMock(finish_reason="tool_calls", delta=MagicMock(reasoning_content="", content="", tool_calls=[tc_delta]))]

                final_chunk = MagicMock()
                final_chunk.usage = None
                final_chunk.choices = [MagicMock(finish_reason="stop", delta=MagicMock(reasoning_content="", content="I can see the rendered PNG.", tool_calls=[]))]

                mock_client = MagicMock()
                mock_client.chat.completions.create.side_effect = [iter([tc_chunk]), iter([final_chunk])]
                chunks = list(stream_agent(mock_client, "qwen4-35b", "Inspect frame", include_memory=False))
                joined = chunks[-1]
                self.assertIn("[Visual Feedback: Image: frame.png](/api/artifact/", joined)
                self.assertIn("I can see the rendered PNG.", joined)
        finally:
            MEMORY_CONFIG.repo_dir = prev_repo
            MEMORY_CONFIG.custom_memory_dir = prev_custom
            MEMORY_CONFIG.is_private_store = prev_priv
            MEMORY_CONFIG.auto_sync = prev_sync


if __name__ == "__main__":
    unittest.main()

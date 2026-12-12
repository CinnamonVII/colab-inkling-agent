"""Offline unit tests for the auto-wired Claude Code interface harness."""

from __future__ import annotations

import json
import os
import socket
import sys
import tempfile
import threading
import types
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

# Lightweight stubs so importing the package works without optional runtime deps.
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

from qwen4_agent.claude_harness import (  # noqa: E402
    LITELLM_MASTER_KEY,
    claude_env,
    discover_served_model,
    probe_context_len,
    seed_claude_config,
    write_claude_settings_env,
    write_litellm_config,
)


class ClaudeHarnessTests(unittest.TestCase):
    def test_claude_env_wires_gateway_and_model_aliases(self):
        base = {"PATH": "/bin", "ANTHROPIC_API_KEY": "real-anthropic-key"}
        env = claude_env("http://127.0.0.1:4000/", context_len=32768, base_env=base)
        self.assertEqual(env["ANTHROPIC_BASE_URL"], "http://127.0.0.1:4000")
        self.assertEqual(env["ANTHROPIC_AUTH_TOKEN"], LITELLM_MASTER_KEY)
        self.assertNotIn("ANTHROPIC_API_KEY", env)
        for key in (
            "ANTHROPIC_MODEL",
            "ANTHROPIC_DEFAULT_SONNET_MODEL",
            "ANTHROPIC_DEFAULT_OPUS_MODEL",
            "ANTHROPIC_DEFAULT_HAIKU_MODEL",
            "ANTHROPIC_SMALL_FAST_MODEL",
        ):
            self.assertEqual(env[key], "qwen4")
        self.assertEqual(env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"], "32768")
        self.assertEqual(env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"], "8192")

    def test_claude_env_omits_context_override_when_unknown(self):
        env = claude_env("http://127.0.0.1:4000", base_env={"PATH": "/bin"})
        self.assertNotIn("CLAUDE_CODE_MAX_CONTEXT_TOKENS", env)

    def test_write_litellm_config_routes_alias_to_local_server(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_litellm_config(
                Path(tmp) / "litellm.yaml",
                model="Qwen4-35B-A3B",
                api_base="http://127.0.0.1:8000/v1",
                max_input_tokens=32768,
            )
            text = path.read_text()
            self.assertIn('model_name: "qwen4"', text)
            self.assertIn('model: "openai/Qwen4-35B-A3B"', text)
            self.assertIn('api_base: "http://127.0.0.1:8000/v1"', text)
            self.assertIn(f'master_key: "{LITELLM_MASTER_KEY}"', text)
            self.assertIn("drop_params: true", text)
            self.assertIn("max_input_tokens: 32768", text)

    def test_write_claude_settings_env_merges_instead_of_clobbering(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "settings.json"
            path.write_text(json.dumps({"env": {"KEEP": "1"}, "theme": "dark"}))
            write_claude_settings_env({"ANTHROPIC_MODEL": "qwen4"}, path=path)
            data = json.loads(path.read_text())
            self.assertEqual(data["env"]["KEEP"], "1")
            self.assertEqual(data["env"]["ANTHROPIC_MODEL"], "qwen4")
            self.assertEqual(data["theme"], "dark")

    def test_seed_claude_config_accepts_trust_for_workspace_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            cfg = home / ".claude.json"
            cfg.write_text(json.dumps({"projects": {"/other": {"hasTrustDialogAccepted": False}}}))
            with patch.dict(os.environ, {"HOME": str(home)}):
                seed_claude_config(home / "workspace")
                data = json.loads(cfg.read_text())
            workspace = str((home / "workspace").resolve())
            self.assertTrue(data["projects"][workspace]["hasTrustDialogAccepted"])
            self.assertFalse(data["projects"]["/other"]["hasTrustDialogAccepted"])
            self.assertTrue(data["hasCompletedOnboarding"])

    def test_discovery_falls_back_when_server_is_down(self):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        base = f"http://127.0.0.1:{port}/v1"
        self.assertEqual(discover_served_model(base, fallback="fallback-model"), "fallback-model")
        self.assertEqual(probe_context_len(base), 0)

    def test_probe_context_len_reads_llamacpp_props(self):
        class Props(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path == "/props":
                    payload = {"default_generation_settings": {"n_ctx": 65536}}
                elif self.path == "/v1/models":
                    payload = {"data": [{"id": "m", "max_model_len": 131072}]}
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                body = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Props)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            base = f"http://127.0.0.1:{server.server_address[1]}/v1"
            self.assertEqual(probe_context_len(base), 65536)
            self.assertEqual(discover_served_model(base), "m")
        finally:
            server.shutdown()
            server.server_close()

    def test_find_free_port_is_bindable(self):
        from qwen4_agent.claude_harness import _find_free_port

        port = _find_free_port()
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", port))


if __name__ == "__main__":
    unittest.main()

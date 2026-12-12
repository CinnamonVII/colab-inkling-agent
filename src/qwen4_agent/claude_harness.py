"""Claude Code CLI as the default interface harness, auto-wired to the local Qwen server.

The custom :class:`qwen4_agent.harness.CodingHarness` is kept as-is and remains
available with ``qwen4 --harness custom`` (and drives the Web Workbench UI).
This module only adds a second front-end: a terminal running Anthropic's
``claude`` CLI against the model served on this VM.

Everything is wired automatically, no manual environment setup:

1. Node.js/npm (apt fallback) and the ``claude`` CLI (``@anthropic-ai/claude-code``).
2. A local LiteLLM proxy that speaks the Anthropic Messages API
   (``/v1/messages``) and forwards to the tier's OpenAI-compatible server.
3. Claude Code environment (base URL, auth token, model aliases, context size).
4. Launch ``claude`` in the workspace (or ``claude -p "<prompt>"``).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_OPENAI_BASE_URL = "http://127.0.0.1:8000/v1"
DEFAULT_PROXY_HOST = "127.0.0.1"
CLAUDE_MODEL_ALIAS = "qwen4"
LITELLM_MASTER_KEY = "sk-qwen4-local"
DEFAULT_CONTEXT_LEN = 32768
MAX_OUTPUT_TOKENS = 8192
CLAUDE_NPM_PACKAGE = "@anthropic-ai/claude-code"
PERMISSION_MODES = ("auto", "acceptEdits", "manual", "dontAsk", "plan", "bypassPermissions")


def _log(message: str) -> None:
    print(f"[claude-harness] {message}", flush=True)


# --------------------------------------------------------------------------- #
# Local Qwen server discovery
# --------------------------------------------------------------------------- #


def discover_served_model(base_url: str = DEFAULT_OPENAI_BASE_URL, fallback: str = "local-model") -> str:
    """Return the model id advertised by the local OpenAI-compatible server."""
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/models", timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8")).get("data", [])
        if data:
            return str(data[0]["id"])
    except Exception:
        pass
    return fallback


def probe_context_len(base_url: str = DEFAULT_OPENAI_BASE_URL) -> int:
    """Best-effort read of the llama.cpp context window (``/props``), 0 when unknown."""
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    for url in (f"{root}/props", f"{root}/api/ps"):
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception:
            continue
        candidates = [
            data.get("default_generation_settings", {}).get("n_ctx") if isinstance(data, dict) else None,
            data.get("n_ctx") if isinstance(data, dict) else None,
        ]
        for value in candidates:
            try:
                if value:
                    return int(value)
            except (TypeError, ValueError):
                continue
    # vLLM / Ollama-style metadata on the models endpoint.
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/models", timeout=5) as resp:
            first = (json.loads(resp.read().decode("utf-8")).get("data") or [{}])[0]
        for key in ("max_model_len", "context_length", "max_context_length"):
            if first.get(key):
                return int(first[key])
    except Exception:
        pass
    return 0


# --------------------------------------------------------------------------- #
# Dependency bootstrapping (Node, Claude Code, LiteLLM)
# --------------------------------------------------------------------------- #


def ensure_node_npm() -> tuple[str, str]:
    """Return ``(node, npm)`` paths, installing Node.js via apt when missing."""
    node, npm = shutil.which("node"), shutil.which("npm")
    if node and npm:
        return node, npm
    _log("Node.js/npm not found, installing with apt-get...")
    apt = shutil.which("apt-get")
    if apt:
        subprocess.run([apt, "update", "-qq"], check=False)
        subprocess.run([apt, "install", "-y", "-qq", "nodejs", "npm"], check=False)
    node, npm = shutil.which("node"), shutil.which("npm")
    if not (node and npm):
        raise RuntimeError(
            "Node.js/npm is required for the Claude Code CLI but could not be installed automatically. "
            "Install Node 18+ (https://nodejs.org) and retry."
        )
    return node, npm


def ensure_claude_cli(npm: str) -> str:
    """Return the ``claude`` executable, installing it globally when missing."""
    claude = shutil.which("claude")
    if claude:
        return claude
    _log(f"Installing Claude Code CLI ({CLAUDE_NPM_PACKAGE})...")
    subprocess.run([npm, "install", "-g", CLAUDE_NPM_PACKAGE], check=True)
    claude = shutil.which("claude")
    if not claude:
        prefix = subprocess.run([npm, "prefix", "-g"], capture_output=True, text=True).stdout.strip()
        candidate = Path(prefix) / "bin" / "claude"
        if candidate.exists():
            claude = str(candidate)
    if not claude:
        raise RuntimeError("Claude Code CLI installed but the `claude` executable was not found on PATH.")
    return claude


def ensure_litellm() -> list[str]:
    """Return the LiteLLM proxy command, pip-installing the proxy extra when missing."""
    try:
        import litellm  # noqa: F401
    except ImportError:
        _log("Installing LiteLLM proxy...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "litellm[proxy]"], check=True)
    exe = shutil.which("litellm")
    if exe:
        return [exe]
    candidate = Path(sys.executable).with_name("litellm")
    if candidate.exists():
        return [str(candidate)]
    return [sys.executable, "-m", "litellm"]


# --------------------------------------------------------------------------- #
# LiteLLM proxy (Anthropic Messages API -> local OpenAI-compatible server)
# --------------------------------------------------------------------------- #


def _find_free_port(host: str = DEFAULT_PROXY_HOST) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def write_litellm_config(
    path: str | Path,
    model: str,
    api_base: str = DEFAULT_OPENAI_BASE_URL,
    model_alias: str = CLAUDE_MODEL_ALIAS,
    master_key: str = LITELLM_MASTER_KEY,
    max_input_tokens: int = 0,
) -> Path:
    """Write a minimal LiteLLM YAML config routing the Claude alias to the local server."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "model_list:",
        f"  - model_name: {json.dumps(model_alias)}",
        "    litellm_params:",
        f"      model: {json.dumps('openai/' + model)}",
        f"      api_base: {json.dumps(api_base.rstrip('/'))}",
        f"      api_key: {json.dumps('sk-no-key')}",
    ]
    if max_input_tokens:
        lines += [
            "    model_info:",
            f"      max_input_tokens: {int(max_input_tokens)}",
            f"      max_output_tokens: {MAX_OUTPUT_TOKENS}",
        ]
    lines += [
        "general_settings:",
        f"  master_key: {json.dumps(master_key)}",
        "litellm_settings:",
        "  drop_params: true",
        "  request_timeout: 3600",
        "  num_retries: 0",
        # Our backend only implements OpenAI chat/completions (no /v1/responses).
        "  use_chat_completions_url_for_anthropic_messages: true",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _tail(path: Path, limit: int = 4000) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")[-limit:]
    except OSError:
        return ""


@dataclass
class ClaudeProxy:
    """Handle for the background LiteLLM proxy process."""

    process: subprocess.Popen
    url: str
    port: int
    config_path: Path
    log_path: Path
    started_here: bool = True

    def stop(self, timeout: float = 10.0) -> None:
        if not self.started_here or self.process.poll() is not None:
            return
        try:
            os.killpg(os.getpgid(self.process.pid), 15)
        except (ProcessLookupError, PermissionError):
            self.process.terminate()
        try:
            self.process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(self.process.pid), 9)
            except (ProcessLookupError, PermissionError):
                self.process.kill()
            self.process.wait(timeout=5)


def start_litellm_proxy(
    model: str,
    api_base: str = DEFAULT_OPENAI_BASE_URL,
    host: str = DEFAULT_PROXY_HOST,
    port: int = 0,
    log_dir: str | Path | None = None,
    startup_timeout: float = 120.0,
    max_input_tokens: int = 0,
) -> ClaudeProxy:
    """Start the proxy in the background and wait until it accepts connections."""
    command = ensure_litellm()
    port = int(port) or _find_free_port(host)
    out_dir = Path(log_dir) if log_dir else Path(tempfile.gettempdir())
    out_dir.mkdir(parents=True, exist_ok=True)
    config_path = write_litellm_config(
        out_dir / "qwen4_litellm_config.yaml",
        model=model,
        api_base=api_base,
        max_input_tokens=max_input_tokens,
    )
    log_path = out_dir / "qwen4_claude_proxy.log"
    log_file = open(log_path, "ab")
    _log(f"Starting LiteLLM proxy on http://{host}:{port} -> {api_base} ({model})")
    process = subprocess.Popen(
        [*command, "--config", str(config_path), "--host", host, "--port", str(port)],
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    log_file.close()  # the child keeps its own descriptor
    deadline = time.time() + startup_timeout
    while time.time() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                f"LiteLLM proxy exited with code {process.returncode}:\n{_tail(log_path)}"
            )
        try:
            with socket.create_connection((host, port), timeout=1):
                break
        except OSError:
            time.sleep(0.5)
    else:
        process.terminate()
        raise RuntimeError(f"LiteLLM proxy did not start within {startup_timeout:.0f}s:\n{_tail(log_path)}")
    _log(f"Proxy ready (log: {log_path})")
    return ClaudeProxy(
        process=process,
        url=f"http://{host}:{port}",
        port=port,
        config_path=config_path,
        log_path=log_path,
    )


# --------------------------------------------------------------------------- #
# Claude Code environment / launch
# --------------------------------------------------------------------------- #


def claude_env(
    proxy_url: str,
    model: str = CLAUDE_MODEL_ALIAS,
    context_len: int = 0,
    base_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build the environment that points Claude Code at the proxy and local model."""
    env = dict(os.environ if base_env is None else base_env)
    # A stale real Anthropic key would take precedence over the gateway token.
    env.pop("ANTHROPIC_API_KEY", None)
    env["ANTHROPIC_BASE_URL"] = proxy_url.rstrip("/")
    env["ANTHROPIC_AUTH_TOKEN"] = LITELLM_MASTER_KEY
    env["ANTHROPIC_MODEL"] = model
    env["ANTHROPIC_DEFAULT_SONNET_MODEL"] = model
    env["ANTHROPIC_DEFAULT_OPUS_MODEL"] = model
    env["ANTHROPIC_DEFAULT_HAIKU_MODEL"] = model
    env["ANTHROPIC_SMALL_FAST_MODEL"] = model  # legacy alias for background tasks
    env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
    env["DISABLE_TELEMETRY"] = "1"
    env["DISABLE_ERROR_REPORTING"] = "1"
    env["DISABLE_AUTOUPDATER"] = "1"
    env["DISABLE_PROMPT_CACHING"] = "1"
    env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(MAX_OUTPUT_TOKENS)
    if context_len:
        env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] = str(int(context_len))
    return env


def seed_claude_config(workdir: str | Path = ".") -> Path:
    """Accept the workspace trust dialog and onboarding once, preserving existing config."""
    path = Path.home() / ".claude.json"
    data: dict = {}
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8") or "{}")
        except json.JSONDecodeError:
            data = {}
    data.setdefault("hasCompletedOnboarding", True)
    projects = data.setdefault("projects", {})
    project = projects.setdefault(str(Path(workdir).expanduser().resolve()), {})
    project.setdefault("hasTrustDialogAccepted", True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return path


def write_claude_settings_env(
    env_overrides: dict[str, str],
    path: str | Path | None = None,
) -> Path:
    """Merge gateway env vars into ``~/.claude/settings.json`` so plain ``claude`` works."""
    settings_path = Path(path) if path else Path.home() / ".claude" / "settings.json"
    data: dict = {}
    if settings_path.exists():
        try:
            data = json.loads(settings_path.read_text(encoding="utf-8") or "{}")
        except json.JSONDecodeError:
            data = {}
    env_block = data.setdefault("env", {})
    env_block.update(env_overrides)
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return settings_path


@dataclass
class ClaudeLaunch:
    """Result of a Claude Code launch (kept for callers that need the proxy handle)."""

    exit_code: int = 0
    proxy: ClaudeProxy | None = None
    env: dict[str, str] = field(default_factory=dict)
    command: list[str] = field(default_factory=list)


def launch_claude_code(
    base_url: str = DEFAULT_OPENAI_BASE_URL,
    model: str = "",
    workdir: str | Path = ".",
    context_len: int = 0,
    prompt: str | None = None,
    permission_mode: str = "auto",
    proxy_port: int = 0,
    prepare_only: bool = False,
    keep_proxy: bool = False,
    seed_config: bool = True,
    extra_args: list[str] | None = None,
    log_dir: str | Path | None = None,
) -> ClaudeLaunch:
    """Install, wire and launch Claude Code against the local Qwen server."""
    workspace = Path(workdir).expanduser().resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    if not model:
        model = discover_served_model(base_url, fallback="")
        if not model:
            raise RuntimeError(
                f"No model server reachable at {base_url}. Start the Colab launcher cell "
                "(or `qwen4-bootstrap`) first, then retry."
            )
    context_len = int(context_len) or probe_context_len(base_url) or DEFAULT_CONTEXT_LEN
    _, npm = ensure_node_npm()
    claude = ensure_claude_cli(npm)
    proxy = start_litellm_proxy(
        model=model,
        api_base=base_url,
        port=proxy_port,
        log_dir=log_dir,
        max_input_tokens=context_len,
    )
    env = claude_env(proxy.url, model=CLAUDE_MODEL_ALIAS, context_len=context_len)
    command = [claude]
    if prompt is not None:
        command += ["-p", prompt]
    else:
        command += ["--permission-mode", permission_mode]
    command += list(extra_args or [])

    if seed_config:
        seed_claude_config(workspace)

    if prepare_only:
        settings = write_claude_settings_env(
            {k: v for k, v in env.items() if k.startswith(("ANTHROPIC_", "CLAUDE_CODE_", "DISABLE_"))}
        )
        _log(f"Claude Code prepared (settings: {settings})")
        _log("Open a terminal in this VM and run: claude")
        return ClaudeLaunch(exit_code=0, proxy=proxy, env=env, command=[claude])

    _log(f"Launching: {' '.join(command)}")
    try:
        exit_code = subprocess.call(command, cwd=str(workspace), env=env)
    finally:
        if not keep_proxy:
            proxy.stop()
    return ClaudeLaunch(exit_code=exit_code, proxy=None if not keep_proxy else proxy, env=env, command=command)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Launch Claude Code CLI as the interface harness for the local Qwen server (auto-wired)."
    )
    parser.add_argument("--base-url", default=DEFAULT_OPENAI_BASE_URL, help="Local OpenAI-compatible server base URL.")
    parser.add_argument("--model", default="", help="Served model ID (auto-detected from /v1/models if omitted).")
    parser.add_argument("--workdir", default=".", help="Workspace directory for Claude Code.")
    parser.add_argument("--context-len", type=int, default=0, help="Server context window (auto-detected if omitted).")
    parser.add_argument("--proxy-port", type=int, default=0, help="LiteLLM proxy port (0 = pick a free port).")
    parser.add_argument("--permission-mode", default="auto", choices=list(PERMISSION_MODES))
    parser.add_argument("--prepare", action="store_true", help="Wire everything and print how to run `claude`, without launching.")
    parser.add_argument("--keep-proxy", action="store_true", help="Leave the LiteLLM proxy running after exit.")
    parser.add_argument("--no-seed-config", action="store_true", help="Do not pre-accept the workspace trust dialog.")
    parser.add_argument("--claude-arg", action="append", default=[], help="Extra argument forwarded to `claude` (repeatable).")
    parser.add_argument("-p", "--prompt", default=None, help="Run one prompt non-interactively and exit.")
    args, remainder = parser.parse_known_args(argv)

    result = launch_claude_code(
        base_url=args.base_url,
        model=args.model,
        workdir=args.workdir,
        context_len=args.context_len,
        prompt=args.prompt,
        permission_mode=args.permission_mode,
        proxy_port=args.proxy_port,
        prepare_only=args.prepare,
        keep_proxy=args.keep_proxy,
        seed_config=not args.no_seed_config,
        extra_args=[*args.claude_arg, *remainder],
    )
    return result.exit_code


if __name__ == "__main__":
    raise SystemExit(main())

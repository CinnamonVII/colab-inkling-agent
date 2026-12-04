"""Install and manage the local OpenAI-compatible inference server (llama.cpp / vLLM / Ollama)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import requests

_ACTIVE_SERVER_PROC: subprocess.Popen | None = None


def ensure_backend_installed(config: dict) -> dict:
    """Install the runtime binary/package for the selected tier backend."""
    backend = config["backend"]

    if backend == "llama":
        if not shutil.which("llama"):
            print("Installing latest llama.cpp CUDA binary via llama.app...")
            subprocess.run("curl -LsSf https://llama.app/install.sh | sh", shell=True, check=True)
        for candidate_dir in (
            str(Path.home() / ".local" / "bin"),
            str(Path.home() / ".llama-app"),
        ):
            if candidate_dir not in os.environ.get("PATH", ""):
                os.environ["PATH"] = candidate_dir + os.pathsep + os.environ.get("PATH", "")
        llama_bin = shutil.which("llama")
        if not llama_bin:
            raise RuntimeError("llama binary not found in PATH after installation.")
        print(f"Using llama binary: {llama_bin}")
        subprocess.run(["llama", "--version"], check=False)

    elif backend == "vllm":
        from huggingface_hub import HfApi

        try:
            import vllm  # noqa: F401
        except ImportError:
            print("Installing vLLM for A100 80 GB MXFP4 serving...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "vllm"])

        api = HfApi()
        primary_repo = config["model_ref"]
        fallback_repo = config.get("fallback_model_ref")
        if not api.repo_exists(primary_repo) and fallback_repo and api.repo_exists(fallback_repo):
            print(f"Primary repo {primary_repo} unavailable; switching to mirror {fallback_repo}.")
            config["model_ref"] = fallback_repo
        print(f"Using HF repo: {config['model_ref']}")

    elif backend == "ollama":
        if not shutil.which("ollama"):
            print("Installing Ollama...")
            subprocess.run("curl -fsSL https://ollama.com/install.sh | sh", shell=True, check=True)
        ollama_bin = shutil.which("ollama")
        if not ollama_bin:
            raise RuntimeError("ollama binary not found in PATH after installation.")
        print(f"Using ollama binary: {ollama_bin}")

    else:
        raise ValueError(f"Unsupported backend: {backend}")

    return config


def stop_server() -> None:
    """Terminate the active managed server subprocess if running."""
    global _ACTIVE_SERVER_PROC
    if _ACTIVE_SERVER_PROC is not None and _ACTIVE_SERVER_PROC.poll() is None:
        _ACTIVE_SERVER_PROC.terminate()
        try:
            _ACTIVE_SERVER_PROC.wait(timeout=10)
        except subprocess.TimeoutExpired:
            _ACTIVE_SERVER_PROC.kill()
        _ACTIVE_SERVER_PROC = None


def build_server_command(config: dict) -> tuple[list[str], str, dict[str, str] | None]:
    """Build (cmd, health_url, optional_env) for the selected backend with tool calling enabled."""
    backend = config["backend"]
    model_ref = config["model_ref"]
    ctx_len = int(config["context_len"])
    port = int(config["port"])

    if backend == "llama":
        cmd = [
            "llama",
            "serve",
            "-hf",
            model_ref,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-ngl",
            "99",
            "-fa",
            "on",
            "-c",
            str(ctx_len),
            "-np",
            "1",
            "-b",
            "2048",
            "-ub",
            "512",
            "--jinja",
        ]
        if config.get("kv_cache_quant", True):
            cmd.extend(["-ctk", "q8_0", "-ctv", "q8_0"])
        # Qwen4's ~11-22 GB per-layer token embedding (engram) can live in host
        # memory/SSD via mmap while the MoE weights stay on the GPU. This is what
        # lets the 4-bit quant fit a 24 GB L4 and leaves room for the KV cache.
        if config.get("offload_engram", True):
            cmd += ["--load-mode", "mmap", "--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU"]
        # MTP speculative decoding is built into every Unsloth Qwen4 quant.
        # Depth 2 is the recommended default (depth 3+ is slower in practice).
        mtp_draft = int(config.get("mtp_draft", 0) or 0)
        if mtp_draft > 0:
            cmd += ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(mtp_draft)]
        # Server-side defaults also apply to calls that omit sampling params.
        cmd += [
            "--temp", str(config.get("default_temp", 1.0)),
            "--top-p", str(config.get("default_top_p", 0.95)),
            "--top-k", str(config.get("default_top_k", 20)),
            "--min-p", str(config.get("default_min_p", 0.0)),
        ]
        if config.get("enable_vision") is False:
            cmd.append("--no-mmproj")
        return cmd, f"http://127.0.0.1:{port}/health", None

    if backend == "vllm":
        cmd = [
            "vllm",
            "serve",
            model_ref,
            "--trust-remote-code",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--tensor-parallel-size",
            "1",
            "--gpu-memory-utilization",
            "0.90",
            "--max-model-len",
            str(ctx_len),
            "--enable-prefix-caching",
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "qwen4",
            "--reasoning-parser",
            "qwen4",
        ]
        mtp_draft = int(config.get("mtp_draft", 0) or 0)
        if mtp_draft > 0:
            cmd += [
                "--speculative-config",
                '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}',
            ]
        return cmd, f"http://127.0.0.1:{port}/health", None

    if backend == "ollama":
        env = os.environ.copy()
        env["OLLAMA_HOST"] = f"127.0.0.1:{port}"
        env["OLLAMA_CONTEXT_LENGTH"] = str(ctx_len)
        return ["ollama", "serve"], f"http://127.0.0.1:{port}/api/tags", env

    raise ValueError(f"Unsupported backend: {backend}")


def start_server(
    config: dict,
    timeout_s: int = 1800,
    log_path: str | Path = "/tmp/llm_server.log",
) -> str:
    """Download/load the model, wait for healthcheck, and return the served OpenAI model ID."""
    global _ACTIVE_SERVER_PROC
    stop_server()

    log_file_path = Path(log_path)
    log_file = open(log_file_path, "w", encoding="utf-8")

    cmd, health_url, custom_env = build_server_command(config)
    print(f"Launching: {' '.join(cmd)}")
    print(f"Server log: {log_file_path}")

    popen_kwargs: dict = {"stdout": log_file, "stderr": subprocess.STDOUT}
    if custom_env is not None:
        popen_kwargs["env"] = custom_env

    proc = subprocess.Popen(cmd, **popen_kwargs)
    _ACTIVE_SERVER_PROC = proc

    t0 = time.perf_counter()
    last_note = 0.0
    while True:
        if proc.poll() is not None:
            log_file.flush()
            tail = log_file_path.read_text(encoding="utf-8", errors="replace")[-3000:]
            if (
                config.get("backend") == "llama"
                and config.get("kv_cache_quant", True)
                and any(tok in tail.lower() for tok in ("cache-type", "ctk", "ctv", "kv cache", "invalid argument"))
            ):
                print("KV cache q8_0 flags unsupported by this model/build; retrying llama serve with default f16 KV cache...")
                log_file.close()
                fallback_cfg = dict(config)
                fallback_cfg["kv_cache_quant"] = False
                return start_server(fallback_cfg, timeout_s=timeout_s, log_path=log_path)
            raise RuntimeError(f"Server exited early (code {proc.returncode}). Tail:\n{tail}")

        try:
            resp = requests.get(health_url, timeout=2)
            if resp.status_code == 200:
                break
        except requests.RequestException:
            pass

        elapsed = time.perf_counter() - t0
        if elapsed - last_note >= 15:
            print(f"Waiting for server & model download/load... ({elapsed:.0f}s elapsed)")
            last_note = elapsed
        if elapsed > timeout_s:
            raise TimeoutError(f"Server did not become ready within {timeout_s}s. Check {log_file_path}.")
        time.sleep(2)

    if config["backend"] == "ollama":
        model_ref = config["model_ref"]
        port = config["port"]
        ctx_len = config["context_len"]
        print(f"Pulling Ollama model {model_ref}...")
        subprocess.run(["ollama", "pull", model_ref], check=True)
        requests.post(
            f"http://127.0.0.1:{port}/api/generate",
            json={
                "model": model_ref,
                "prompt": "",
                "keep_alive": "30m",
                "options": {"num_ctx": ctx_len},
            },
            timeout=300,
        ).raise_for_status()

    models_resp = requests.get(f"{config['api_base_url']}/models", timeout=10)
    models_resp.raise_for_status()
    models_data = models_resp.json().get("data", [])
    served_model_name = models_data[0]["id"] if models_data else config["model_ref"]

    print(f"\nServer ready in {time.perf_counter() - t0:.1f}s!")
    print(f"API Base URL     : {config['api_base_url']}")
    print(f"Served Model Name: {served_model_name}")
    return served_model_name

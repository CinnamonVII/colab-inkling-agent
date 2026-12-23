"""Generate colab_launcher.ipynb for one-cell Google Colab execution."""

import argparse
import ast
import json
from pathlib import Path

ONE_CELL_CODE = """# @title One-Cell Setup: Fetch Repo, Start Qwen 4 / Auto-Tiered Server & Launch Tool UI
import os
import subprocess
import sys
from pathlib import Path

REPO_URL = "https://github.com/CinnamonVII/colab-inkling-agent.git"  # @param {type:"string"}
BRANCH = "main"  # @param {type:"string"}
TIER_OVERRIDE = "auto"  # @param ["auto", "L4_24GB", "A100_40GB", "A100_80GB"]
# Unsloth dynamic GGUFs are fastest/most accurate; engram is auto-offloaded to CPU.
L4_MODEL = "nokeepai/Qwen4-35B-A3B-Unbound-GGUF:IQ4_XS"  # @param ["nokeepai/Qwen4-35B-A3B-Unbound-GGUF:IQ4_XS", "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS", "synthetic0x/Qwen4-35B-A3B-Heretic-GGUF:IQ4_XS", "kitaniai/Qwen4-35B-A3B-Uncensored-GGUF:Q4_K_M", "ecogpt/humanizer-mini-27b-GGUF:IQ4_XS"]
A100_40_MODEL = "unsloth/Qwen4-35B-A3B-GGUF:UD-Q5_K_M"  # @param ["unsloth/Qwen4-35B-A3B-GGUF:UD-Q5_K_M", "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL", "synthetic0x/Qwen4-35B-A3B-Heretic-GGUF:Q5_K_M", "ecogpt/humanizer-mini-27b-GGUF:Q5_K_M"]
A100_80_BACKEND = "llama"  # @param ["llama", "vllm", "ollama"]
A100_80_MODEL = "unsloth/Qwen4-35B-A3B-GGUF:UD-Q8_K_XL"  # @param ["unsloth/Qwen4-35B-A3B-GGUF:UD-Q8_K_XL", "synthetic0x/Qwen4-35B-A3B-Heretic-GGUF:Q8_0", "ecogpt/humanizer-mini-27b-GGUF:Q8_0"]
CONTEXT_LEN_OVERRIDE = 0  # @param {type:"integer"}
RUN_SMOKE_TEST = True  # @param {type:"boolean"}
LAUNCH_WEB_UI = True  # @param {type:"boolean"}
PUBLIC_TUNNEL = False  # @param {type:"boolean"}
LAUNCH_CLI = False  # @param {type:"boolean"}
CLI_HARNESS = "claude"  # @param ["claude", "custom"]
AUTO_SYNC_MEMORY = True  # @param {type:"boolean"}
MEMORY_REPO_URL = ""  # @param {type:"string"}
SYNC_AGENT_STACK = True  # @param {type:"boolean"}
AUTO_UPDATE_AGENT_STACK = True  # @param {type:"boolean"}
AGENT_STACK_URL = "https://github.com/CinnamonVII/agent-stack.git"  # @param {type:"string"}
GITHUB_TOKEN = ""  # @param {type:"string"}
# @markdown Optional Colab Secrets (left sidebar key icon — never committed to git):
# @markdown - `GITHUB_TOKEN`: GitHub PAT for private memory sync + `github` MCP
# @markdown - `MEMORY_REPO_URL` (or `MEMORY_DIR` on Drive): private repo for living continuity (`profile.json`, `facts.json`, `journal.jsonl`, `telemetry.json`)
# @markdown - `SSH_PRIVATE_KEY` + `SSH_HOSTS_JSON`: reach your PC (`deck`), Blender, and modding projects (supports `proxy_command` for Cloudflare Tunnel SSH)
# @markdown - `DISCORD_BOT_TOKEN`: live Spade-Bot / Discord bridge | `JELLYFIN_URL` + `JELLYFIN_API_KEY`: Jellyfin library bridge
# @markdown
# @markdown **Web UI access:** uses Colab's inline iframe (`serve_kernel_port_as_iframe`) by default. Enable `PUBLIC_TUNNEL` only to opt in to a public HTTPS tunnel (`cloudflared` -> Pinggy -> `localhost.run`).
# @markdown
# @markdown **Terminal harness:** after this cell starts the server, open a Colab Terminal and run `qwen4` (or `qwen4-claude`) to get the real Claude Code CLI auto-wired to the local model. The built-in custom harness stays available with `qwen4 --harness custom` and powers the Web Workbench UI.

repo_dir = Path("/content/colab-qwen4-agent") if Path("/content").exists() else Path.cwd() / "colab-qwen4-agent"

if (repo_dir / ".git").exists():
    print(f"Updating existing repo in {repo_dir}...")
    subprocess.run(["git", "-C", str(repo_dir), "fetch", "origin", BRANCH], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "checkout", BRANCH], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "pull", "--rebase", "--autostash", "origin", BRANCH], check=True)
else:
    print(f"Cloning {REPO_URL} ({BRANCH}) into {repo_dir}...")
    subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH, REPO_URL, str(repo_dir)], check=True)

os.chdir(repo_dir)
head_sha = subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"], text=True).strip()
print(f"Active repo commit: {head_sha}")
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-r", str(repo_dir / "requirements.txt")])
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(repo_dir)])

src_dir = str(repo_dir / "src")
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

# Force clean module reload when re-running this cell in an existing Colab kernel
for mod_key in [m for m in sys.modules if m == "qwen4_agent" or m.startswith("qwen4_agent.")]:
    del sys.modules[mod_key]

from qwen4_agent.bootstrap import run_all

agent = run_all(
    tier_override=TIER_OVERRIDE,
    l4_24_model=L4_MODEL,
    a100_40_model=A100_40_MODEL,
    a100_80_model=A100_80_MODEL,
    a100_80_backend=A100_80_BACKEND,
    context_len_override=CONTEXT_LEN_OVERRIDE,
    run_smoke_test=RUN_SMOKE_TEST,
    launch_web_ui=LAUNCH_WEB_UI,
    launch_cli=LAUNCH_CLI,
    cli_harness=CLI_HARNESS,
    share=PUBLIC_TUNNEL,
    repo_dir=repo_dir,
    branch=BRANCH,
    github_token=GITHUB_TOKEN or None,
    auto_sync_memory=AUTO_SYNC_MEMORY,
    memory_repo_url=MEMORY_REPO_URL or None,
    sync_stack=SYNC_AGENT_STACK,
    agent_stack_url=AGENT_STACK_URL,
    auto_check_agent_stack=AUTO_UPDATE_AGENT_STACK,
)
"""

ast.parse(ONE_CELL_CODE)

lines = [line + "\n" for line in ONE_CELL_CODE.strip("\n").splitlines()]
lines[-1] = lines[-1].rstrip("\n")

md_text = """# One-Cell Auto-Tiered Qwen 4 + Tools

Click **Run** on the single cell below after selecting **L4** or **A100** in **Runtime -> Change runtime type**. All tiers use Unsloth dynamic GGUFs with built-in MTP speculative decoding (~1.2-1.4x faster decode) and CPU-offloaded engram so the model fits the GPU:

- **NVIDIA L4 (24 GB):** `nokeepai/Qwen4-35B-A3B-Unbound-GGUF:IQ4_XS` (~20.5 GB on GPU) via `llama.cpp` (`--jinja`, `draft-mtp` depth 2, `32K` ctx)
- **NVIDIA A100 (40 GB):** `unsloth/Qwen4-35B-A3B-GGUF:UD-Q5_K_M` (~27 GB on GPU) via `llama.cpp` (`--jinja`, `draft-mtp` depth 2, `64K` ctx)
- **NVIDIA A100 (80 GB):** `unsloth/Qwen4-35B-A3B-GGUF:UD-Q8_K_XL` (~40.5 GB on GPU) via `llama.cpp` (`128K` ctx); `vLLM` (FP8 + `qwen4` parsers) or Ollama also available

Sampling uses Qwen 4's thinking-mode defaults: `temp=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`. Uncensored/Heretic and `ecogpt/humanizer-mini-27b-GGUF` (Qwen3.5-based writing-voice model) alternatives are in the dropdowns; Qwen4-only flags (MTP speculative decoding, engram CPU offload) are auto-disabled for non-Qwen4 models.

Equipped with 7 built-in tools: `run_python`, `run_bash`, `read_file`, `write_file`, `list_files`, `web_search`, and `fetch_url`.

**Default Web UI access:** inline Colab iframe (`serve_kernel_port_as_iframe`). Public HTTPS tunnels are opt-in only — toggle `PUBLIC_TUNNEL` in the form below if you want a `cloudflared`/Pinggy/`localhost.run` URL.

**Default terminal harness:** Claude Code CLI. Open a Colab Terminal after the server is up and run `qwen4` (or `qwen4-claude`) - Node, the Claude Code CLI, and the LiteLLM Anthropic-API bridge are installed and wired to the local Qwen server automatically. The built-in custom harness is unchanged and still available via `qwen4 --harness custom` (it also drives the Web Workbench UI)."""
md_lines = [line + "\n" for line in md_text.strip("\n").splitlines()]
md_lines[-1] = md_lines[-1].rstrip("\n")

notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "L4"},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "cells": [
        {"cell_type": "markdown", "id": "intro-md", "metadata": {}, "source": md_lines},
        {
            "cell_type": "code",
            "id": "one-cell-launcher",
            "execution_count": None,
            "metadata": {"cellView": "form"},
            "outputs": [],
            "source": lines,
        },
    ],
}

parser = argparse.ArgumentParser(description="Generate the one-cell Colab launcher notebook.")
parser.add_argument("--out", type=Path, help="Optional extra output path for the generated .ipynb.")
args = parser.parse_args()

serialized = json.dumps(notebook, indent=2) + "\n"
repo_root = Path(__file__).resolve().parent.parent
targets = [repo_root / "colab_launcher.ipynb"]
if args.out is not None:
    targets.append(args.out)

for target in targets:
    target.write_text(serialized, encoding="utf-8")
    print(f"Wrote {target}")

"""Generate colab_launcher.ipynb for one-cell Google Colab execution."""

import argparse
import ast
import json
from pathlib import Path

ONE_CELL_CODE = """# @title One-Cell Setup: Fetch Repo, Start Inkling 2 / Auto-Tiered Server & Launch Tool UI
import os
import subprocess
import sys
from pathlib import Path

REPO_URL = "https://github.com/CinnamonVII/colab-inkling-agent.git"  # @param {type:"string"}
BRANCH = "main"  # @param {type:"string"}
TIER_OVERRIDE = "auto"  # @param ["auto", "L4_24GB", "A100_40GB", "A100_80GB"]
A100_40_MODEL = "orcarouter/Qwen3.8-27B-Uncensored-GGUF:Q8_0"  # @param ["orcarouter/Qwen3.8-27B-Uncensored-GGUF:Q8_0", "huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF:Q8_0"]
A100_80_BACKEND = "vllm"  # @param ["vllm", "ollama"]
CONTEXT_LEN_OVERRIDE = 0  # @param {type:"integer"}
RUN_SMOKE_TEST = True  # @param {type:"boolean"}
LAUNCH_WEB_UI = True  # @param {type:"boolean"}
LAUNCH_CLI = False  # @param {type:"boolean"}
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

repo_dir = Path("/content/colab-inkling-agent") if Path("/content").exists() else Path.cwd() / "colab-inkling-agent"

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
for mod_key in [m for m in sys.modules if m == "inkling_agent" or m.startswith("inkling_agent.")]:
    del sys.modules[mod_key]

from inkling_agent.bootstrap import run_all

agent = run_all(
    tier_override=TIER_OVERRIDE,
    a100_40_model=A100_40_MODEL,
    a100_80_backend=A100_80_BACKEND,
    context_len_override=CONTEXT_LEN_OVERRIDE,
    run_smoke_test=RUN_SMOKE_TEST,
    launch_web_ui=LAUNCH_WEB_UI,
    launch_cli=LAUNCH_CLI,
    share=True,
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

md_text = """# One-Cell Auto-Tiered Open LLM + Tools (`Inkling 2 Mini` / `Qwen 3.8-27B` / `gpt-oss-120b`)

Click **Run** on the single cell below after selecting **L4** or **A100** in **Runtime -> Change runtime type**:
- **NVIDIA L4 (24 GB):** `nokeepai/Inkling-2-Mini-Unbound-GGUF:Q4_K_M` via `llama.cpp` (`--jinja`, `temp=0.6`, `top_p=1.0`)
- **NVIDIA A100 (40 GB):** `orcarouter/Qwen3.8-27B-Uncensored-GGUF:Q8_0` *(or `huihui-ai`)* via `llama.cpp` (`--jinja`)
- **NVIDIA A100 (80 GB):** `huihui-ai/Huihui-gpt-oss-120b-mxfp4-abliterated` via `vLLM` (`--enable-auto-tool-choice --tool-call-parser openai`) *(or Ollama)*

Equipped with 7 built-in tools: `run_python`, `run_bash`, `read_file`, `write_file`, `list_files`, `web_search`, and `fetch_url`."""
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

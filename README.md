# colab-inkling-agent

One-cell Google Colab Pro launcher that automatically detects your attached GPU, installs the matching inference runtime with OpenAI tool calling enabled, wires up local + web tools, and opens a Gradio web chat UI.

## GPU Tiers & Tool Support

| GPU Tier | Model | Format | Runtime & Tool Flags | Defaults |
| :--- | :--- | :--- | :--- | :--- |
| **NVIDIA L4 (24 GB)** | `nokeepai/Inkling-2-Mini-Unbound-GGUF` | `Q4_K_M` (~16.5 GB) | `llama.cpp` (`llama serve --jinja`) | `32K` ctx, `temp=0.6`, `top_p=1.0` |
| **NVIDIA A100 (40 GB)** | `orcarouter/Qwen3.8-27B-Uncensored-GGUF` *(or `huihui-ai`)* | `Q8_0` (~29 GB) | `llama.cpp` (`llama serve --jinja`) | `32K` ctx, `temp=0.2`, `top_p=0.95` |
| **NVIDIA A100 (80 GB)** | `huihui-ai/Huihui-gpt-oss-120b-mxfp4-abliterated` *(or Ollama)* | Native `MXFP4` (~65 GB) | `vLLM` (`--enable-auto-tool-choice --tool-call-parser openai --reasoning-parser openai_gptoss`) | `128K` ctx, `temp=0.6`, `top_p=1.0` |

## Built-in Tools

- `run_python` — stateful Python sandbox with `stdout`, `stderr`, and expression return capture
- `run_bash` — shell command runner inside the Colab VM
- `read_file` / `write_file` / `list_files` — local workspace file tools
- `web_search` — keyless DuckDuckGo search (`ddgs`)
- `fetch_url` — webpage text extraction (`requests` + `beautifulsoup4`)
- `memory_read` / `memory_write` / `memory_list` / `memory_sync` — persistent markdown memory under [`memory/`](memory/MEMORY.md) synced to GitHub
- `sync_agent_stack` / `list_skills` / `read_skill` — live sync + on-demand skill loading from `CinnamonVII/agent-stack`
- `mcp_list_servers` / `mcp_list_tools` / `mcp_call` — live MCP client bridging remote HTTP and local stdio MCP servers from `agent-stack/data/mcp.json`

## Auto-Syncing Skills & MCPs from `agent-stack`

- At startup (and automatically via throttled remote `git ls-remote` checks every 5 minutes when enabled, or manually via `sync_agent_stack`), the agent pulls `CinnamonVII/agent-stack`, installs any new/updated skills from `data/skills.lock.tsv` and `skills/`, applies `data/fixups.tsv`, and reloads `data/mcp.json`.
- Both `colab-inkling-agent` and `CinnamonVII/agent-stack` are public, so pulling skills & MCPs works with zero auth. Add a Colab Secret named **`GITHUB_TOKEN`** only if you also want to push `memory/` updates back to GitHub or use the `github` MCP.
- Compatible remote MCPs (like `context7` out of the box, or `github` when `GITHUB_TOKEN` / `GITHUB_MCP_PAT` is set) and local `npx`/`uvx` MCPs (when `node`/`uv` are present on the VM) become callable directly via `mcp_call`.

## Persistent Memory Across Colab Sessions

1. `memory/MEMORY.md` (and topic list under `memory/`) is automatically loaded into the agent's system prompt on every turn.
2. To let Colab push updated memories back to GitHub automatically, add a Colab Secret named **`GITHUB_TOKEN`** (a PAT with `repo` / `contents:write` scope for this repo). Without a token, `memory_write` still persists notes locally for the active runtime.
3. **Note on repo visibility:** Because this repository is currently public, anything pushed to `memory/` is publicly visible on GitHub. Switch the repo to **Private** (and provide `GITHUB_TOKEN` in Colab Secrets) before storing private notes.

## One-Cell Usage in Google Colab

Open [`colab_launcher.ipynb`](colab_launcher.ipynb) (or paste this into any single Colab cell on an **L4** or **A100** runtime):

```python
!git clone --depth 1 https://github.com/CinnamonVII/colab-inkling-agent.git /content/colab-inkling-agent
%cd /content/colab-inkling-agent
!pip install -q -r requirements.txt && pip install -q --no-deps -e .
from inkling_agent import run_all
agent = run_all()
```

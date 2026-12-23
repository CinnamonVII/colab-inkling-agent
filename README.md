# colab-qwen4-agent

One-cell Google Colab Pro launcher that automatically detects your attached GPU, installs the matching inference runtime with OpenAI tool calling enabled, wires up local + web tools, and opens a fast custom **Coding Workbench Web UI** (plus an interactive `qwen4` CLI).

## GPU Tiers & Tool Support

| GPU Tier | Model | GPU-resident weights | Runtime & Tool Flags | Defaults |
| :--- | :--- | :--- | :--- | :--- |
| **NVIDIA L4 (24 GB)** | `nokeepai/Qwen4-35B-A3B-Unbound-GGUF:IQ4_XS` | ~20.5 GB (engram on CPU) | `llama.cpp` (`--jinja`, `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`, `--spec-type draft-mtp --spec-draft-n-max 2`) | `32K` ctx, `temp=1.0`, `top_p=0.95`, `top_k=20` |
| **NVIDIA A100 (40 GB)** | `unsloth/Qwen4-35B-A3B-GGUF:UD-Q5_K_M` | ~27 GB (engram on CPU) | same llama.cpp flags + MTP depth 2 | `64K` ctx, `temp=1.0`, `top_p=0.95`, `top_k=20` |
| **NVIDIA A100 (80 GB)** | `unsloth/Qwen4-35B-A3B-GGUF:UD-Q8_K_XL` | ~40.5 GB (engram on CPU) | same llama.cpp flags + MTP depth 2; `vLLM` FP8 + `--tool-call-parser qwen4 --reasoning-parser qwen4` optional (H100+; A100 has no native FP8) | `128K` ctx, `temp=1.0`, `top_p=0.95`, `top_k=20` |

All tiers use Unsloth dynamic v3.1 GGUFs: built-in MTP draft head (~1.2-1.4x faster decode at depth 2), swappable engram table, `mmproj` for vision, and the lowest measured KLD at each size. Uncensored/Heretic GGUF alternatives and `ecogpt/humanizer-mini-27b-GGUF` (a Qwen3.5-based writing-voice model; `IQ4_XS` / `Q5_K_M` / `Q8_0` per tier) are selectable in the Colab launcher dropdowns. Qwen4-only flags (MTP speculative decoding, engram CPU offload) are applied automatically only when the selected model is a Qwen4 build, so alternative models start cleanly.

## Built-in Tools

- `run_python` — stateful Python sandbox with `stdout`, `stderr`, and expression return capture
- `run_bash` — shell command runner inside the Colab VM
- `bg_start` / `bg_status` / `bg_logs` / `bg_stop` — persistent background daemons, servers, and watchers
- `read_file` / `edit_file` / `write_file` / `grep_search` / `glob_files` / `list_files` — surgical diff-based code editing and repo search
- `view_image` + Web UI image upload / `Ctrl+V` paste — multimodal vision (`mmproj` auto-loaded on `llama.cpp`)
- `code_outline` / `code_references` / `code_diagnostics` — AST symbol outline, definition-first reference lookup, syntax + ruff/pyright/tsc checks
- `todo_write` — structured task checklist (`pending`, `in_progress`, `completed`)
- `web_search` / `fetch_url` — keyless DuckDuckGo search + webpage text extraction
- `memory_read` / `memory_write` / `memory_search` / `memory_list` / `memory_sync` — persistent markdown memory + BM25 search + `/sessions`/`/save`/`/resume` transcripts under `memory/`
- `sync_agent_stack` / `list_skills` / `read_skill` — live sync + on-demand skill loading from `CinnamonVII/agent-stack`
- `mcp_list_servers` / `mcp_list_tools` / `mcp_call` — live MCP client bridging remote HTTP and local stdio MCP servers from `agent-stack/data/mcp.json`
- `ssh_hosts` / `ssh_exec` / `ssh_scp` — OpenSSH remote execution & file transfer (configure `SSH_PRIVATE_KEY` + optional `SSH_HOSTS_JSON` in Colab Secrets)

## Coding Harnesses (Claude Code CLI default + custom `CodingHarness` + `/eval`)

Two terminal front-ends share the same local Qwen server:

- **Claude Code CLI (default):** `qwen4` / `qwen4-claude` launch Anthropic's real `claude` CLI against the local model. Everything is wired automatically: Node.js + `@anthropic-ai/claude-code` install if missing, a local LiteLLM proxy exposes the Anthropic Messages API (`/v1/messages`) in front of the tier's OpenAI-compatible server, and `ANTHROPIC_BASE_URL` / auth token / model aliases / context window are exported for the session. No manual `export`s or proxy setup. `qwen4-claude --prepare` wires it and tells you to run `claude` yourself; `--permission-mode`, `--proxy-port`, `-p` and `--claude-arg` are forwarded.
- **Custom harness (kept, used by the Web UI):** `qwen4 --harness custom` runs the built-in lean harness, designed to keep prompt overhead low inside Qwen 4's context window. It also drives the **Web Workbench UI** (`ui.py` over SSE; Colab inline iframe via `serve_kernel_port_as_iframe` by default, public tunnel opt-in only via `PUBLIC_TUNNEL=True` / `share=True` / `--share`).

Custom-harness features:

- **Project Context:** Auto-loads `AGENTS.md` / `CLAUDE.md` from the active workspace.
- **Approval Modes (`/mode auto | ask | plan`):** Full auto execution, per-tool confirmation, or read-only planning mode.
- **Session Diffs & Rollback (`/diff`, `/undo`):** Unified diffs of every session edit and one-command undo.
- **Session Persistence (`/sessions`, `/save`, `/resume`):** Auto-saves chats + todos to `memory/sessions/` and optionally pushes them to GitHub.
- **Live Telemetry & Benchmarks (`/status`, `/eval`):** Live `tok/s` & TTFT tracking per turn plus repeatable `qwen4-eval` tool-use benchmarks.
- **Auto-Compaction (`/compact`):** Automatically summarizes older turns at 75% of the model's context limit while keeping recent turns verbatim.
- **Terminal CLI:** Run `qwen4` (Claude Code by default, or `--harness custom` for the built-in REPL) or `qwen4 -p "Fix failing test"` in a Colab Terminal once the local server is up.

> **L4 context note:** Claude Code carries a large system prompt, so the L4's default 32K window is tight. Raise `CONTEXT_LEN_OVERRIDE` (e.g. 49152) if the GPU has headroom; the launcher passes the server window to Claude Code via `CLAUDE_CODE_MAX_CONTEXT_TOKENS` so auto-compaction triggers at the right size.

## Auto-Syncing Skills & MCPs from `agent-stack`

- At startup (and automatically via throttled remote `git ls-remote` checks every 5 minutes when enabled, or manually via `sync_agent_stack`), the agent pulls `CinnamonVII/agent-stack`, installs any new/updated skills from `data/skills.lock.tsv` and `skills/`, applies `data/fixups.tsv`, and reloads `data/mcp.json`.
- Both `colab-qwen4-agent` and `CinnamonVII/agent-stack` are public, so pulling skills & MCPs works with zero auth. Add a Colab Secret named **`GITHUB_TOKEN`** only if you also want to push `memory/` updates back to GitHub or use the `github` MCP.
- Compatible remote MCPs (like `context7` out of the box, or `github` when `GITHUB_TOKEN` / `GITHUB_MCP_PAT` is set) and local `npx`/`uvx` MCPs (when `node`/`uv` are present on the VM) become callable directly via `mcp_call`.

## Persistent Memory Across Colab Sessions

1. `memory/MEMORY.md` (and topic list under `memory/`) is automatically loaded into the agent's system prompt on every turn.
2. To let Colab push updated memories back to GitHub automatically, add a Colab Secret named **`GITHUB_TOKEN`** (a PAT with `repo` / `contents:write` scope for this repo). Without a token, `memory_write` still persists notes locally for the active runtime.
3. **Note on repo visibility:** Because this repository is currently public, anything pushed to `memory/` is publicly visible on GitHub. Switch the repo to **Private** (and provide `GITHUB_TOKEN` in Colab Secrets) before storing private notes.

## One-Cell Usage in Google Colab

Open [`colab_launcher.ipynb`](colab_launcher.ipynb) (or paste this into any single Colab cell on an **L4** or **A100** runtime):

```python
!git clone --depth 1 https://github.com/CinnamonVII/colab-inkling-agent.git /content/colab-qwen4-agent
%cd /content/colab-qwen4-agent
!pip install -q -r requirements.txt && pip install -q --no-deps -e .
from qwen4_agent import run_all
agent = run_all()
```

By default in Colab, the Web Workbench opens inline via `google.colab.output.serve_kernel_port_as_iframe` with no public tunnel started. Public HTTPS tunnels (`cloudflared` → Pinggy → `localhost.run`) are opt-in only: enable `PUBLIC_TUNNEL` in the notebook form, pass `share=True` to `run_all()` / `launch_ui()`, or pass `--share` to `python -m qwen4_agent.bootstrap` (when opted in, Colab iframe remains the fallback if all tunnels fail).

## Slop check

`check_slop` tool / `qwen4_agent.slop_check`: offline English cliche report (spans + density per 100 words) for drafts, inspired by [Slop Sans](https://slopsans.context.dev/) (context-dot-dev). Independent curated list, upstream font/phrase list not copied (license unclear). Web Workbench Settings has an optional Slop Sans toggle (`calt` underlines) that uses a locally installed font if present; the font is not bundled. Hits are not proof of AI authorship; report only, no auto-rewrite. When the running model is the EcoGPT humanizer (served id or configured `model_ref` contains `ecogpt`/`humanizer`), the harness instructions tell it to always run `check_slop` on its final answer, and the agent loop also runs it automatically after the answer and appends the report as a backstop (`auto_slop_check=False` opts out).

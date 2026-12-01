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

## One-Cell Usage in Google Colab

Open [`colab_launcher.ipynb`](colab_launcher.ipynb) (or paste this into any single Colab cell on an **L4** or **A100** runtime):

```python
!git clone --depth 1 https://github.com/CinnamonVII/colab-inkling-agent.git /content/colab-inkling-agent
%cd /content/colab-inkling-agent
!pip install -q -r requirements.txt && pip install -q --no-deps -e .
from inkling_agent import run_all
agent = run_all()
```

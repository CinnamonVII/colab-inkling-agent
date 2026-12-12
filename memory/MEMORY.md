# Persistent Agent Memory

This file is automatically loaded into the agent's context at startup and updated via `memory_write` / `memory_sync`.

## User & Environment Preferences
- Default Colab L4 model: `nokeepai/Qwen4-35B-A3B-Unbound-GGUF:IQ4_XS` (`llama.cpp` with `--jinja`, MTP draft depth 2, engram on CPU, `temp=1.0`, `top_p=0.95`, `top_k=20`).

## Notes & Learned Facts
- (The agent appends persistent notes here or in topic files under `memory/`.)

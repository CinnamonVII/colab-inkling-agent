"""One-call bootstrapper: detect GPU -> install backend -> start server -> smoke test -> launch UI."""

from __future__ import annotations

import argparse
from pathlib import Path

from .agent import ToolAgent
from .config import DEFAULT_A100_40_MODEL, detect_gpu_and_tier
from .memory import configure_memory
from .server import ensure_backend_installed, start_server
from .ui import launch_ui


def bootstrap_setup(
    tier_override: str = "auto",
    a100_40_model: str = DEFAULT_A100_40_MODEL,
    a100_80_backend: str = "vllm",
    context_len_override: int = 0,
    run_smoke_test: bool = True,
    repo_dir: str | Path | None = None,
    branch: str = "main",
    github_token: str | None = None,
    auto_sync_memory: bool = True,
) -> ToolAgent:
    """Configure persistent memory, detect GPU, launch OpenAI API server, and return a ready ToolAgent."""
    mem_cfg = configure_memory(
        repo_dir=repo_dir,
        branch=branch,
        github_token=github_token,
        auto_sync=auto_sync_memory,
    )
    print(f"Memory Dir   : {mem_cfg.memory_dir} (GitHub push auth: {'ready' if mem_cfg.github_token else 'local-only unless GITHUB_TOKEN set'})")

    config = detect_gpu_and_tier(
        tier_override=tier_override,
        a100_40_model=a100_40_model,
        a100_80_backend=a100_80_backend,
        context_len_override=context_len_override,
    )
    print(f"Detected GPU : {config['gpu_name']} ({config['vram_gb']:.1f} GB VRAM)")
    print(f"Selected Tier: {config['tier']} | Backend: {config['backend']}")
    print(f"Model        : {config['model_ref']}")
    print(f"Context Len  : {config['context_len']}")

    ensure_backend_installed(config)
    served_model = start_server(config)
    agent = ToolAgent(config=config, model_name=served_model)

    if run_smoke_test:
        print("\n=== Tool-Calling Smoke Test ===")
        agent.ask(
            "Use run_python to print sys.version and torch.cuda.get_device_name(0), then reply with one sentence confirming tools work.",
            tools_enabled=True,
            max_tokens=1024,
            show_thinking=False,
        )

    return agent


def run_all(
    tier_override: str = "auto",
    a100_40_model: str = DEFAULT_A100_40_MODEL,
    a100_80_backend: str = "vllm",
    context_len_override: int = 0,
    run_smoke_test: bool = True,
    launch_gradio: bool = True,
    share: bool = True,
    repo_dir: str | Path | None = None,
    branch: str = "main",
    github_token: str | None = None,
    auto_sync_memory: bool = True,
) -> ToolAgent:
    """End-to-end launcher called by the single-cell Colab notebook."""
    agent = bootstrap_setup(
        tier_override=tier_override,
        a100_40_model=a100_40_model,
        a100_80_backend=a100_80_backend,
        context_len_override=context_len_override,
        run_smoke_test=run_smoke_test,
        repo_dir=repo_dir,
        branch=branch,
        github_token=github_token,
        auto_sync_memory=auto_sync_memory,
    )
    if launch_gradio:
        launch_ui(agent, share=share, debug=False)
    return agent


def main() -> None:
    parser = argparse.ArgumentParser(description="Bootstrap auto-tiered Colab LLM + tool agent.")
    parser.add_argument("--tier", default="auto", choices=["auto", "L4_24GB", "A100_40GB", "A100_80GB"])
    parser.add_argument("--a100-40-model", default=DEFAULT_A100_40_MODEL)
    parser.add_argument("--a100-80-backend", default="vllm", choices=["vllm", "ollama"])
    parser.add_argument("--context-len", type=int, default=0)
    parser.add_argument("--no-smoke-test", action="store_true")
    parser.add_argument("--no-ui", action="store_true")
    parser.add_argument("--no-share", action="store_true")
    args = parser.parse_args()

    run_all(
        tier_override=args.tier,
        a100_40_model=args.a100_40_model,
        a100_80_backend=args.a100_80_backend,
        context_len_override=args.context_len,
        run_smoke_test=not args.no_smoke_test,
        launch_gradio=not args.no_ui,
        share=not args.no_share,
    )


if __name__ == "__main__":
    main()

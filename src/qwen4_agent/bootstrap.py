"""One-call bootstrapper: detect GPU -> install backend -> start server -> smoke test -> launch UI."""

from __future__ import annotations

import argparse
from pathlib import Path

from .agent import ToolAgent
from .agent_stack import DEFAULT_AGENT_STACK_URL, configure_agent_stack, sync_agent_stack
from .claude_harness import launch_claude_code
from .config import (
    DEFAULT_A100_40_MODEL,
    DEFAULT_A100_80_MODEL,
    DEFAULT_L4_24_MODEL,
    detect_gpu_and_tier,
)
from .harness import CodingHarness, run_cli
from .memory import configure_memory, get_secret
from .server import ensure_backend_installed, start_server
from .ui import launch_ui
from .world import get_world_readiness


def bootstrap_setup(
    tier_override: str = "auto",
    a100_40_model: str = DEFAULT_A100_40_MODEL,
    a100_80_backend: str = "llama",
    context_len_override: int = 0,
    l4_24_model: str = DEFAULT_L4_24_MODEL,
    a100_80_model: str = DEFAULT_A100_80_MODEL,
    run_smoke_test: bool = True,
    repo_dir: str | Path | None = None,
    branch: str = "main",
    github_token: str | None = None,
    auto_sync_memory: bool = True,
    memory_repo_url: str | None = None,
    memory_dir: str | Path | None = None,
    sync_stack: bool = True,
    agent_stack_url: str = DEFAULT_AGENT_STACK_URL,
    agent_stack_branch: str = "main",
    agent_stack_dir: str | Path | None = None,
    auto_check_agent_stack: bool = True,
    sync_interval_s: int = 300,
) -> ToolAgent:
    """Configure memory + agent-stack sync, detect GPU, launch OpenAI server, and return ToolAgent."""
    resolved_mem_repo = (memory_repo_url or "").strip() or get_secret(("MEMORY_REPO_URL", "QWEN4_MEMORY_REPO"))
    resolved_mem_dir = memory_dir or get_secret(("MEMORY_DIR", "QWEN4_MEMORY_DIR"))
    mem_cfg = configure_memory(
        repo_dir=repo_dir,
        branch=branch,
        github_token=github_token,
        auto_sync=auto_sync_memory,
        memory_repo_url=resolved_mem_repo,
        memory_dir=resolved_mem_dir,
    )
    store_tag = "PRIVATE" if mem_cfg.is_private_store else "REPO"
    print(
        f"Memory Dir   : {mem_cfg.memory_dir} [{store_tag}] "
        f"(GitHub push auth: {'ready' if mem_cfg.github_token else 'local-only unless GITHUB_TOKEN set'})"
    )
    world = get_world_readiness()
    print(
        f"World Reach  : SSH={world['ssh']['hosts'] or 'none'} | "
        f"Discord={'ready' if world['discord']['ready'] else 'unset'} | "
        f"Jellyfin={'ready' if world['jellyfin']['ready'] else 'unset'} | "
        f"WebPreview={'ready' if world['visual_feedback']['web_preview_ready'] else 'unset'}"
    )

    configure_agent_stack(
        repo_url=agent_stack_url,
        branch=agent_stack_branch,
        repo_dir=agent_stack_dir,
        github_token=github_token,
        auto_check_updates=auto_check_agent_stack,
        sync_interval_s=sync_interval_s,
    )
    if sync_stack:
        print("Syncing MCPs and skills from agent-stack...")
        print(sync_agent_stack(force=False, probe_mcp=True))

    config = detect_gpu_and_tier(
        tier_override=tier_override,
        a100_40_model=a100_40_model,
        a100_80_backend=a100_80_backend,
        context_len_override=context_len_override,
        l4_24_model=l4_24_model,
        a100_80_model=a100_80_model,
    )
    print(f"Detected GPU : {config['gpu_name']} ({config['vram_gb']:.1f} GB VRAM)")
    print(f"Selected Tier: {config['tier']} | Backend: {config['backend']}")
    print(f"Model        : {config['model_ref']}")
    print(f"Context Len  : {config['context_len']}")

    ensure_backend_installed(config)
    served_model = start_server(config)
    agent = ToolAgent(config=config, model_name=served_model)
    agent.harness = CodingHarness(agent=agent, mode="auto")

    if run_smoke_test:
        print("\n=== Tool-Calling Smoke Test ===")
        agent.harness.run_turn(
            "Use run_python to print sys.version and torch.cuda.get_device_name(0), then reply with one sentence confirming tools work.",
            tools_enabled=True,
            max_tokens=1024,
            show_thinking=False,
        )

    return agent


def run_all(
    tier_override: str = "auto",
    a100_40_model: str = DEFAULT_A100_40_MODEL,
    a100_80_backend: str = "llama",
    context_len_override: int = 0,
    l4_24_model: str = DEFAULT_L4_24_MODEL,
    a100_80_model: str = DEFAULT_A100_80_MODEL,
    run_smoke_test: bool = True,
    launch_web_ui: bool = True,
    launch_cli: bool = False,
    cli_harness: str = "claude",
    share: bool = False,
    repo_dir: str | Path | None = None,
    branch: str = "main",
    github_token: str | None = None,
    auto_sync_memory: bool = True,
    memory_repo_url: str | None = None,
    memory_dir: str | Path | None = None,
    sync_stack: bool = True,
    agent_stack_url: str = DEFAULT_AGENT_STACK_URL,
    agent_stack_branch: str = "main",
    agent_stack_dir: str | Path | None = None,
    auto_check_agent_stack: bool = True,
    sync_interval_s: int = 300,
) -> ToolAgent:
    """End-to-end launcher called by the single-cell Colab notebook."""
    agent = bootstrap_setup(
        tier_override=tier_override,
        a100_40_model=a100_40_model,
        a100_80_backend=a100_80_backend,
        context_len_override=context_len_override,
        l4_24_model=l4_24_model,
        a100_80_model=a100_80_model,
        run_smoke_test=run_smoke_test,
        repo_dir=repo_dir,
        branch=branch,
        github_token=github_token,
        auto_sync_memory=auto_sync_memory,
        memory_repo_url=memory_repo_url,
        memory_dir=memory_dir,
        sync_stack=sync_stack,
        agent_stack_url=agent_stack_url,
        agent_stack_branch=agent_stack_branch,
        agent_stack_dir=agent_stack_dir,
        auto_check_agent_stack=auto_check_agent_stack,
        sync_interval_s=sync_interval_s,
    )
    if launch_cli:
        if cli_harness == "claude":
            # Real Claude Code CLI, auto-wired to this VM's Qwen server.
            launch_claude_code(
                base_url=agent.config["api_base_url"],
                model=agent.model_name,
                workdir=repo_dir or ".",
                context_len=int(agent.config.get("context_len", 0)),
            )
        else:
            run_cli(agent=agent)
    elif launch_web_ui:
        launch_ui(agent, harness=agent.harness, share=share, debug=False)
    return agent


def main() -> None:
    parser = argparse.ArgumentParser(description="Bootstrap auto-tiered Colab LLM + tool agent.")
    parser.add_argument("--tier", default="auto", choices=["auto", "L4_24GB", "A100_40GB", "A100_80GB"])
    parser.add_argument("--l4-model", default=DEFAULT_L4_24_MODEL)
    parser.add_argument("--a100-40-model", default=DEFAULT_A100_40_MODEL)
    parser.add_argument("--a100-80-model", default=DEFAULT_A100_80_MODEL)
    parser.add_argument("--a100-80-backend", default="llama", choices=["llama", "vllm", "ollama"])
    parser.add_argument("--context-len", type=int, default=0)
    parser.add_argument("--no-smoke-test", action="store_true")
    parser.add_argument("--no-ui", action="store_true")
    share_group = parser.add_mutually_exclusive_group()
    share_group.add_argument(
        "--share",
        action="store_true",
        help="Opt in to exposing the Web Workbench via a public HTTPS tunnel (Colab uses an inline iframe by default).",
    )
    share_group.add_argument(
        "--no-share",
        action="store_true",
        help="Keep public tunnel disabled (default; retained for compatibility).",
    )
    args = parser.parse_args()

    run_all(
        tier_override=args.tier,
        l4_24_model=args.l4_model,
        a100_40_model=args.a100_40_model,
        a100_80_model=args.a100_80_model,
        a100_80_backend=args.a100_80_backend,
        context_len_override=args.context_len,
        run_smoke_test=not args.no_smoke_test,
        launch_web_ui=not args.no_ui,
        share=bool(args.share and not args.no_share),
    )


if __name__ == "__main__":
    main()

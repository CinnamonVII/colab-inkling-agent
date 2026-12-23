"""Auto-tiered open LLM server + tool-calling agent for Google Colab Pro."""

from .agent import DEFAULT_SYSTEM_PROMPT, ToolAgent, ask_agent, stream_agent
from .agent_stack import (
    configure_agent_stack,
    load_skills_index_context,
    maybe_sync_agent_stack,
    sync_agent_stack,
)
from .bootstrap import bootstrap_setup, run_all
from .claude_harness import launch_claude_code
from .config import detect_gpu_and_tier, resolve_tier_config
from .evals import run_eval_suite
from .harness import CodingHarness, run_cli
from .mcp_hub import MCP_HUB, tool_mcp_call, tool_mcp_list_servers, tool_mcp_list_tools
from .memory import (
    configure_memory,
    list_sessions,
    load_memory_context,
    load_session,
    memory_list,
    memory_read,
    memory_search,
    memory_sync,
    memory_write,
    save_session,
)
from .proc_ssh import BG_MANAGER
from .slop_check import (
    ECOGPT_HUMANIZER_SLOP_INSTRUCTION,
    find_cliches,
    is_ecogpt_humanizer_model,
    post_answer_slop_check,
    slop_report,
    tool_check_slop,
)
from .tools import TOOL_DISPATCH, TOOL_SCHEMAS, execute_tool_call

__all__ = [
    "BG_MANAGER",
    "CodingHarness",
    "ECOGPT_HUMANIZER_SLOP_INSTRUCTION",
    "DEFAULT_SYSTEM_PROMPT",
    "MCP_HUB",
    "TOOL_DISPATCH",
    "TOOL_SCHEMAS",
    "ToolAgent",
    "ask_agent",
    "bootstrap_setup",
    "configure_agent_stack",
    "configure_memory",
    "detect_gpu_and_tier",
    "execute_tool_call",
    "find_cliches",
    "is_ecogpt_humanizer_model",
    "post_answer_slop_check",
    "launch_claude_code",
    "list_sessions",
    "load_memory_context",
    "load_session",
    "load_skills_index_context",
    "maybe_sync_agent_stack",
    "memory_list",
    "memory_read",
    "memory_search",
    "memory_sync",
    "memory_write",
    "resolve_tier_config",
    "run_all",
    "run_cli",
    "run_eval_suite",
    "slop_report",
    "save_session",
    "stream_agent",
    "sync_agent_stack",
    "tool_check_slop",
    "tool_mcp_call",
    "tool_mcp_list_servers",
    "tool_mcp_list_tools",
]

"""Auto-tiered open LLM server + tool-calling agent for Google Colab Pro."""

from .agent import DEFAULT_SYSTEM_PROMPT, ToolAgent, ask_agent, stream_agent
from .bootstrap import bootstrap_setup, run_all
from .config import detect_gpu_and_tier, resolve_tier_config
from .memory import configure_memory, load_memory_context, memory_list, memory_read, memory_sync, memory_write
from .tools import TOOL_DISPATCH, TOOL_SCHEMAS, execute_tool_call

__all__ = [
    "DEFAULT_SYSTEM_PROMPT",
    "TOOL_DISPATCH",
    "TOOL_SCHEMAS",
    "ToolAgent",
    "ask_agent",
    "bootstrap_setup",
    "configure_memory",
    "detect_gpu_and_tier",
    "execute_tool_call",
    "load_memory_context",
    "memory_list",
    "memory_read",
    "memory_sync",
    "memory_write",
    "resolve_tier_config",
    "run_all",
    "stream_agent",
]

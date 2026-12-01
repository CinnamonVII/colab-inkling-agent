"""Gradio web chat UI wired to ToolAgent."""

from __future__ import annotations

import inspect

import gradio as gr

from .agent import DEFAULT_SYSTEM_PROMPT, ToolAgent


def build_gradio_demo(agent: ToolAgent) -> gr.ChatInterface:
    """Create a Gradio 5 & 6 compatible ChatInterface for the tool-enabled agent."""
    default_temp = float(agent.config["default_temp"])
    default_top_p = float(agent.config["default_top_p"])

    def chat_fn(
        message,
        history,
        system_prompt,
        tools_enabled,
        max_tokens,
        temperature,
        top_p,
        show_thinking,
        max_tool_steps,
    ):
        yield from agent.stream(
            prompt=message,
            history=history,
            system_prompt=system_prompt,
            tools_enabled=bool(tools_enabled),
            max_tokens=int(max_tokens),
            temperature=float(temperature),
            top_p=float(top_p),
            show_thinking=bool(show_thinking),
            max_tool_steps=int(max_tool_steps),
        )

    chat_kwargs = {
        "fn": chat_fn,
        "title": f"{agent.config['tier']} — {agent.model_name}",
        "description": (
            f"Backend: `{agent.config['backend']}` | Context: `{agent.config['context_len']}` | "
            "Tools: `run_python`, `run_bash`, `read_file`, `write_file`, `list_files`, `web_search`, `fetch_url`, "
            "`memory_read`, `memory_write`, `memory_list`, `memory_sync`"
        ),
        "additional_inputs": [
            gr.Textbox(value=DEFAULT_SYSTEM_PROMPT, label="System Prompt", lines=3),
            gr.Checkbox(value=True, label="Enable Tools"),
            gr.Slider(minimum=256, maximum=8192, value=2048, step=256, label="Max Tokens"),
            gr.Slider(minimum=0.0, maximum=1.2, value=default_temp, step=0.05, label="Temperature"),
            gr.Slider(minimum=0.1, maximum=1.0, value=default_top_p, step=0.05, label="Top P"),
            gr.Checkbox(value=True, label="Show Thinking Tokens"),
            gr.Slider(minimum=1, maximum=12, value=6, step=1, label="Max Tool Steps"),
        ],
        "examples": [
            [
                "Inspect my current Colab directory, GPU specs, and PyTorch/CUDA versions using tools.",
                DEFAULT_SYSTEM_PROMPT,
                True,
                2048,
                default_temp,
                default_top_p,
                True,
                6,
            ],
            [
                "Write `/tmp/fib_fast.py` with a fast doubling Fibonacci function + pytest tests, then run pytest on it.",
                DEFAULT_SYSTEM_PROMPT,
                True,
                2048,
                default_temp,
                default_top_p,
                True,
                6,
            ],
            [
                "Search the web for latest Thinking Machines Inkling-2-Mini benchmarks and summarize them.",
                DEFAULT_SYSTEM_PROMPT,
                True,
                2048,
                default_temp,
                default_top_p,
                False,
                6,
            ],
        ],
    }

    if "type" in inspect.signature(gr.ChatInterface.__init__).parameters:
        chat_kwargs["type"] = "messages"

    return gr.ChatInterface(**chat_kwargs)


def launch_ui(agent: ToolAgent, share: bool = True, debug: bool = False) -> None:
    """Launch the interactive Gradio UI."""
    demo = build_gradio_demo(agent)
    demo.queue().launch(share=share, debug=debug)

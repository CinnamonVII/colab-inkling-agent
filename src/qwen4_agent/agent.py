"""Streaming OpenAI tool-calling agent tailored for Qwen 4 and gpt-oss."""

from __future__ import annotations

import json
import re
import time
from typing import Any, Callable, Iterator

from openai import OpenAI

from .agent_stack import (
    AGENT_STACK_CONFIG,
    load_skills_index_context,
    maybe_sync_agent_stack,
    select_relevant_skills_hint,
)
from .feedback import pop_pending_visuals
from .mcp_hub import MCP_HUB
from .memory import MEMORY_CONFIG, load_memory_context
from .slop_check import ECOGPT_HUMANIZER_SLOP_INSTRUCTION, is_ecogpt_humanizer_model, post_answer_slop_check
from .telemetry import load_self_knowledge_context
from .tools import TOOL_SCHEMAS, encode_image_data_url, execute_tool_call, get_active_tool_schemas, pop_pending_images
from .world import load_world_context

DEFAULT_SYSTEM_PROMPT = (
    "You are an autonomous software engineering and reasoning agent with living continuity, world reach, visual feedback, and empirical self-knowledge.\n"
    "Tools: read_file, edit_file (prefer for existing files), write_file, view_image, web_preview, render_blender_preview, ssh_screenshot, "
    "grep_search, glob_files, list_files, code_outline, code_references, code_diagnostics, run_bash, run_python, bg_*, todo_write, "
    "web_search, fetch_url, memory_* (including memory_profile_*, memory_fact_set, memory_journal_*), "
    "world_status, discord_inspect, discord_send, jellyfin_query, ssh_*, read_skill/list_skills/sync_agent_stack, mcp_*, self_reflect, self_log_lesson, check_slop.\n"
    "Rules:\n"
    "1. Inspect before editing (`code_outline`/`read_file`/`grep_search`). Keep internal reasoning terse—call tools immediately instead of narrating plans or stopping mid-trace.\n"
    "2. After building UIs, charts, or Blender scenes, visually verify them with `web_preview`, `render_blender_preview`, or `view_image`.\n"
    "3. Keep continuity alive via `memory_profile_set`/`memory_fact_set`/`memory_journal_add`, check real bridges with `world_status`, and audit what works with `self_reflect`/`self_log_lesson`.\n"
    "4. Base every claim strictly on observed tool outputs.\n"
    "5. Batch independent read-only calls (`read_file`, `grep_search`, `code_outline`) in parallel and verify code edits with diagnostics/tests.\n"
    "6. " + ECOGPT_HUMANIZER_SLOP_INSTRUCTION
)

_RAW_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
# Qwen4's Jinja template renders tool calls as <function=name><parameter=arg>...</parameter>.
_QWEN4_TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*<function=([^>\n]+)>\s*(.*?)\s*</function>\s*</tool_call>", re.DOTALL
)
_QWEN4_PARAM_RE = re.compile(r"<parameter=([^>\n]+)>\s*(.*?)\s*</parameter>", re.DOTALL)


def extract_text(content: Any) -> str:
    """Normalize plain string or structured content blocks to plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "\n".join(parts)
    return str(content)


def normalize_history(history: Any) -> list[dict[str, str]]:
    """Convert message dicts or legacy tuple pairs into OpenAI chat messages."""
    messages: list[dict[str, str]] = []
    for item in history or []:
        if isinstance(item, dict) and "role" in item and "content" in item:
            messages.append({"role": item["role"], "content": extract_text(item["content"])})
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            user_msg, bot_msg = item
            if user_msg is not None:
                messages.append({"role": "user", "content": extract_text(user_msg)})
            if bot_msg is not None:
                messages.append({"role": "assistant", "content": extract_text(bot_msg)})
    return messages


def _render_step_text(thinking_buf: str, answer_buf: str, show_thinking: bool) -> str:
    """Render current step thinking + answer monotonically."""
    if show_thinking and thinking_buf:
        if answer_buf:
            return f"[Thinking]\n{thinking_buf}\n[/Thinking]\n\n{answer_buf}"
        return f"[Thinking]\n{thinking_buf}"
    return answer_buf


def extract_fallback_tool_calls(text: str, step_idx: int) -> list[dict[str, Any]]:
    """Parse raw <tool_call>{...}</tool_call> payloads when a backend omits structured tool_calls."""
    parsed: list[dict[str, Any]] = []
    for idx, match in enumerate(_RAW_TOOL_CALL_RE.finditer(text)):
        try:
            payload = json.loads(match.group(1))
            name = payload.get("name")
            args = payload.get("arguments", {})
            if name:
                parsed.append(
                    {
                        "id": f"fallback_call_{step_idx}_{idx}",
                        "type": "function",
                        "function": {
                            "name": str(name),
                            "arguments": args if isinstance(args, str) else json.dumps(args),
                        },
                    }
                )
        except Exception:
            continue
    return parsed


def extract_qwen4_tool_calls(text: str, step_idx: int) -> list[dict[str, Any]]:
    """Parse Qwen4's native `<tool_call><function=...><parameter=...>` payloads."""
    parsed: list[dict[str, Any]] = []
    for idx, match in enumerate(_QWEN4_TOOL_CALL_RE.finditer(text)):
        name = match.group(1).strip()
        if not name:
            continue
        args: dict[str, Any] = {}
        for p_match in _QWEN4_PARAM_RE.finditer(match.group(2)):
            key = p_match.group(1).strip()
            raw = p_match.group(2).strip()
            try:
                args[key] = json.loads(raw)
            except (ValueError, TypeError):
                args[key] = raw
        parsed.append(
            {
                "id": f"qwen4_call_{step_idx}_{idx}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
        )
    return parsed


def _build_user_content(
    prompt: Any,
    images: list[str] | None = None,
    turn_context: str = "",
) -> Any:
    text = extract_text(prompt)
    if turn_context:
        text = f"{text}\n\n{turn_context}" if text else turn_context
    if not images:
        return text
    parts: list[dict[str, Any]] = [{"type": "text", "text": text}]
    for img in images:
        if not img:
            continue
        data_url = encode_image_data_url(img)
        parts.append({"type": "image_url", "image_url": {"url": data_url}})
    return parts if len(parts) > 1 else text


def build_stable_system_prompt(
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    extra_system_context: str = "",
    include_memory: bool = True,
) -> str:
    """Build the cacheable system prompt prefix (omitting fast-changing per-turn state)."""
    system_sections = [system_prompt]
    if extra_system_context:
        system_sections.append(extra_system_context)
    if include_memory:
        for block in (
            load_memory_context(),
            load_world_context(),
            load_skills_index_context(),
            MCP_HUB.load_index_context(),
        ):
            if block:
                system_sections.append(block)
    return "\n\n".join(system_sections)


def _create_stream(client: Any, req_kwargs: dict[str, Any]):
    with_usage = dict(req_kwargs)
    with_usage["stream_options"] = {"include_usage": True}
    try:
        return client.chat.completions.create(**with_usage)
    except TypeError:
        return client.chat.completions.create(**req_kwargs)
    except Exception as exc:
        if "stream_options" in str(exc).lower():
            return client.chat.completions.create(**req_kwargs)
        raise


def _mask_stale_tool_results(
    messages: list[dict[str, Any]],
    keep_recent_tools: int = 4,
    char_budget: int = 28000,
) -> None:
    """Compact oldest oversized tool outputs only when total tool payload exceeds `char_budget`."""
    tool_indices = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    if len(tool_indices) <= keep_recent_tools:
        return
    total_tool_chars = sum(len(str(messages[i].get("content", ""))) for i in tool_indices)
    if total_tool_chars <= char_budget:
        return
    for idx in tool_indices[:-keep_recent_tools]:
        content = str(messages[idx].get("content", ""))
        if len(content) <= 1200:
            continue
        tname = messages[idx].get("name", "tool")
        first_line = content.splitlines()[0][:160] if content else ""
        summary = f"[Earlier `{tname}` output omitted ({len(content)} chars): {first_line}]"
        total_tool_chars -= len(content) - len(summary)
        messages[idx]["content"] = summary
        if total_tool_chars <= char_budget:
            break


def stream_agent(
    client: Any,
    model_name: str,
    prompt: Any,
    history: Any = None,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    tools_enabled: bool = True,
    max_tokens: int = 8192,
    temperature: float = 1.0,
    top_p: float = 0.95,
    top_k: int | None = None,
    min_p: float | None = None,
    presence_penalty: float | None = None,
    reasoning_effort: str | None = None,
    show_thinking: bool = True,
    max_tool_steps: int = 16,
    include_memory: bool = True,
    tool_executor: Callable[[str, Any], str] | None = None,
    extra_system_context: str = "",
    images: list[str] | None = None,
    stats_out: dict[str, Any] | None = None,
    stable_system_prompt: str | None = None,
    turn_context: str = "",
    tool_schemas: list[dict[str, Any]] | None = None,
    verify_before_finish: Callable[[], str | None] | None = None,
    auto_slop_check: bool | None = None,
) -> Iterator[str]:
    """Run a streaming OpenAI tool-calling loop, yielding strictly monotonic cumulative text.

    ``auto_slop_check``: when True, run ``check_slop`` on the final answer
    and append its report after the answer. When None (default), this
    happens automatically iff ``model_name`` is the EcoGPT humanizer
    (contains ``ecogpt``/``humanizer``). Pass False to opt out.
    """
    maybe_sync_agent_stack()
    slop_check_enabled = (
        is_ecogpt_humanizer_model(model_name) if auto_slop_check is None else bool(auto_slop_check)
    )

    def _slop_suffix(answer_text: str) -> str:
        if not slop_check_enabled:
            return ""
        # Reuse the detector's formatting; model_name already matched, or
        # the caller explicitly enabled it, so pass a matching marker.
        block = post_answer_slop_check(answer_text, model_name, "ecogpt/humanizer")
        return f"\n\n{block}" if block else ""

    full_system_prompt = (
        stable_system_prompt
        if stable_system_prompt is not None
        else build_stable_system_prompt(
            system_prompt=system_prompt,
            extra_system_context=extra_system_context,
            include_memory=include_memory,
        )
    )
    turn_sections: list[str] = []
    if turn_context:
        turn_sections.append(turn_context)
    if include_memory:
        skill_hint = select_relevant_skills_hint(extract_text(prompt))
        if skill_hint:
            turn_sections.append(skill_hint)
        self_ctx = load_self_knowledge_context()
        if self_ctx:
            turn_sections.append(self_ctx)
    effective_turn_ctx = "\n\n".join(turn_sections)

    messages: list[dict[str, Any]] = [{"role": "system", "content": full_system_prompt}]
    messages.extend(normalize_history(history))
    messages.append(
        {
            "role": "user",
            "content": _build_user_content(prompt, images=images, turn_context=effective_turn_ctx),
        }
    )

    active_tools = (
        (tool_schemas if tool_schemas is not None else get_active_tool_schemas())
        if tools_enabled
        else None
    )

    exec_fn = tool_executor or execute_tool_call
    transcript_prefix = ""
    steps_limit = max(1, int(max_tool_steps)) if tools_enabled else 1
    last_failed_call: tuple[str, str] | None = None
    verification_nudges = 0

    extra_sampling: dict[str, Any] = {}
    # top_k/min_p are llama.cpp sampling knobs, not OpenAI API parameters: the
    # SDK rejects them as keyword arguments, so they travel in extra_body and
    # are merged into the request JSON the server reads.
    extra_body: dict[str, Any] = {}
    if top_k is not None:
        extra_body["top_k"] = int(top_k)
    if min_p is not None:
        extra_body["min_p"] = float(min_p)
    if extra_body:
        extra_sampling["extra_body"] = extra_body
    if presence_penalty is not None:
        extra_sampling["presence_penalty"] = float(presence_penalty)
    if reasoning_effort:
        extra_sampling["reasoning_effort"] = reasoning_effort

    t0 = time.perf_counter()
    first_token_t: float | None = None
    model_gen_s = 0.0
    total_chars = 0
    prompt_tokens = 0
    completion_tokens = 0

    def _update_stats(active_step_first_t: float | None = None) -> None:
        if stats_out is None:
            return
        now = time.perf_counter()
        elapsed = max(1e-6, now - t0)
        ttft = (first_token_t - t0) if first_token_t is not None else elapsed
        gen_toks = completion_tokens or max(0, total_chars // 4)
        active_s = max(0.0, now - active_step_first_t) if active_step_first_t is not None else 0.0
        gen_window = max(1e-6, model_gen_s + active_s) if (model_gen_s > 0 or active_step_first_t is not None) else max(1e-6, now - (first_token_t or t0))
        stats_out.clear()
        stats_out.update(
            {
                "elapsed_s": round(elapsed, 3),
                "ttft_s": round(ttft, 3),
                "prompt_tokens": int(prompt_tokens),
                "completion_tokens": int(gen_toks),
                "tok_per_s": round(gen_toks / gen_window, 1) if gen_toks > 0 else 0.0,
                "usage_exact": completion_tokens > 0,
            }
        )

    try:
        for step in range(steps_limit):
            req_kwargs: dict[str, Any] = {
                "model": model_name,
                "messages": messages,
                "max_tokens": int(max_tokens),
                "temperature": float(temperature),
                "top_p": float(top_p),
                "stream": True,
                **extra_sampling,
            }
            if active_tools:
                req_kwargs["tools"] = active_tools
                req_kwargs["tool_choice"] = "auto"

            stream = _create_stream(client, req_kwargs)

            thinking_buf = ""
            answer_buf = ""
            tool_calls_by_idx: dict[int, dict[str, Any]] = {}
            finish_reason = None
            step_first_token_t: float | None = None

            for chunk in stream:
                usage = getattr(chunk, "usage", None)
                if usage is not None:
                    prompt_tokens = max(prompt_tokens, int(getattr(usage, "prompt_tokens", 0) or 0))
                    completion_tokens += int(getattr(usage, "completion_tokens", 0) or 0)

                if not getattr(chunk, "choices", None):
                    continue
                choice0 = chunk.choices[0]
                if getattr(choice0, "finish_reason", None):
                    finish_reason = choice0.finish_reason
                delta = choice0.delta
                reasoning_piece = (
                    getattr(delta, "reasoning_content", None)
                    or getattr(delta, "reasoning", None)
                    or ""
                )
                content_piece = getattr(delta, "content", None) or ""
                tc_deltas = getattr(delta, "tool_calls", None) or []

                if reasoning_piece or content_piece or tc_deltas:
                    now_tok = time.perf_counter()
                    if first_token_t is None:
                        first_token_t = now_tok
                    if step_first_token_t is None:
                        step_first_token_t = now_tok

                if reasoning_piece:
                    thinking_buf += reasoning_piece
                    total_chars += len(reasoning_piece)
                if content_piece:
                    answer_buf += content_piece
                    total_chars += len(content_piece)

                for tc in tc_deltas:
                    idx = tc.index if getattr(tc, "index", None) is not None else 0
                    entry = tool_calls_by_idx.setdefault(
                        idx,
                        {
                            "id": f"call_{step}_{idx}",
                            "type": "function",
                            "function": {"name": "", "arguments": ""},
                        },
                    )
                    if getattr(tc, "id", None):
                        entry["id"] = tc.id
                    fn = getattr(tc, "function", None)
                    if fn is not None:
                        if getattr(fn, "name", None):
                            entry["function"]["name"] += fn.name
                        if getattr(fn, "arguments", None):
                            entry["function"]["arguments"] += fn.arguments
                            total_chars += len(fn.arguments)

                _update_stats(step_first_token_t)
                step_text = _render_step_text(thinking_buf, answer_buf, show_thinking)
                if step_text:
                    yield transcript_prefix + step_text

            if step_first_token_t is not None:
                model_gen_s += max(1e-6, time.perf_counter() - step_first_token_t)
                _update_stats(None)

            ordered_tool_calls = [tool_calls_by_idx[i] for i in sorted(tool_calls_by_idx)]
            if tools_enabled and not ordered_tool_calls and "<tool_call>" in answer_buf:
                ordered_tool_calls = extract_fallback_tool_calls(answer_buf, step) or extract_qwen4_tool_calls(
                    answer_buf, step
                )

            step_final = _render_step_text(thinking_buf, answer_buf, show_thinking)
            if step_final:
                transcript_prefix += step_final
                if not transcript_prefix.endswith("\n"):
                    transcript_prefix += "\n"

            if not ordered_tool_calls:
                if (
                    verify_before_finish is not None
                    and verification_nudges < 1
                    and finish_reason != "length"
                    and step < steps_limit - 1
                ):
                    issue_note = verify_before_finish()
                    if issue_note:
                        verification_nudges += 1
                        messages.append({"role": "assistant", "content": answer_buf or ""})
                        messages.append({"role": "user", "content": issue_note})
                        continue
                if finish_reason == "length":
                    trunc_note = f"\n\n[Truncated at max_tokens={int(max_tokens)}: increase Max Tokens in Settings if the answer was cut short.]"
                    yield (transcript_prefix or "(truncated before output)") + trunc_note + _slop_suffix(answer_buf)
                elif not transcript_prefix:
                    yield "(no text returned)"
                elif slop_check_enabled and answer_buf.strip():
                    yield transcript_prefix.rstrip("\n") + _slop_suffix(answer_buf)
                return

            assistant_msg = {
                "role": "assistant",
                "content": answer_buf or "",
                "tool_calls": [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {
                            "name": tc["function"]["name"],
                            "arguments": tc["function"]["arguments"] or "{}",
                        },
                    }
                    for tc in ordered_tool_calls
                ],
            }
            messages.append(assistant_msg)

            for tc in ordered_tool_calls:
                fn_name = tc["function"]["name"]
                raw_args = tc["function"]["arguments"] or "{}"
                transcript_prefix += f"\n[Tool Call: `{fn_name}`]\nArgs: `{raw_args}`\n"
                yield transcript_prefix

                tool_output = exec_fn(fn_name, raw_args)
                sig = (fn_name, raw_args.strip())
                if tool_output.startswith("ERROR"):
                    if last_failed_call == sig:
                        tool_output += (
                            "\n[Loop Guard] You repeated the exact same failing call twice. "
                            "Inspect inputs with `read_file`/`grep_search` or change strategy."
                        )
                    last_failed_call = sig
                else:
                    last_failed_call = None

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": fn_name,
                        "content": tool_output,
                    }
                )

                preview = (
                    tool_output
                    if len(tool_output) <= 1200
                    else tool_output[:400] + "\n... [preview truncated] ...\n" + tool_output[-750:]
                )
                transcript_prefix += f"[Tool Result]\n```text\n{preview}\n```\n\n"
                yield transcript_prefix

            _mask_stale_tool_results(messages)

            attached_visuals = pop_pending_visuals()
            if attached_visuals:
                img_parts: list[dict[str, Any]] = [
                    {
                        "type": "text",
                        "text": "Visual feedback image(s) captured during the last tool round:",
                    }
                ]
                for item in attached_visuals:
                    img_parts.append({"type": "image_url", "image_url": {"url": item["data_url"]}})
                    transcript_prefix += f"[Visual Feedback: {item['label']}]({item['url']})\n\n"
                messages.append({"role": "user", "content": img_parts})
                yield transcript_prefix

        messages.append(
            {
                "role": "user",
                "content": (
                    "Tool step budget reached. Provide your final answer now using only the tool results already observed."
                ),
            }
        )
        final_stream = _create_stream(
            client,
            {
                "model": model_name,
                "messages": messages,
                "max_tokens": int(max_tokens),
                "temperature": float(temperature),
                "top_p": float(top_p),
                "stream": True,
                **extra_sampling,
            },
        )
        thinking_buf = ""
        answer_buf = ""
        final_step_first_t: float | None = None
        for chunk in final_stream:
            usage = getattr(chunk, "usage", None)
            if usage is not None:
                completion_tokens += int(getattr(usage, "completion_tokens", 0) or 0)
            if not getattr(chunk, "choices", None):
                continue
            delta = chunk.choices[0].delta
            r_piece = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None) or ""
            c_piece = getattr(delta, "content", None) or ""
            if r_piece or c_piece:
                now_tok = time.perf_counter()
                if first_token_t is None:
                    first_token_t = now_tok
                if final_step_first_t is None:
                    final_step_first_t = now_tok
            thinking_buf += r_piece
            answer_buf += c_piece
            total_chars += len(r_piece) + len(c_piece)
            _update_stats(final_step_first_t)
            step_text = _render_step_text(thinking_buf, answer_buf, show_thinking)
            if step_text:
                yield transcript_prefix + step_text
        if final_step_first_t is not None:
            model_gen_s += max(1e-6, time.perf_counter() - final_step_first_t)
        if slop_check_enabled and answer_buf.strip():
            final_text = _render_step_text(thinking_buf, answer_buf, show_thinking)
            yield transcript_prefix + final_text + _slop_suffix(answer_buf)
    finally:
        _update_stats(None)


def ask_agent(client: Any, model_name: str, prompt: str, **kwargs) -> str:
    """Stream agent output incrementally to stdout and return the full transcript."""
    stats: dict[str, Any] = {}
    if "stats_out" not in kwargs:
        kwargs["stats_out"] = stats
    else:
        stats = kwargs["stats_out"]
    t0 = time.perf_counter()
    printed_len = 0
    full_text = ""
    for full_text in stream_agent(client=client, model_name=model_name, prompt=prompt, **kwargs):
        delta = full_text[printed_len:]
        if delta:
            print(delta, end="", flush=True)
            printed_len = len(full_text)
    elapsed = stats.get("elapsed_s", time.perf_counter() - t0)
    ttft = stats.get("ttft_s", elapsed)
    tps = stats.get("tok_per_s", 0.0)
    toks = stats.get("completion_tokens", 0)
    print(f"\n\n--- Completed in {elapsed:.1f}s | TTFT {ttft:.2f}s | {toks} tok ({tps:.1f} tok/s) ---")
    return full_text


class ToolAgent:
    """Convenience wrapper binding an OpenAI client, served model ID, and tier defaults."""

    def __init__(self, config: dict, model_name: str, client: Any | None = None):
        self.config = config
        self.model_name = model_name
        self.client = client or OpenAI(base_url=config["api_base_url"], api_key="colab-local")
        self.last_stats: dict[str, Any] = {}
        self._prompt_cache_key: tuple[Any, ...] | None = None
        self._cached_system_prompt: str | None = None
        self._cached_tool_schemas: list[dict[str, Any]] | None = None

    def invalidate_prompt_cache(self) -> None:
        """Reset cached system prompt and active tool schemas (e.g. after /sync, /clear, /compact)."""
        self._prompt_cache_key = None
        self._cached_system_prompt = None
        self._cached_tool_schemas = None

    def _ensure_prompt_cache(self, kwargs: dict[str, Any]) -> None:
        sys_prompt = kwargs.get("system_prompt", DEFAULT_SYSTEM_PROMPT)
        extra_ctx = kwargs.get("extra_system_context", "")
        include_mem = kwargs.get("include_memory", True)
        cache_key = (
            sys_prompt,
            extra_ctx,
            bool(include_mem),
            str(MEMORY_CONFIG.memory_dir),
            str(AGENT_STACK_CONFIG.skills_dir),
        )
        if self._prompt_cache_key != cache_key or self._cached_system_prompt is None:
            self._cached_system_prompt = build_stable_system_prompt(
                system_prompt=sys_prompt,
                extra_system_context=extra_ctx,
                include_memory=bool(include_mem),
            )
            self._cached_tool_schemas = get_active_tool_schemas()
            self._prompt_cache_key = cache_key

    def _with_sampling_defaults(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        merged = dict(kwargs)
        if merged.get("temperature") is None:
            merged["temperature"] = float(self.config["default_temp"])
        if merged.get("top_p") is None:
            merged["top_p"] = float(self.config["default_top_p"])
        for config_key, kwarg in (
            ("default_top_k", "top_k"),
            ("default_min_p", "min_p"),
            ("default_presence_penalty", "presence_penalty"),
            ("default_reasoning_effort", "reasoning_effort"),
        ):
            if merged.get(kwarg) is None and self.config.get(config_key) is not None:
                merged[kwarg] = self.config[config_key]
        if merged.get("auto_slop_check") is None:
            # Served id can be a generic alias; the configured ref names
            # the EcoGPT humanizer, so detect from both.
            merged["auto_slop_check"] = is_ecogpt_humanizer_model(
                self.model_name,
                self.config.get("model_ref"),
                self.config.get("fallback_model_ref"),
            )
        if merged.get("stats_out") is None:
            merged["stats_out"] = self.last_stats
        if merged.get("stable_system_prompt") is None:
            self._ensure_prompt_cache(merged)
            merged["stable_system_prompt"] = self._cached_system_prompt
        if merged.get("tool_schemas") is None and merged.get("tools_enabled", True):
            self._ensure_prompt_cache(merged)
            merged["tool_schemas"] = self._cached_tool_schemas
        return merged

    def stream(self, prompt: Any, history: Any = None, **kwargs) -> Iterator[str]:
        return stream_agent(
            client=self.client,
            model_name=self.model_name,
            prompt=prompt,
            history=history,
            **self._with_sampling_defaults(kwargs),
        )

    def ask(self, prompt: str, **kwargs) -> str:
        return ask_agent(
            client=self.client,
            model_name=self.model_name,
            prompt=prompt,
            **self._with_sampling_defaults(kwargs),
        )

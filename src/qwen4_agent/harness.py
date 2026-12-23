"""Custom Claude Code / Codex / Antigravity-style coding harness and interactive CLI.

This built-in harness is kept in full (it also powers the Web Workbench UI).
Since Claude Code is now available on the VM, the ``qwen4`` CLI defaults to the
real Claude Code harness from :mod:`qwen4_agent.claude_harness`; use
``qwen4 --harness custom`` to get this interactive REPL instead.
"""

from __future__ import annotations

import argparse
import difflib
import os
import re
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

import requests

from .agent import DEFAULT_SYSTEM_PROMPT, ToolAgent, extract_text, normalize_history
from .agent_stack import (
    AGENT_STACK_CONFIG,
    configure_agent_stack,
    sync_agent_stack,
    tool_list_skills,
)
from .audit import (
    AUDIT_MODE_GUIDANCE,
    tool_audit_fetch_npm_package,
    tool_audit_fetch_wp_plugin,
    tool_audit_scan_code,
)
from .code_intel import tool_code_diagnostics
from .mcp_hub import tool_mcp_list_servers
from .slop_check import ECOGPT_HUMANIZER_SLOP_INSTRUCTION, is_ecogpt_humanizer_model
from .memory import (
    list_sessions,
    load_session,
    memory_journal_add,
    memory_journal_recent,
    memory_list,
    memory_profile_get,
    memory_sync,
    save_session,
)
from .proc_ssh import BG_MANAGER, tool_ssh_hosts
from .telemetry import tool_self_reflect
from .tools import (
    MUTATING_TOOLS,
    execute_tool_call,
    get_session_todos,
    set_harness_hooks,
    set_session_todos,
)
from .world import tool_world_status

MAX_PROJECT_DOC_CHARS = 3500
VALID_MODES = ("auto", "ask", "plan", "audit")

HELP_TEXT = """Available harness commands:
  /help                         Show this command reference
  /mode [auto|ask|plan|audit]   View or switch mode (`plan`=read-only, `audit`=WP/npm white-box security audit)
  /audit [wp:slug|npm:pkg|path] Switch to audit mode, optionally fetch WP plugin / npm package & run static scan
  /compact [focus]       Summarize older turns to free context window space
  /diff                  Show unified diffs from this session (+ git status if in repo)
  /undo                  Revert the most recent write_file / edit_file change
  /todo                  Display the current task checklist
  /status                Show model, context usage, live tok/s telemetry, mode, skills & MCP count
  /world                 Show Private Memory, SSH reach, Discord, Jellyfin & visual preview readiness
  /reflect [scope]       Show honest empirical scorecard of tools, skills, MCPs & unused overhead
  /profile [section]     Display the living identity profile (`memory/profile.json`)
  /journal [limit]       Show recent episodic session journal entries & open threads
  /sessions              List persisted sessions saved under `memory/sessions/`
  /save [id]             Save session transcript (append `sync` to push to GitHub)
  /resume [id|latest]    Restore a previously saved session + task checklist
  /eval [quick]          Run live tool-use, coding & tok/s eval suite against the active model
  /bg                    Show active/exited background processes
  /ssh                   Show configured SSH host aliases and key status
  /skills                List synced agent-stack skills
  /mcp                   List synced agent-stack MCP servers
  /memory                List persistent GitHub memory files
  /sync                  Pull latest agent-stack updates immediately
  /clear                 Reset conversation history and task checklist
  /exit                  Exit the interactive CLI"""


@dataclass
class FileEditRecord:
    path: Path
    existed: bool
    prev_text: str | None
    new_text: str


def estimate_tokens(messages: list[dict[str, Any]]) -> int:
    """Fast character-based token estimate (~4 chars/token) for context budgeting."""
    total_chars = sum(len(str(m.get("content", ""))) + 16 for m in messages)
    return max(1, total_chars // 4)


def load_project_instructions(workdir: str | Path | None = None) -> str:
    """Auto-discover AGENTS.md / CLAUDE.md walking from `workdir` up to git root."""
    cur = Path(workdir or Path.cwd()).resolve()
    candidates: list[Path] = []
    visited: list[Path] = []
    for parent in [cur, *cur.parents]:
        visited.append(parent)
        if (parent / ".git").exists():
            break
    for folder in reversed(visited):
        for fname in ("AGENTS.md", "CLAUDE.md"):
            p = folder / fname
            if p.is_file():
                candidates.append(p)

    if not candidates:
        return ""

    blocks: list[str] = []
    remaining = MAX_PROJECT_DOC_CHARS
    for p in candidates:
        text = p.read_text(encoding="utf-8", errors="replace").strip()
        if not text:
            continue
        snippet = text[:remaining]
        blocks.append(f"### {p}\n{snippet}")
        remaining -= len(snippet)
        if remaining <= 120:
            break
    if not blocks:
        return ""
    return "[PROJECT INSTRUCTIONS (`AGENTS.md` / `CLAUDE.md`)]\n" + "\n\n".join(blocks)


class CodingHarness:
    """Stateful coding-agent session providing diffs, undo, compaction, approval gates, and slash commands."""

    def __init__(
        self,
        agent: ToolAgent,
        workdir: str | Path | None = None,
        mode: str = "auto",
        approval_cb: Callable[[str, str], bool | str] | None = None,
        auto_compact_ratio: float = 0.75,
    ) -> None:
        if mode not in VALID_MODES:
            raise ValueError(f"Unsupported mode '{mode}'. Choose from {VALID_MODES}.")
        self.agent = agent
        self.workdir = Path(workdir or Path.cwd()).resolve()
        self.mode = mode
        self.approval_cb = approval_cb
        self.auto_compact_ratio = float(auto_compact_ratio)
        self.session_id = datetime.now(timezone.utc).strftime("session_%Y%m%d_%H%M%S")
        self.auto_save_sessions = True
        self.history: list[dict[str, str]] = []
        self.edit_history: list[FileEditRecord] = []
        self.always_allowed_tools: set[str] = set()
        self._preserve_compacted_history = False
        set_session_todos([])
        self.bind_hooks()

    def bind_hooks(self) -> None:
        set_harness_hooks(on_file_change=self._on_file_change)

    def _on_file_change(self, path: Path, existed: bool, prev_text: str | None, new_text: str) -> None:
        self.edit_history.append(
            FileEditRecord(path=path, existed=existed, prev_text=prev_text, new_text=new_text)
        )

    def _guarded_execute(self, fn_name: str, raw_args: Any) -> str:
        args_str = raw_args if isinstance(raw_args, str) else str(raw_args)
        if fn_name in MUTATING_TOOLS:
            if self.mode == "plan":
                return (
                    f"BLOCKED (plan mode): mutating tool `{fn_name}` is disabled. "
                    "Inspect with read-only tools or present your plan and ask user to switch to `/mode auto`."
                )
            if self.mode == "ask" and fn_name not in self.always_allowed_tools:
                if self.approval_cb is None:
                    return (
                        f"DENIED (ask mode): interactive confirmation required for `{fn_name}` "
                        f"with args `{args_str[:200]}`."
                    )
                decision = self.approval_cb(fn_name, args_str)
                if isinstance(decision, str):
                    norm = decision.strip().lower()
                    if norm in ("a", "always"):
                        self.always_allowed_tools.add(fn_name)
                    elif norm not in ("y", "yes", "true"):
                        return f"DENIED by user before executing `{fn_name}`."
                elif not decision:
                    return f"DENIED by user before executing `{fn_name}`."

        return execute_tool_call(fn_name, raw_args)

    def _is_ecogpt_humanizer(self) -> bool:
        config = getattr(self.agent, "config", {}) or {}
        return is_ecogpt_humanizer_model(
            getattr(self.agent, "model_name", ""),
            config.get("model_ref"),
            config.get("fallback_model_ref"),
        )

    def _build_static_system_context(self) -> str:
        """Stable workspace + AGENTS.md prefix (kept invariant across turns for KV-cache hits)."""
        sections: list[str] = [f"[WORKSPACE]\nWorking directory: `{self.workdir}`"]
        if self._is_ecogpt_humanizer():
            sections.append(
                "[ECOGPT HUMANIZER — MANDATORY POST-ANSWER SLOP CHECK]\n"
                + ECOGPT_HUMANIZER_SLOP_INSTRUCTION
            )
        proj_docs = load_project_instructions(self.workdir)
        if proj_docs:
            sections.append(proj_docs)
        return "\n\n".join(sections)

    def _build_turn_state_context(self, extra_turn_context: str = "") -> str:
        """Mutable per-turn state (mode, todos, follow-up hints) appended to the latest user turn."""
        sections: list[str] = [f"[HARNESS MODE]\nMode: `{self.mode}`"]
        if self._is_ecogpt_humanizer():
            sections.append(
                "[REMINDER — ECOGPT HUMANIZER]\n"
                "After you answer, ALWAYS run `check_slop` on your final answer "
                "text to get its cliches and include that report after the answer."
            )
        if self.mode == "plan":
            sections.append("Mode is `plan` (read-only). Mutating tools are disabled; produce a concrete plan.")
        elif self.mode == "audit":
            sections.append(AUDIT_MODE_GUIDANCE)
        todos = get_session_todos()
        if todos:
            markers = {"pending": "[ ]", "in_progress": "[~]", "completed": "[x]"}
            sections.append(
                "[ACTIVE TASK CHECKLIST]\n"
                + "\n".join(f"{markers[t['status']]} {t['title']}" for t in todos)
            )
        if extra_turn_context:
            sections.append(extra_turn_context)
        return "\n\n".join(sections)

    def _build_extra_system_context(self) -> str:
        return self._build_static_system_context() + "\n\n" + self._build_turn_state_context()

    def estimated_context_tokens(self) -> int:
        msgs = [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT + "\n" + self._build_extra_system_context()}]
        msgs.extend(self.history)
        return estimate_tokens(msgs)

    def stream_compact_history(
        self,
        focus: str = "",
        show_thinking: bool = True,
        auto: bool = False,
    ) -> Iterator[str]:
        """Stream context compaction output, update history, and yield the final summary."""
        if len(self.history) <= 4:
            yield "Nothing to compact yet (4 or fewer messages in history)."
            return

        older = self.history[:-4]
        recent = self.history[-4:]
        before_tokens = self.estimated_context_tokens()
        convo_text = "\n\n".join(f"[{m['role'].upper()}]\n{m['content'][:2000]}" for m in older)
        focus_note = f"\nFocus especially on: {focus}" if focus.strip() else ""
        prompt = (
            "Summarize this coding/agent conversation concisely so work can continue without losing context. "
            "Preserve: key user goals, exact file paths/symbols changed, command/test outcomes, errors, and open next steps."
            f"{focus_note}\n\n{convo_text[:18000]}"
        )
        prefix = "Auto-Compact: " if auto else ""
        pending_hdr = f"{prefix}Compacting {len(older)} older messages (~{before_tokens} est. tokens)..."
        yield f"[Compacted Summary: {pending_hdr}]\n"

        thinking_buf = ""
        summary_buf = ""
        try:
            resp = self.agent.client.chat.completions.create(
                model=self.agent.model_name,
                messages=[
                    {"role": "system", "content": "Produce a dense technical handoff summary."},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=768,
                temperature=0.2,
                stream=True,
            )
            if hasattr(resp, "choices"):
                msg0 = resp.choices[0].message
                thinking_buf = (getattr(msg0, "reasoning_content", None) or "").strip()
                summary_buf = (getattr(msg0, "content", None) or "").strip()
            else:
                for chunk in resp:
                    if not getattr(chunk, "choices", None):
                        continue
                    delta = chunk.choices[0].delta
                    r_piece = (
                        getattr(delta, "reasoning_content", None)
                        or getattr(delta, "reasoning", None)
                        or ""
                    )
                    c_piece = getattr(delta, "content", None) or ""
                    if r_piece:
                        thinking_buf += r_piece
                    if c_piece:
                        summary_buf += c_piece
                    if r_piece or c_piece:
                        think_part = (
                            f"[Thinking]\n{thinking_buf}"
                            + ("\n[/Thinking]\n\n" if summary_buf else "")
                            if (show_thinking and thinking_buf)
                            else ""
                        )
                        if summary_buf:
                            yield f"{think_part}[Compacted Summary: {pending_hdr}]\n{summary_buf}"
                        elif think_part:
                            yield think_part
        except Exception:
            summary_buf = ""

        summary_text = summary_buf.strip()
        if not summary_text:
            lines = [f"- {m['role']}: {m['content'].splitlines()[0][:140]}" for m in older if m["content"].strip()]
            summary_text = "\n".join(lines[:12]) or "(compacted prior conversation)"

        self.history = [
            {"role": "assistant", "content": f"[COMPACTED SESSION SUMMARY]\n{summary_text}"},
            *recent,
        ]
        self._preserve_compacted_history = True
        if hasattr(self.agent, "invalidate_prompt_cache"):
            self.agent.invalidate_prompt_cache()
        try:
            memory_journal_add(
                summary=summary_text[:900],
                session_id=self.session_id,
                sync=False,
            )
        except Exception:
            pass
        after_tokens = self.estimated_context_tokens()
        stats_hdr = f"{prefix}Compacted {len(older)} older messages (~{before_tokens} -> ~{after_tokens} est. tokens)."
        think_final = f"[Thinking]\n{thinking_buf}\n[/Thinking]\n\n" if (show_thinking and thinking_buf) else ""
        yield f"{think_final}[Compacted Summary: {stats_hdr}]\n{summary_text}\n[/Compacted Summary]"

    def compact_history(self, focus: str = "") -> str:
        """Summarize older turns via the active model while keeping the latest 2 turns verbatim."""
        out = ""
        for chunk in self.stream_compact_history(focus=focus, show_thinking=False):
            out = chunk
        return out

    def format_diff(self) -> str:
        """Show unified diffs for session file changes plus `git status --short` if inside a git repo."""
        chunks: list[str] = []
        if self.edit_history:
            latest_by_path: dict[Path, list[FileEditRecord]] = {}
            for rec in self.edit_history:
                latest_by_path.setdefault(rec.path, []).append(rec)
            for p, recs in latest_by_path.items():
                first = recs[0]
                last = recs[-1]
                old_lines = (first.prev_text or "").splitlines(keepends=True)
                new_lines = last.new_text.splitlines(keepends=True)
                diff = "".join(
                    difflib.unified_diff(
                        old_lines,
                        new_lines,
                        fromfile=f"before/{p.name}" + (" (new file)" if not first.existed else ""),
                        tofile=f"after/{p.name}",
                        n=2,
                    )
                )
                chunks.append(diff or f"--- {p}: no net diff ---")
        else:
            chunks.append("No file edits recorded in this harness session yet.")

        git_check = subprocess.run(
            ["git", "-C", str(self.workdir), "status", "--short"],
            capture_output=True,
            text=True,
        )
        if git_check.returncode == 0 and git_check.stdout.strip():
            chunks.append(f"[git status --short]\n{git_check.stdout.strip()}")
        return "\n\n".join(chunks)

    def undo_last_edit(self) -> str:
        """Revert the most recent write_file / edit_file change recorded in this session."""
        if not self.edit_history:
            return "Nothing to undo (no edits recorded in this session)."
        rec = self.edit_history.pop()
        if not rec.existed:
            if rec.path.exists():
                rec.path.unlink()
            return f"Reverted: removed newly created file {rec.path}"
        rec.path.write_text(rec.prev_text or "", encoding="utf-8")
        return f"Reverted {rec.path} to its state prior to the last edit."

    def format_status(self) -> str:
        est = self.estimated_context_tokens()
        ctx_limit = int(self.agent.config.get("context_len", 32768))
        pct = min(100.0, (est / max(ctx_limit, 1)) * 100.0)
        todos = get_session_todos()
        st = getattr(self.agent, "last_stats", {}) or {}
        perf = (
            f"Last turn: {st.get('tok_per_s', 0.0)} tok/s | TTFT {st.get('ttft_s', 0.0)}s | "
            f"{st.get('completion_tokens', 0)} tok"
            if st
            else "Last turn: -"
        )
        return (
            f"Tier: {self.agent.config.get('tier', 'custom')} | "
            f"Model: {self.agent.model_name} | Backend: {self.agent.config.get('backend', 'openai')}\n"
            f"Session: `{self.session_id}` | Workdir: {self.workdir} | Mode: {self.mode} | History: {len(self.history)} msgs\n"
            f"Context: ~{est} / {ctx_limit} tokens ({pct:.1f}%) | "
            f"Session edits: {len(self.edit_history)} | Todos: {len(todos)}\n"
            f"{perf} | Agent-stack SHA: {AGENT_STACK_CONFIG.last_remote_sha[:8] or 'not synced'}"
        )

    def _save_current_session(self, session_id: str | None = None) -> Path:
        sid = session_id or self.session_id
        self.session_id = sid
        return save_session(
            session_id=sid,
            history=self.history,
            todos=get_session_todos(),
            mode=self.mode,
            model_name=self.agent.model_name,
        )

    def handle_command(self, line: str) -> tuple[bool, str]:
        """Handle slash commands like /mode, /compact, /diff, /undo. Returns (is_exit, message)."""
        stripped = line.strip()
        parts = stripped.split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd in ("/exit", "/quit"):
            return True, "Exiting harness session."
        if cmd == "/help":
            return False, HELP_TEXT
        if cmd == "/mode":
            if not arg:
                return False, f"Current mode: `{self.mode}` (options: {', '.join(VALID_MODES)})"
            if arg not in VALID_MODES:
                return False, f"Invalid mode `{arg}`. Choose from: {', '.join(VALID_MODES)}"
            self.mode = arg
            return False, f"Switched mode to `{self.mode}`."
        if cmd == "/audit":
            self.mode = "audit"
            if not arg:
                return (
                    False,
                    "Switched mode to `audit` (white-box WordPress & npm security auditing).\n"
                    "Usage:\n"
                    "  /audit wp:<plugin-slug>    Fetch WordPress.org plugin & run static audit\n"
                    "  /audit npm:<package>       Fetch npm package tarball & run static audit\n"
                    "  /audit <local_path>        Run static audit on a local directory/file",
                )
            if arg.lower().startswith("wp:"):
                slug = arg[3:].strip()
                fetch_out = tool_audit_fetch_wp_plugin(slug)
                if fetch_out.startswith("ERROR"):
                    return False, fetch_out
                path_m = re.search(r"- Local Path\s*:\s*(.+)", fetch_out)
                scan_out = tool_audit_scan_code(path_m.group(1).strip(), ecosystem="wordpress") if path_m else ""
                return False, f"{fetch_out}\n\n{scan_out}".strip()
            if arg.lower().startswith("npm:"):
                pkg = arg[4:].strip()
                fetch_out = tool_audit_fetch_npm_package(pkg)
                if fetch_out.startswith("ERROR"):
                    return False, fetch_out
                path_m = re.search(r"- Local Path\s*:\s*(.+)", fetch_out)
                scan_out = tool_audit_scan_code(path_m.group(1).strip(), ecosystem="npm") if path_m else ""
                return False, f"{fetch_out}\n\n{scan_out}".strip()
            return False, tool_audit_scan_code(arg, ecosystem="auto")
        if cmd == "/compact":
            return False, self.compact_history(focus=arg)
        if cmd == "/diff":
            return False, self.format_diff()
        if cmd == "/undo":
            return False, self.undo_last_edit()
        if cmd == "/todo":
            todos = get_session_todos()
            if not todos:
                return False, "No tasks in checklist."
            markers = {"pending": "[ ]", "in_progress": "[~]", "completed": "[x]"}
            return False, "\n".join(f"{markers[t['status']]} {t['title']}" for t in todos)
        if cmd == "/status":
            return False, self.format_status()
        if cmd == "/world":
            return False, tool_world_status()
        if cmd == "/reflect":
            return False, tool_self_reflect(scope=arg or "all")
        if cmd == "/profile":
            return False, memory_profile_get(section=arg)
        if cmd == "/journal":
            try:
                lim = int(arg) if arg.strip() else 6
            except ValueError:
                lim = 6
            return False, memory_journal_recent(limit=lim)
        if cmd == "/sessions":
            rows = list_sessions()
            if not rows:
                return False, "No saved sessions found in `memory/sessions/`."
            return False, "\n".join(
                f"- `{r['session_id']}` ({r['messages']} msgs, {r['updated_at'][:19]}): {r['preview']}"
                for r in rows[:20]
            )
        if cmd == "/save":
            tokens = arg.split()
            do_sync = "sync" in tokens
            explicit_id = next((t for t in tokens if t != "sync"), None)
            saved_path = self._save_current_session(explicit_id)
            msg = f"Saved session `{self.session_id}` to `{saved_path}` ({len(self.history)} msgs)."
            if do_sync:
                msg += "\n" + memory_sync(commit_message=f"session: save {self.session_id}")
            return False, msg
        if cmd == "/resume":
            target_id = arg or "latest"
            try:
                data = load_session(target_id)
            except Exception as exc:
                return False, f"ERROR loading session `{target_id}`: {exc}"
            self.session_id = str(data.get("session_id", target_id))
            self.history = normalize_history(data.get("history") or [])
            self._preserve_compacted_history = True
            set_session_todos(data.get("todos") or [])
            if data.get("mode") in VALID_MODES:
                self.mode = data["mode"]
            if hasattr(self.agent, "invalidate_prompt_cache"):
                self.agent.invalidate_prompt_cache()
            return False, f"Resumed `{self.session_id}` ({len(self.history)} msgs, mode={self.mode})."
        if cmd == "/eval":
            from .evals import run_eval_suite

            res = run_eval_suite(self.agent, quick=(arg.lower() == "quick"))
            return False, res["report"]
        if cmd == "/bg":
            return False, BG_MANAGER.status(task_id=arg)
        if cmd == "/ssh":
            return False, tool_ssh_hosts()
        if cmd == "/skills":
            return False, tool_list_skills()
        if cmd == "/mcp":
            return False, tool_mcp_list_servers()
        if cmd == "/memory":
            return False, memory_list()
        if cmd == "/sync":
            out = sync_agent_stack(force=bool(arg == "force"), probe_mcp=True)
            if hasattr(self.agent, "invalidate_prompt_cache"):
                self.agent.invalidate_prompt_cache()
            return False, out
        if cmd == "/clear":
            self.history.clear()
            self._preserve_compacted_history = False
            set_session_todos([])
            if hasattr(self.agent, "invalidate_prompt_cache"):
                self.agent.invalidate_prompt_cache()
            return False, "Cleared conversation history and active task checklist."
        return False, f"Unknown command `{cmd}`. Type `/help` to list commands."

    def stream_turn(
        self,
        user_input: Any,
        history_override: Any = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        tools_enabled: bool = True,
        max_tokens: int = 8192,
        temperature: float | None = None,
        top_p: float | None = None,
        show_thinking: bool = True,
        max_tool_steps: int = 16,
        images: list[str] | None = None,
        extra_system_context: str = "",
    ) -> Iterator[str]:
        """Run one harness turn (slash command OR streamed agent loop with auto-compaction)."""
        self.bind_hooks()
        text_in = extract_text(user_input).strip()
        if text_in.startswith("/"):
            cmd_parts = text_in.split(maxsplit=1)
            if cmd_parts[0].lower() == "/compact":
                focus_arg = cmd_parts[1].strip() if len(cmd_parts) > 1 else ""
                for compact_chunk in self.stream_compact_history(focus=focus_arg, show_thinking=show_thinking):
                    yield compact_chunk
                if self.auto_save_sessions:
                    try:
                        self._save_current_session()
                    except Exception:
                        pass
                return
            _, out = self.handle_command(text_in)
            yield out
            return

        if history_override is not None and not self._preserve_compacted_history:
            normalized = normalize_history(history_override)
            # Clear stale session if UI was reset to empty
            if not normalized:
                self.history = []
            else:
                self.history = normalized

        ctx_limit = int(self.agent.config.get("context_len", 32768))
        prefix_notice = ""
        if len(self.history) > 4 and self.estimated_context_tokens() >= int(ctx_limit * self.auto_compact_ratio):
            for compact_chunk in self.stream_compact_history(show_thinking=show_thinking, auto=True):
                prefix_notice = f"{compact_chunk}\n\n"
                yield prefix_notice

        static_ctx = self._build_static_system_context()
        turn_ctx = self._build_turn_state_context(extra_system_context)
        turn_edits_start = len(self.edit_history)

        def _verify_edited_files() -> str | None:
            recent_edits = self.edit_history[turn_edits_start:]
            if not recent_edits:
                return None
            seen: list[Path] = []
            for rec in recent_edits:
                if rec.path not in seen and rec.path.exists():
                    seen.append(rec.path)
            issues: list[str] = []
            for p in seen:
                if p.suffix.lower() not in {".py", ".js", ".ts", ".tsx", ".jsx", ".json"}:
                    continue
                diag = tool_code_diagnostics(str(p))
                if "0 diagnostics" not in diag:
                    issues.append(diag)
            if not issues:
                return None
            return (
                "[VERIFICATION GATE] Diagnostics detected issues in file(s) edited during this turn. "
                "Fix them before concluding:\n" + "\n".join(issues)
            )

        final_step_text = ""
        for chunk_text in self.agent.stream(
            prompt=text_in,
            history=self.history,
            system_prompt=system_prompt,
            tools_enabled=tools_enabled,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            show_thinking=show_thinking,
            max_tool_steps=max_tool_steps,
            tool_executor=self._guarded_execute,
            extra_system_context=static_ctx,
            turn_context=turn_ctx,
            images=images,
            verify_before_finish=_verify_edited_files,
        ):
            final_step_text = chunk_text
            yield prefix_notice + chunk_text

        # Strip [Thinking] blocks from stored turn history so prior reasoning does not bloat 32K context
        cleaned_assistant = re.sub(
            r"\[Thinking\]\n[\s\S]*?(?:\n\[/Thinking\]\n*|$)",
            "",
            final_step_text,
        ).strip() or final_step_text
        self.history.extend(
            [
                {"role": "user", "content": text_in},
                {"role": "assistant", "content": cleaned_assistant},
            ]
        )
        if self.auto_save_sessions:
            try:
                self._save_current_session()
            except Exception:
                pass

    def run_turn(self, user_input: str, **kwargs) -> str:
        """Stream a turn incrementally to stdout and return the final text."""
        t0 = time.perf_counter()
        printed = 0
        full_text = ""
        for full_text in self.stream_turn(user_input, **kwargs):
            delta = full_text[printed:]
            if delta:
                print(delta, end="", flush=True)
                printed = len(full_text)
        st = getattr(self.agent, "last_stats", {}) or {}
        if st:
            print(
                f"\n\n--- Completed in {st.get('elapsed_s', time.perf_counter() - t0):.1f}s | "
                f"TTFT {st.get('ttft_s', 0.0):.2f}s | {st.get('completion_tokens', 0)} tok "
                f"({st.get('tok_per_s', 0.0):.1f} tok/s) ---"
            )
        else:
            print(f"\n\n--- Completed in {time.perf_counter() - t0:.1f}s ---")
        return full_text


def _terminal_approval(fn_name: str, raw_args: str) -> str:
    preview = raw_args if len(raw_args) <= 240 else raw_args[:240] + "..."
    print(f"\n[Approval Required] `{fn_name}` args: {preview}")
    return input("Allow? [y]es / [n]o / [a]lways for this tool: ").strip().lower()


def run_cli(
    agent: ToolAgent,
    workdir: str | Path | None = None,
    mode: str = "auto",
    prompt: str | None = None,
) -> CodingHarness:
    """Launch the interactive terminal coding-agent CLI (or execute a single -p prompt)."""
    harness = CodingHarness(
        agent=agent,
        workdir=workdir,
        mode=mode,
        approval_cb=_terminal_approval,
    )
    if prompt is not None:
        harness.run_turn(prompt)
        return harness

    print(f"Qwen 4 Coding Harness | {agent.model_name} | mode={harness.mode}")
    print("Type a coding task or `/help` for commands (`/mode`, `/compact`, `/diff`, `/undo`, `/exit`).\n")

    while True:
        try:
            user_line = input(f"\n[{harness.mode}] > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not user_line:
            continue
        if user_line.startswith("/"):
            should_exit, msg = harness.handle_command(user_line)
            print(msg)
            if should_exit:
                break
            continue
        harness.run_turn(user_line)
    return harness


def _discover_served_model(base_url: str, fallback: str = "local-model") -> str:
    try:
        resp = requests.get(f"{base_url.rstrip('/')}/models", timeout=5)
        resp.raise_for_status()
        data = resp.json().get("data", [])
        if data:
            return data[0]["id"]
    except Exception:
        pass
    return fallback


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive coding-agent harness CLI for local OpenAI server.")
    parser.add_argument(
        "--harness",
        default=os.environ.get("QWEN4_HARNESS", "claude"),
        choices=["claude", "custom"],
        help="Interface harness: real Claude Code CLI (default) or the built-in custom REPL.",
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1", help="OpenAI-compatible server base URL.")
    parser.add_argument("--model", default="", help="Model ID (auto-detected from /v1/models if omitted).")
    parser.add_argument("--workdir", default=".", help="Workspace directory.")
    parser.add_argument("--mode", default="auto", choices=list(VALID_MODES), help="Tool approval mode (custom harness).")
    parser.add_argument(
        "--permission-mode",
        default="auto",
        choices=["auto", "acceptEdits", "manual", "dontAsk", "plan", "bypassPermissions"],
        help="Claude Code permission mode (claude harness).",
    )
    parser.add_argument("--context-len", type=int, default=0, help="Server context window (0 = auto for Claude Code).")
    parser.add_argument("--temp", type=float, default=1.0, help="Sampling temperature (Qwen4 thinking mode).")
    parser.add_argument("--top-p", type=float, default=0.95, help="Top-p sampling.")
    parser.add_argument("--sync-stack", action="store_true", help="Sync CinnamonVII/agent-stack before starting.")
    parser.add_argument("-p", "--prompt", default=None, help="Run one prompt non-interactively and exit.")
    args = parser.parse_args()

    if args.harness == "claude":
        from .claude_harness import launch_claude_code

        result = launch_claude_code(
            base_url=args.base_url,
            model=args.model,
            workdir=args.workdir,
            context_len=args.context_len,
            prompt=args.prompt,
            permission_mode=args.permission_mode,
        )
        raise SystemExit(result.exit_code)

    if args.sync_stack:
        configure_agent_stack()
        print(sync_agent_stack(force=False, probe_mcp=True))

    model_name = args.model or _discover_served_model(args.base_url)
    cfg = {
        "tier": "CLI",
        "backend": "openai",
        "api_base_url": args.base_url,
        "context_len": int(args.context_len or 32768),
        "default_temp": float(args.temp),
        "default_top_p": float(args.top_p),
        "default_top_k": 20,
        "default_min_p": 0.0,
        "default_presence_penalty": 0.0,
    }
    agent = ToolAgent(config=cfg, model_name=model_name)
    run_cli(agent=agent, workdir=args.workdir, mode=args.mode, prompt=args.prompt)


if __name__ == "__main__":
    main()

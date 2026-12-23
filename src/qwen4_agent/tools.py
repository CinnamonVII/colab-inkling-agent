"""Colab + Web tools exposed to the model via OpenAI function schemas."""

from __future__ import annotations

import ast
import contextlib
import difflib
import fnmatch
import io
import json
import os
import re
import subprocess
import time
import traceback
from pathlib import Path
from typing import Any, Callable

import requests
from bs4 import BeautifulSoup
from ddgs import DDGS

from .agent_stack import tool_list_skills, tool_read_skill, tool_sync_agent_stack
from .audit import (
    tool_audit_fetch_npm_package,
    tool_audit_fetch_wp_plugin,
    tool_audit_scan_code,
)
from .code_intel import tool_code_diagnostics, tool_code_outline, tool_code_references
from .feedback import (
    MAX_IMAGE_BYTES,
    encode_image_data_url,
    pop_pending_images,
    pop_pending_visuals,
    queue_visual_feedback,
    tool_render_blender_preview,
    tool_ssh_screenshot,
    tool_web_preview,
)
from .mcp_hub import MCP_HUB, tool_mcp_call, tool_mcp_list_servers, tool_mcp_list_tools
from .memory import (
    memory_fact_set,
    memory_journal_add,
    memory_journal_recent,
    memory_list,
    memory_profile_get,
    memory_profile_set,
    memory_read,
    memory_search,
    memory_sync,
    memory_write,
)
from .slop_check import tool_check_slop
from .proc_ssh import (
    tool_bg_logs,
    tool_bg_start,
    tool_bg_status,
    tool_bg_stop,
    tool_ssh_exec,
    tool_ssh_hosts,
    tool_ssh_list_dir,
    tool_ssh_read_file,
    tool_ssh_scp,
)
from .telemetry import record_tool_outcome, tool_self_log_lesson, tool_self_reflect
from .world import get_world_readiness, tool_discord_inspect, tool_discord_send, tool_jellyfin_query, tool_world_status

MAX_TOOL_OUTPUT_CHARS = 8000
TOOL_PYTHON_NS: dict[str, Any] = {"__name__": "__colab_tool__"}
MUTATING_TOOLS = {
    "run_python",
    "run_bash",
    "write_file",
    "edit_file",
    "memory_write",
    "memory_sync",
    "memory_profile_set",
    "memory_fact_set",
    "memory_journal_add",
    "mcp_call",
    "bg_start",
    "bg_stop",
    "ssh_exec",
    "ssh_scp",
    "discord_send",
    "render_blender_preview",
    "self_log_lesson",
}

_HARNESS_STATE: dict[str, Any] = {
    "on_file_change": None,  # Optional Callable[[Path, bool, str | None, str], None]
    "todos": [],
}


def tool_view_image(path: str) -> str:
    """Attach a local image file to the next model step for multimodal inspection and UI display."""
    try:
        meta = queue_visual_feedback(path, label=f"Image: {Path(path).name}")
    except Exception as exc:
        return f"ERROR loading image: {exc}"
    p = Path(path).expanduser()
    size = p.stat().st_size if p.exists() else len(meta["data_url"])
    return (
        f"OK: Attached image `{path}` ({size} bytes, artifact={meta['url']}) "
        "for visual inspection on the next step."
    )


def set_harness_hooks(on_file_change: Callable[[Path, bool, str | None, str], None] | None = None) -> None:
    """Attach or clear session callbacks for file edit tracking."""
    _HARNESS_STATE["on_file_change"] = on_file_change


def get_session_todos() -> list[dict[str, str]]:
    """Return a copy of the active structured task checklist."""
    return list(_HARNESS_STATE["todos"])


def set_session_todos(todos: list[dict[str, str]]) -> None:
    """Replace the active structured task checklist."""
    _HARNESS_STATE["todos"] = list(todos)


MAX_LINE_CHARS = 500


def _clip_line(line: str, max_chars: int = MAX_LINE_CHARS) -> str:
    if len(line) <= max_chars:
        return line
    keep = max(80, max_chars - 60)
    return f"{line[:keep]} ... [line clipped: {len(line)} chars total]"


def _clip_match_line(line: str, match: re.Match[str], max_chars: int = 260) -> str:
    clean = line.rstrip()
    if len(clean) <= max_chars:
        return clean
    half = max_chars // 2
    start = max(0, match.start() - half)
    end = min(len(clean), start + max_chars)
    prefix = "..." if start > 0 else ""
    suffix = f"... [{len(clean)} chars]" if end < len(clean) else ""
    return f"{prefix}{clean[start:end]}{suffix}"


def _truncate(text: str, limit: int = MAX_TOOL_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    head_len = max(200, limit // 4)
    tail_len = max(200, limit - head_len)
    omitted = len(text) - (head_len + tail_len)
    if omitted <= 0:
        return text[:limit]
    return f"{text[:head_len]}\n... [truncated {omitted} chars] ...\n{text[-tail_len:]}"


def tool_run_python(code: str) -> str:
    """Execute Python 3 code in a persistent sandbox namespace and capture stdout/stderr/return."""
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    result_repr = ""
    try:
        tree = ast.parse(code, mode="exec")
        with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
            if tree.body and isinstance(tree.body[-1], ast.Expr):
                body_prefix = ast.Module(body=tree.body[:-1], type_ignores=[])
                last_expr = ast.Expression(body=tree.body[-1].value)
                exec(compile(body_prefix, "<tool_python>", "exec"), TOOL_PYTHON_NS)
                val = eval(compile(last_expr, "<tool_python>", "eval"), TOOL_PYTHON_NS)
                if val is not None:
                    result_repr = repr(val)
            else:
                exec(compile(tree, "<tool_python>", "exec"), TOOL_PYTHON_NS)
    except Exception:
        stderr_buf.write(traceback.format_exc())

    parts = []
    if stdout_buf.getvalue().strip():
        parts.append(f"[stdout]\n{stdout_buf.getvalue().rstrip()}")
    if stderr_buf.getvalue().strip():
        parts.append(f"[stderr]\n{stderr_buf.getvalue().rstrip()}")
    if result_repr:
        parts.append(f"[return]\n{result_repr}")
    return _truncate("\n".join(parts) if parts else "(executed with no output)")


def tool_run_bash(command: str, timeout: int = 60) -> str:
    """Run a bash shell command on the host/Colab VM."""
    try:
        clamped_timeout = min(max(int(timeout), 1), 180)
        proc = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=clamped_timeout,
        )
        out = [f"exit_code={proc.returncode}"]
        if proc.stdout.strip():
            clipped_stdout = "\n".join(_clip_line(ln, 600) for ln in proc.stdout.rstrip().splitlines())
            out.append(f"[stdout]\n{clipped_stdout}")
        if proc.stderr.strip():
            clipped_stderr = "\n".join(_clip_line(ln, 600) for ln in proc.stderr.rstrip().splitlines())
            out.append(f"[stderr]\n{clipped_stderr}")
        return _truncate("\n".join(out))
    except subprocess.TimeoutExpired:
        return f"ERROR: Command timed out after {timeout}s."
    except Exception as exc:
        return f"ERROR running bash: {exc}"


def tool_read_file(path: str, start_line: int = 1, end_line: int = 200) -> str:
    """Read lines from a local file with 1-based line numbers."""
    p = Path(path).expanduser()
    if not p.exists():
        return f"ERROR: File not found: {p}"
    if p.is_dir():
        return f"ERROR: Path is a directory, use list_files instead: {p}"
    try:
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        if not lines:
            return f"File: {p} (empty file, 0 lines)"
        s = max(1, int(start_line))
        e = min(len(lines), max(s, int(end_line)))
        if s > len(lines):
            return f"File: {p} has only {len(lines)} lines (requested start_line={s})."
        numbered = [f"{idx}: {_clip_line(lines[idx - 1])}" for idx in range(s, e + 1)]
        header = f"File: {p} (lines {s}-{e} of {len(lines)})"
        return _truncate(header + "\n" + "\n".join(numbered))
    except Exception as exc:
        return f"ERROR reading file: {exc}"


def _record_snapshot_and_write(p: Path, new_text: str) -> None:
    existed = p.exists()
    prev_text = p.read_text(encoding="utf-8", errors="replace") if existed else None
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(new_text, encoding="utf-8")
    cb = _HARNESS_STATE.get("on_file_change")
    if cb is not None:
        cb(p.resolve(), existed, prev_text, new_text)


def _post_edit_diagnostics(p: Path) -> str:
    if p.suffix.lower() not in {".py", ".js", ".ts", ".tsx", ".jsx", ".json"}:
        return ""
    try:
        diag = tool_code_diagnostics(str(p))
    except Exception:
        return ""
    if "0 diagnostics" in diag:
        return "\n[diagnostics] 0 issues"
    return "\n" + diag


def _adjust_replacement_indent(replacement: str, orig_first: str, targ_first: str) -> str:
    orig_ws = orig_first[: len(orig_first) - len(orig_first.lstrip(" \t"))]
    targ_ws = targ_first[: len(targ_first) - len(targ_first.lstrip(" \t"))]
    if orig_ws == targ_ws:
        return replacement
    rep_lines = replacement.splitlines(keepends=True)
    if len(orig_ws) > len(targ_ws) and orig_ws.startswith(targ_ws):
        extra = orig_ws[len(targ_ws):]
        return "".join((extra + ln) if ln.strip() else ln for ln in rep_lines)
    if len(targ_ws) > len(orig_ws) and targ_ws.startswith(orig_ws):
        drop = targ_ws[len(orig_ws):]
        return "".join((ln[len(drop):] if ln.startswith(drop) else ln) if ln.strip() else ln for ln in rep_lines)
    return replacement


def _apply_relaxed_line_edit(
    original: str,
    target: str,
    replacement: str,
    replace_all: bool,
) -> tuple[str | None, int, str | None]:
    """Fallback whitespace-stripped line-block matcher when exact substring fails."""
    t_lines = target.splitlines()
    if not t_lines or not any(ln.strip() for ln in t_lines):
        return None, 0, None
    orig_lines = original.splitlines(keepends=True)
    n_t = len(t_lines)
    if n_t > len(orig_lines):
        return None, 0, None

    norm_t = [ln.strip() for ln in t_lines]
    norm_o = [ln.strip() for ln in orig_lines]
    match_indices = [i for i in range(len(orig_lines) - n_t + 1) if norm_o[i : i + n_t] == norm_t]
    if not match_indices:
        return None, 0, None
    if len(match_indices) > 1 and not replace_all:
        return None, len(match_indices), "ambiguous"

    # Reject overlapping matches when replace_all=True
    selected: list[int] = []
    next_min = 0
    for idx in match_indices:
        if idx >= next_min:
            selected.append(idx)
            next_min = idx + n_t
        if not replace_all:
            break

    rep_ends_nl = replacement.endswith("\n")
    parts: list[str] = []
    cursor = 0
    for idx in selected:
        parts.extend(orig_lines[cursor:idx])
        matched_slice = orig_lines[idx : idx + n_t]
        rep_block = _adjust_replacement_indent(replacement, matched_slice[0], t_lines[0])
        if matched_slice[-1].endswith("\n") and not rep_ends_nl and not rep_block.endswith("\n"):
            rep_block += "\n"
        parts.append(rep_block)
        cursor = idx + n_t
    parts.extend(orig_lines[cursor:])
    return "".join(parts), len(selected), None


def tool_write_file(path: str, content: str) -> str:
    """Write or overwrite a local file, creating parent directories automatically."""
    p = Path(path).expanduser()
    try:
        _record_snapshot_and_write(p, content)
        diag_note = _post_edit_diagnostics(p)
        return f"OK: Wrote {len(content)} chars ({len(content.splitlines())} lines) to {p}{diag_note}"
    except Exception as exc:
        return f"ERROR writing file: {exc}"


def tool_edit_file(path: str, target: str, replacement: str, replace_all: bool = False) -> str:
    """Apply a search-and-replace edit (exact or whitespace-relaxed) and return diff + diagnostics."""
    p = Path(path).expanduser()
    if not p.exists():
        return f"ERROR: File not found: {p}"
    if p.is_dir():
        return f"ERROR: Path is a directory: {p}"
    if not target:
        return "ERROR: 'target' must not be empty."

    try:
        original = p.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:
        return f"ERROR reading file: {exc}"

    count = original.count(target)
    if count > 1 and not replace_all:
        return (
            f"ERROR: Target matched {count} times in {p}. "
            "Include more surrounding context lines to make target unique, or pass replace_all=True."
        )

    if count >= 1:
        updated = original.replace(target, replacement) if replace_all else original.replace(target, replacement, 1)
        applied_count = count if replace_all else 1
    else:
        updated_relaxed, relaxed_count, err_kind = _apply_relaxed_line_edit(
            original, target, replacement, replace_all=replace_all
        )
        if err_kind == "ambiguous":
            return (
                f"ERROR: Target matched {relaxed_count} times (whitespace-normalized) in {p}. "
                "Include more surrounding context lines to make target unique, or pass replace_all=True."
            )
        if updated_relaxed is None:
            return (
                f"ERROR: Target block not found in {p}. "
                "Read the file first with read_file to copy exact whitespace and indentation."
            )
        updated = updated_relaxed
        applied_count = relaxed_count

    if updated == original:
        return f"No changes made to {p} (replacement matched existing text)."

    try:
        _record_snapshot_and_write(p, updated)
    except Exception as exc:
        return f"ERROR writing edited file: {exc}"

    diff_lines = list(
        difflib.unified_diff(
            original.splitlines(keepends=True),
            updated.splitlines(keepends=True),
            fromfile=f"a/{p}",
            tofile=f"b/{p}",
            n=2,
        )
    )
    diff_text = "".join(diff_lines) if diff_lines else "(updated)"
    diag_note = _post_edit_diagnostics(p)
    return _truncate(f"OK: Edited {p} ({applied_count} replacement(s)).\n{diff_text}{diag_note}")


def tool_grep_search(
    pattern: str,
    path: str = ".",
    file_glob: str = "",
    max_results: int = 60,
) -> str:
    """Search files under `path` for a regex or literal pattern, returning file:line: text."""
    root = Path(path).expanduser()
    if not root.exists():
        return f"ERROR: Path not found: {root}"
    try:
        regex = re.compile(pattern)
    except re.error as exc:
        return f"ERROR: Invalid regex '{pattern}': {exc}"

    skip = {".git", "node_modules", "__pycache__", ".ipynb_checkpoints", ".agent_stack_cache", ".venv"}
    limit = min(max(int(max_results), 1), 200)
    matches: list[str] = []

    def _scan_file(fpath: Path, label: str) -> None:
        if file_glob and not fnmatch.fnmatch(fpath.name, file_glob) and not fnmatch.fnmatch(label, file_glob):
            return
        try:
            raw = fpath.read_bytes()
            if b"\x00" in raw[:4096]:
                return
            text = raw.decode("utf-8", errors="replace")
        except Exception:
            return
        for lineno, line in enumerate(text.splitlines(), 1):
            m = regex.search(line)
            if m:
                matches.append(f"{label}:{lineno}: {_clip_match_line(line, m)}")
                if len(matches) >= limit:
                    return

    if root.is_file():
        _scan_file(root, str(root))
    else:
        for current, dirs, files in os.walk(root):
            dirs[:] = sorted(d for d in dirs if d not in skip)
            for fname in sorted(files):
                fpath = Path(current) / fname
                rel = str(fpath.relative_to(root))
                _scan_file(fpath, rel)
                if len(matches) >= limit:
                    break
            if len(matches) >= limit:
                matches.append("... [match limit reached]")
                break

    return _truncate("\n".join(matches) if matches else f"No matches for /{pattern}/ in {root}")


def tool_glob_files(pattern: str, directory: str = ".", max_results: int = 200) -> str:
    """Find files matching a glob pattern (e.g. '**/*.py') under `directory`."""
    root = Path(directory).expanduser()
    if not root.exists():
        return f"ERROR: Directory not found: {root}"
    skip = {".git", "node_modules", "__pycache__", ".ipynb_checkpoints", ".agent_stack_cache", ".venv"}
    limit = min(max(int(max_results), 1), 500)
    found: list[str] = []
    for p in sorted(root.glob(pattern)):
        rel = p.relative_to(root)
        if any(part in skip for part in rel.parts):
            continue
        found.append(str(rel) + ("/" if p.is_dir() else ""))
        if len(found) >= limit:
            found.append("... [result limit reached]")
            break
    return "\n".join(found) if found else f"No files matched '{pattern}' in {root}"


def tool_todo_write(todos: list[dict[str, str]]) -> str:
    """Update the structured task checklist for multi-step coding tasks."""
    if not isinstance(todos, list):
        return "ERROR: 'todos' must be a list of {title, status} objects."
    valid_statuses = {"pending", "in_progress", "completed"}
    cleaned: list[dict[str, str]] = []
    for idx, item in enumerate(todos, 1):
        if not isinstance(item, dict):
            return f"ERROR: Todo #{idx} must be an object."
        title = str(item.get("title") or item.get("content") or "").strip()
        status = str(item.get("status") or "pending").strip().lower()
        if not title:
            return f"ERROR: Todo #{idx} is missing 'title'."
        if status not in valid_statuses:
            return f"ERROR: Invalid status '{status}' for '{title}'. Use pending | in_progress | completed."
        cleaned.append({"title": title, "status": status})

    set_session_todos(cleaned)
    if not cleaned:
        return "Cleared task checklist."
    markers = {"pending": "[ ]", "in_progress": "[~]", "completed": "[x]"}
    return "Updated checklist:\n" + "\n".join(f"{markers[t['status']]} {t['title']}" for t in cleaned)


def tool_list_files(directory: str = ".") -> str:
    """List files and subdirectories inside a directory."""
    root = Path(directory).expanduser()
    if not root.exists():
        return f"ERROR: Directory not found: {root}"
    entries: list[str] = []
    skip = {".git", "__pycache__", ".ipynb_checkpoints"}
    for current, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in skip)
        rel = Path(current).relative_to(root)
        for d in dirs:
            entries.append(f"{rel / d}/" if str(rel) != "." else f"{d}/")
        for f in sorted(files):
            entries.append(str(rel / f) if str(rel) != "." else f)
        if len(entries) >= 200:
            entries.append("... [entry limit reached]")
            break
    return "\n".join(entries[:200]) if entries else "(empty directory)"


def tool_web_search(query: str, max_results: int = 5) -> str:
    """Search the web via DuckDuckGo without an API key (with automatic retry)."""
    limit = min(max(int(max_results), 1), 10)
    last_exc: Exception | None = None
    for attempt in range(2):
        try:
            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=limit))
            if not results:
                return "No results found."
            formatted = []
            for idx, r in enumerate(results, 1):
                formatted.append(
                    f"{idx}. {r.get('title', 'Untitled')}\n"
                    f"   URL: {r.get('href', '')}\n"
                    f"   Snippet: {r.get('body', '')}"
                )
            return _truncate("\n\n".join(formatted))
        except Exception as exc:
            last_exc = exc
            if attempt == 0:
                time.sleep(0.5)
    return f"ERROR searching web: {last_exc}"


def _normalize_fetch_url(url: str) -> str:
    clean = (url or "").strip()
    if clean and not clean.startswith(("http://", "https://")):
        clean = "https://" + clean
    # Convert GitHub blob pages to raw source URLs automatically for clean code reading
    gh_match = re.match(r"^https://github\.com/([^/]+/[^/]+)/blob/(.+)$", clean)
    if gh_match:
        return f"https://raw.githubusercontent.com/{gh_match.group(1)}/{gh_match.group(2)}"
    return clean


def tool_fetch_url(url: str, max_chars: int = 6000) -> str:
    """Fetch a webpage, JSON API, or GitHub source URL and return clean readable text."""
    target = _normalize_fetch_url(url)
    if not target:
        return "ERROR: `url` must not be empty."
    headers = {
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Qwen4Agent/1.0",
        "Accept": "text/html,application/json,text/plain,*/*;q=0.8",
    }
    last_exc: Exception | None = None
    for attempt in range(2):
        try:
            resp = requests.get(target, timeout=20, headers=headers)
            if resp.status_code in (429, 502, 503, 504) and attempt == 0:
                time.sleep(0.8)
                continue
            resp.raise_for_status()
            content_type = resp.headers.get("content-type", "").lower()
            if "json" in content_type:
                try:
                    text = json.dumps(resp.json(), indent=2, ensure_ascii=False)
                except Exception:
                    text = resp.text
            elif "html" in content_type:
                soup = BeautifulSoup(resp.text, "html.parser")
                title = soup.title.get_text(" ", strip=True) if soup.title else ""
                for tag in soup(["script", "style", "noscript", "svg"]):
                    tag.decompose()
                body = "\n".join(
                    line.strip() for line in soup.get_text("\n").splitlines() if line.strip()
                )
                text = f"Title: {title}\nURL: {resp.url}\n\n{body}" if title else body
            else:
                text = resp.text
            return _truncate(text, limit=min(max(int(max_chars), 100), MAX_TOOL_OUTPUT_CHARS))
        except Exception as exc:
            last_exc = exc
            if attempt == 0:
                time.sleep(0.5)
    return f"ERROR fetching URL '{target}': {last_exc}"


TOOL_DISPATCH = {
    "run_python": tool_run_python,
    "run_bash": tool_run_bash,
    "bg_start": tool_bg_start,
    "bg_status": tool_bg_status,
    "bg_logs": tool_bg_logs,
    "bg_stop": tool_bg_stop,
    "read_file": tool_read_file,
    "write_file": tool_write_file,
    "edit_file": tool_edit_file,
    "view_image": tool_view_image,
    "web_preview": tool_web_preview,
    "render_blender_preview": tool_render_blender_preview,
    "ssh_screenshot": tool_ssh_screenshot,
    "grep_search": tool_grep_search,
    "glob_files": tool_glob_files,
    "list_files": tool_list_files,
    "code_outline": tool_code_outline,
    "code_references": tool_code_references,
    "code_diagnostics": tool_code_diagnostics,
    "todo_write": tool_todo_write,
    "web_search": tool_web_search,
    "fetch_url": tool_fetch_url,
    "memory_read": memory_read,
    "memory_write": memory_write,
    "memory_search": memory_search,
    "memory_list": memory_list,
    "memory_sync": memory_sync,
    "memory_profile_get": memory_profile_get,
    "memory_profile_set": memory_profile_set,
    "memory_fact_set": memory_fact_set,
    "memory_journal_add": memory_journal_add,
    "memory_journal_recent": memory_journal_recent,
    "world_status": tool_world_status,
    "discord_inspect": tool_discord_inspect,
    "discord_send": tool_discord_send,
    "jellyfin_query": tool_jellyfin_query,
    "sync_agent_stack": tool_sync_agent_stack,
    "list_skills": tool_list_skills,
    "read_skill": tool_read_skill,
    "mcp_list_servers": tool_mcp_list_servers,
    "mcp_list_tools": tool_mcp_list_tools,
    "mcp_call": tool_mcp_call,
    "ssh_hosts": tool_ssh_hosts,
    "ssh_exec": tool_ssh_exec,
    "ssh_read_file": tool_ssh_read_file,
    "ssh_list_dir": tool_ssh_list_dir,
    "ssh_scp": tool_ssh_scp,
    "self_reflect": tool_self_reflect,
    "self_log_lesson": tool_self_log_lesson,
    "audit_fetch_wp_plugin": tool_audit_fetch_wp_plugin,
    "audit_fetch_npm_package": tool_audit_fetch_npm_package,
    "audit_scan_code": tool_audit_scan_code,
    "check_slop": tool_check_slop,
}

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": "Execute Python 3 code in a persistent Colab sandbox and inspect stdout, stderr, or final expression value.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Python code to execute."}
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_bash",
            "description": "Run a bash shell command on the Colab VM (files, git, pytest, packages, nvidia-smi, etc.).",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to run."},
                    "timeout": {"type": "integer", "description": "Timeout in seconds (default 60)."},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a line range from a local file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the file."},
                    "start_line": {"type": "integer", "description": "1-based start line (default 1)."},
                    "end_line": {"type": "integer", "description": "1-based end line (default 200)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or completely overwrite a file (prefer edit_file for modifying existing files).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Destination file path."},
                    "content": {"type": "string", "description": "Full file content to write."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Surgical search-and-replace edit in an existing file; returns a unified diff.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path to edit."},
                    "target": {"type": "string", "description": "Exact existing text block to replace."},
                    "replacement": {"type": "string", "description": "New text replacing target."},
                    "replace_all": {"type": "boolean", "description": "Replace all occurrences (default False)."},
                },
                "required": ["path", "target", "replacement"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep_search",
            "description": "Search files for a regex pattern and return file:line matches.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regular expression or literal string."},
                    "path": {"type": "string", "description": "File or root directory (default '.')."},
                    "file_glob": {"type": "string", "description": "Optional filename filter, e.g. '*.py'."},
                    "max_results": {"type": "integer", "description": "Max matching lines (default 60)."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "glob_files",
            "description": "Find files matching a glob pattern (e.g. '**/*.py').",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Glob pattern."},
                    "directory": {"type": "string", "description": "Root directory (default '.')."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files and subdirectories inside a directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "directory": {"type": "string", "description": "Directory path (default '.')."}
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "todo_write",
            "description": "Maintain a structured task checklist (pending / in_progress / completed) during multi-step work.",
            "parameters": {
                "type": "object",
                "properties": {
                    "todos": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "title": {"type": "string"},
                                "status": {"type": "string", "enum": ["pending", "in_progress", "completed"]},
                            },
                            "required": ["title", "status"],
                        },
                    }
                },
                "required": ["todos"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the live internet using DuckDuckGo and return titles, URLs, and snippets.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query."},
                    "max_results": {"type": "integer", "description": "Number of results (1-10, default 5)."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_url",
            "description": "Download a webpage URL and extract clean readable text.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "HTTP/HTTPS URL to fetch."},
                    "max_chars": {"type": "integer", "description": "Maximum characters to return (default 6000)."},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory_read",
            "description": "Read a persistent markdown memory note stored in the GitHub repo's `memory/` directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string", "description": "Memory topic name without .md (default 'MEMORY')."}
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory_write",
            "description": "Save or append persistent knowledge to `memory/<topic>.md` and sync/push it back to GitHub.",
            "parameters": {
                "type": "object",
                "properties": {
                    "content": {"type": "string", "description": "Fact, preference, or note to remember across sessions."},
                    "topic": {"type": "string", "description": "Topic name without .md (default 'MEMORY')."},
                    "append": {"type": "boolean", "description": "Append with UTC timestamp (True) or overwrite (False)."},
                    "sync": {"type": "boolean", "description": "Commit and push to GitHub immediately (default follows config)."},
                    "commit_message": {"type": "string", "description": "Optional git commit message."},
                },
                "required": ["content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory_list",
            "description": "List all persistent memory files saved in the GitHub repository's `memory/` folder.",
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory_sync",
            "description": "Pull, commit, and push local `memory/` updates to the GitHub repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "commit_message": {"type": "string", "description": "Git commit message for memory updates."}
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "sync_agent_stack",
            "description": "Pull the latest CinnamonVII/agent-stack repo, install any newly added/updated skills, and reload MCP servers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "force": {"type": "boolean", "description": "Force reinstalling all skills even if unchanged."}
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_skills",
            "description": "List all skills currently synced from agent-stack.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_skill",
            "description": "Read a synced skill's SKILL.md instructions (or a file inside that skill's folder).",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Skill directory or frontmatter name."},
                    "resource_path": {"type": "string", "description": "Optional subpath inside the skill (default SKILL.md)."},
                },
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mcp_list_servers",
            "description": "List MCP servers synced from agent-stack/data/mcp.json and their availability/tools.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mcp_list_tools",
            "description": "Connect to a ready MCP server and inspect its exposed tools and JSON parameter schemas.",
            "parameters": {
                "type": "object",
                "properties": {
                    "server": {"type": "string", "description": "MCP server name, e.g. 'context7' or 'github'."}
                },
                "required": ["server"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mcp_call",
            "description": "Invoke a tool on a ready MCP server from agent-stack.",
            "parameters": {
                "type": "object",
                "properties": {
                    "server": {"type": "string", "description": "MCP server name (e.g. 'context7')."},
                    "tool": {"type": "string", "description": "Tool name exposed by that MCP server."},
                    "arguments": {"type": "object", "description": "JSON object arguments for the MCP tool."},
                },
                "required": ["server", "tool"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bg_start",
            "description": "Start a non-blocking background shell process (server, watcher, build) and return task_id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to run in background."},
                    "name": {"type": "string", "description": "Optional short label."},
                    "cwd": {"type": "string", "description": "Optional working directory."},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bg_status",
            "description": "Check running/exited status of background processes.",
            "parameters": {
                "type": "object",
                "properties": {"task_id": {"type": "string", "description": "Optional task_id (omit to list all)."}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bg_logs",
            "description": "Read the tail of a background task's log output.",
            "parameters": {
                "type": "object",
                "properties": {
                    "task_id": {"type": "string", "description": "Background task_id."},
                    "tail_lines": {"type": "integer", "description": "Lines to return (default 80)."},
                },
                "required": ["task_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bg_stop",
            "description": "Terminate a running background task cleanly.",
            "parameters": {
                "type": "object",
                "properties": {"task_id": {"type": "string", "description": "Background task_id."}},
                "required": ["task_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "view_image",
            "description": "Attach a local screenshot/image file (png/jpg/webp/gif) for multimodal visual inspection.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Path to the image file."}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "code_outline",
            "description": "AST/symbol outline of a source file (classes, methods, signatures, line ranges).",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Source file path."}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "code_references",
            "description": "Find symbol definitions and call-site references across the codebase.",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "Exact identifier/symbol name."},
                    "directory": {"type": "string", "description": "Root path (default '.')."},
                    "max_results": {"type": "integer", "description": "Max hits (default 60)."},
                },
                "required": ["symbol"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "code_diagnostics",
            "description": "Run Python AST syntax checks plus ruff/pyright/tsc diagnostics when installed.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "File or directory (default '.')."}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory_search",
            "description": "Semantic BM25 keyword search across all persistent notes in `memory/*.md`.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query."},
                    "top_k": {"type": "integer", "description": "Top matching snippets (default 5)."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ssh_hosts",
            "description": "List configured SSH host aliases (SSH_HOSTS_JSON / ~/.ssh/config) and key status.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ssh_exec",
            "description": "Execute a remote shell command over OpenSSH (`ssh`).",
            "parameters": {
                "type": "object",
                "properties": {
                    "host": {"type": "string", "description": "Host alias or user@hostname."},
                    "command": {"type": "string", "description": "Remote shell command."},
                    "port": {"type": "integer", "description": "SSH port (default 22)."},
                    "user": {"type": "string", "description": "Optional SSH username."},
                    "timeout": {"type": "integer", "description": "Timeout seconds (default 60)."},
                },
                "required": ["host", "command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ssh_scp",
            "description": "Upload or download a file over `scp`.",
            "parameters": {
                "type": "object",
                "properties": {
                    "local_path": {"type": "string", "description": "Local file path."},
                    "remote_path": {"type": "string", "description": "Remote file path."},
                    "host": {"type": "string", "description": "Host alias or user@hostname."},
                    "direction": {"type": "string", "enum": ["upload", "download"]},
                    "port": {"type": "integer", "description": "SSH port (default 22)."},
                    "user": {"type": "string", "description": "Optional SSH username."},
                },
                "required": ["local_path", "remote_path", "host"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ssh_read_file",
            "description": "Read a numbered line range from a file on a remote SSH host (read-only).",
            "parameters": {
                "type": "object",
                "properties": {
                    "host": {"type": "string", "description": "SSH host alias (e.g. 'deck') or user@hostname."},
                    "remote_path": {"type": "string", "description": "Path on the remote machine."},
                    "start_line": {"type": "integer", "description": "1-based start line (default 1)."},
                    "end_line": {"type": "integer", "description": "1-based end line (default 200)."},
                },
                "required": ["host", "remote_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ssh_list_dir",
            "description": "List files and directories on a remote SSH host (read-only).",
            "parameters": {
                "type": "object",
                "properties": {
                    "host": {"type": "string", "description": "SSH host alias or user@hostname."},
                    "remote_path": {"type": "string", "description": "Remote directory path (default '.')."},
                    "max_entries": {"type": "integer", "description": "Max entries to return (default 120)."},
                },
                "required": ["host"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory_profile_get",
            "description": "Read the structured living identity profile (`memory/profile.json`) describing user, machines, projects, and preferences.",
            "parameters": {
                "type": "object",
                "properties": {
                    "section": {"type": "string", "description": "Optional section name (omit for full profile)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory_profile_set",
            "description": "Update a key in the living identity profile (`memory/profile.json`) in place without duplicating stale entries.",
            "parameters": {
                "type": "object",
                "properties": {
                    "section": {"type": "string", "description": "Section name, e.g. 'user', 'machines', 'projects', 'preferences'."},
                    "key": {"type": "string", "description": "Field key within the section."},
                    "value": {"description": "String, object, or list value to store."},
                    "sync": {"type": "boolean", "description": "Sync memory repo immediately (default follows config)."},
                },
                "required": ["section", "key", "value"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory_fact_set",
            "description": "Store or supersede a structured living fact in `memory/facts.json` (tracks history when updated).",
            "parameters": {
                "type": "object",
                "properties": {
                    "key": {"type": "string", "description": "Stable fact identifier, e.g. 'deck_os' or 'spade_bot_repo'."},
                    "value": {"type": "string", "description": "Current fact statement."},
                    "tags": {"type": "array", "items": {"type": "string"}, "description": "Optional search tags."},
                    "confidence": {"type": "string", "description": "Confidence level (high|medium|low)."},
                    "sync": {"type": "boolean", "description": "Sync memory repo immediately."},
                },
                "required": ["key", "value"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory_journal_add",
            "description": "Record an episodic session journal entry (summary, projects, decisions, open threads) in `memory/journal.jsonl`.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "description": "Concise summary of what happened or was achieved."},
                    "projects": {"type": "array", "items": {"type": "string"}, "description": "Related project names."},
                    "decisions": {"type": "array", "items": {"type": "string"}, "description": "Key decisions made."},
                    "open_threads": {"type": "array", "items": {"type": "string"}, "description": "Unfinished follow-ups for future sessions."},
                    "sync": {"type": "boolean", "description": "Sync memory repo immediately."},
                },
                "required": ["summary"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory_journal_recent",
            "description": "Read the most recent episodic session journal entries and open threads.",
            "parameters": {
                "type": "object",
                "properties": {
                    "limit": {"type": "integer", "description": "Number of recent entries (default 6)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "world_status",
            "description": "Check live readiness of Private Memory, SSH hosts, Discord bot, Jellyfin, web preview, and Blender render bridges.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "discord_inspect",
            "description": "Read-only Discord Bot API v10 inspection (`me`, `guilds`, `channels`, `messages`) via DISCORD_BOT_TOKEN.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["me", "guilds", "channels", "messages"]},
                    "guild_id": {"type": "string", "description": "Guild ID (for action='channels')."},
                    "channel_id": {"type": "string", "description": "Channel ID (for action='messages')."},
                    "limit": {"type": "integer", "description": "Max items to return (default 15)."},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "discord_send",
            "description": "Send a message to a Discord channel via the configured bot (DISCORD_BOT_TOKEN).",
            "parameters": {
                "type": "object",
                "properties": {
                    "channel_id": {"type": "string", "description": "Target Discord channel ID."},
                    "content": {"type": "string", "description": "Message text (up to 2000 chars)."},
                },
                "required": ["channel_id", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "jellyfin_query",
            "description": "Inspect a Jellyfin media server (`status`, `sessions`, `libraries`, `search`, `recent`) via JELLYFIN_URL + JELLYFIN_API_KEY.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["status", "sessions", "libraries", "search", "recent"]},
                    "query": {"type": "string", "description": "Search term (for action='search')."},
                    "limit": {"type": "integer", "description": "Max items (default 15)."},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_preview",
            "description": "Render a web URL in headless Chromium/Playwright, capture console/page errors + screenshot, and attach the image visually.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "URL to render (e.g. http://127.0.0.1:8080)."},
                    "viewport_width": {"type": "integer", "description": "Viewport width px (default 1280)."},
                    "viewport_height": {"type": "integer", "description": "Viewport height px (default 800)."},
                    "full_page": {"type": "boolean", "description": "Capture full scrolling page (default False)."},
                    "wait_ms": {"type": "integer", "description": "Wait ms after load before screenshot (default 1000)."},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "render_blender_preview",
            "description": "Render a Blender .blend file or bpy Python script (locally or on a remote SSH host) and attach the PNG visually.",
            "parameters": {
                "type": "object",
                "properties": {
                    "blend_path": {"type": "string", "description": "Optional .blend file path (local or remote if host set)."},
                    "script_code": {"type": "string", "description": "Optional Python bpy script to build/modify the scene."},
                    "host": {"type": "string", "description": "Optional SSH host alias (e.g. 'deck') to render remotely."},
                    "engine": {"type": "string", "description": "Render engine: EEVEE or CYCLES (default EEVEE)."},
                    "resolution": {"type": "string", "description": "Resolution WxH (default '960x540')."},
                    "samples": {"type": "integer", "description": "Cycles samples (default 16)."},
                    "frame": {"type": "integer", "description": "Frame number (default 1)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ssh_screenshot",
            "description": "Download an existing remote image (`remote_path`) or capture a remote desktop screenshot over SSH and attach it visually.",
            "parameters": {
                "type": "object",
                "properties": {
                    "host": {"type": "string", "description": "SSH host alias (e.g. 'deck')."},
                    "remote_path": {"type": "string", "description": "Optional existing remote image path; omit to capture desktop screen."},
                    "display": {"type": "string", "description": "X11/Wayland display (default ':0')."},
                },
                "required": ["host"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "self_reflect",
            "description": "Audit empirical tool, skill, and MCP server performance (success rates, latencies, errors, unused context overhead, and self-lessons).",
            "parameters": {
                "type": "object",
                "properties": {
                    "scope": {"type": "string", "enum": ["all", "tools", "skills", "mcps", "lessons"]},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "self_log_lesson",
            "description": "Persist a grounded self-knowledge lesson about what tools, skills, or MCPs work well vs add overhead.",
            "parameters": {
                "type": "object",
                "properties": {
                    "area": {"type": "string", "description": "Area or capability name (e.g. 'mcp:playwright', 'blender', 'ssh')."},
                    "lesson": {"type": "string", "description": "Honest observation or rule learned from experience."},
                    "evidence": {"type": "string", "description": "Observed metrics or examples supporting the lesson."},
                    "sync": {"type": "boolean", "description": "Sync memory repo immediately."},
                },
                "required": ["area", "lesson"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "audit_fetch_wp_plugin",
            "description": "Download and safely extract a public WordPress.org plugin ZIP locally for white-box source-code security review.",
            "parameters": {
                "type": "object",
                "properties": {
                    "slug": {"type": "string", "description": "WordPress.org plugin slug (e.g. 'contact-form-7')."},
                    "dest_dir": {"type": "string", "description": "Optional extraction directory (defaults to /tmp/qwen4_audits)."},
                },
                "required": ["slug"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "audit_fetch_npm_package",
            "description": "Download and safely extract a public npm package tarball locally for white-box source-code security review.",
            "parameters": {
                "type": "object",
                "properties": {
                    "package": {"type": "string", "description": "npm package name with optional @version (e.g. 'express' or '@scope/pkg@1.0.0')."},
                    "dest_dir": {"type": "string", "description": "Optional extraction directory (defaults to /tmp/qwen4_audits)."},
                },
                "required": ["package"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "audit_scan_code",
            "description": "Run static white-box security scan on WordPress (PHP) and/or npm (JS/TS) source code to map entrypoints, missing auth/nonce guards, and candidate sinks (plus optional Semgrep).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory or file path to scan (default '.')."},
                    "ecosystem": {"type": "string", "enum": ["auto", "wordpress", "npm", "both"]},
                    "use_semgrep": {"type": "boolean", "description": "Also run Semgrep if installed (default True)."},
                    "max_findings": {"type": "integer", "description": "Maximum candidate sinks to list (default 40)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_slop",
            "description": "Report English cliches/stock phrases in a draft (spans + density per 100 words), inspired by Slop Sans. Report only, never rewrites; not proof of AI authorship.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "Draft text to check."}
                },
                "required": ["text"],
            },
        },
    },
]

_SSH_TOOL_NAMES = {"ssh_hosts", "ssh_exec", "ssh_read_file", "ssh_list_dir", "ssh_scp", "ssh_screenshot"}
_DISCORD_TOOL_NAMES = {"discord_inspect", "discord_send"}
_JELLYFIN_TOOL_NAMES = {"jellyfin_query"}
_MCP_TOOL_NAMES = {"mcp_list_servers", "mcp_list_tools", "mcp_call"}


def get_active_tool_schemas() -> list[dict[str, Any]]:
    """Return configured/available tool schemas, pruning unconfigured external bridges to save prefill tokens."""
    world = get_world_readiness()
    hidden: set[str] = set()
    ssh_hosts = world.get("ssh", {}).get("hosts") or []
    if not ssh_hosts:
        hidden.update(_SSH_TOOL_NAMES)
    if not world.get("discord", {}).get("ready"):
        hidden.update(_DISCORD_TOOL_NAMES)
    if not world.get("jellyfin", {}).get("ready"):
        hidden.update(_JELLYFIN_TOOL_NAMES)
    vf = world.get("visual_feedback", {})
    if not vf.get("local_blender") and not ssh_hosts:
        hidden.add("render_blender_preview")
    if not vf.get("web_preview_ready"):
        hidden.add("web_preview")
    if not MCP_HUB.servers:
        hidden.update(_MCP_TOOL_NAMES)
    if not hidden:
        return list(TOOL_SCHEMAS)
    return [s for s in TOOL_SCHEMAS if s.get("function", {}).get("name") not in hidden]


def execute_tool_call(name: str, raw_arguments: Any) -> str:
    """Parse model-supplied JSON tool arguments, execute the matching Python function, and log telemetry."""
    t0 = time.perf_counter()
    fn = TOOL_DISPATCH.get(name)
    if fn is None:
        out = f"ERROR: Unknown tool '{name}'. Available tools: {sorted(TOOL_DISPATCH)}"
        record_tool_outcome(name, raw_arguments, out, (time.perf_counter() - t0) * 1000.0)
        return out

    try:
        if isinstance(raw_arguments, dict):
            kwargs = raw_arguments
        elif raw_arguments is None or str(raw_arguments).strip() == "":
            kwargs = {}
        else:
            kwargs = json.loads(raw_arguments)
        if not isinstance(kwargs, dict):
            out = f"ERROR: Tool arguments must decode to a JSON object, got {type(kwargs).__name__}."
            record_tool_outcome(name, raw_arguments, out, (time.perf_counter() - t0) * 1000.0)
            return out
    except Exception as exc:
        out = f"ERROR parsing JSON arguments for '{name}': {exc}. Raw arguments: {raw_arguments!r}"
        record_tool_outcome(name, raw_arguments, out, (time.perf_counter() - t0) * 1000.0)
        return out

    try:
        out = str(fn(**kwargs))
    except TypeError as exc:
        out = f"ERROR calling '{name}' with arguments {kwargs}: {exc}"
    except Exception as exc:
        out = f"ERROR inside tool '{name}': {exc}"

    record_tool_outcome(name, kwargs, out, (time.perf_counter() - t0) * 1000.0)
    return out

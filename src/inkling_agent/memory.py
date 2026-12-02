"""GitHub-backed persistent & living continuity memory (private repo or local `memory/`)."""

from __future__ import annotations

import json
import math
import os
import re
import stat
import subprocess
import tempfile
import threading
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_TOPIC_RE = re.compile(r"[^A-Za-z0-9._-]+")
MAX_MEMORY_CONTEXT_CHARS = 6500
_COLAB_SECRET_CACHE: dict[str, str | None] = {}
_COLAB_SECRET_LOCK = threading.Lock()


def clear_secret_cache() -> None:
    """Clear cached Google Colab Secrets (called on memory reconfiguration)."""
    with _COLAB_SECRET_LOCK:
        _COLAB_SECRET_CACHE.clear()


def _read_colab_secret(key: str) -> str | None:
    """Read a single secret from Google Colab Secrets with thread-safe caching."""
    with _COLAB_SECRET_LOCK:
        if key in _COLAB_SECRET_CACHE:
            return _COLAB_SECRET_CACHE[key]
    if threading.current_thread() is not threading.main_thread():
        return None
    val: str | None = None
    try:
        from google.colab import userdata  # type: ignore

        raw = userdata.get(key)
        cleaned = (raw or "").strip()
        val = cleaned or None
    except Exception:
        val = None
    with _COLAB_SECRET_LOCK:
        _COLAB_SECRET_CACHE[key] = val
    return val


def get_secret(keys: tuple[str, ...]) -> str | None:
    """Resolve a secret from environment variables or Google Colab Secrets without leaking it."""
    for k in keys:
        val = os.environ.get(k, "").strip()
        if val:
            return val
    for k in keys:
        val = _read_colab_secret(k)
        if val:
            return val
    return None


class MemoryConfig:
    """Runtime settings for where memory files live and how GitHub sync authenticates."""

    def __init__(self) -> None:
        self.repo_dir: Path = self._detect_default_repo_dir()
        self.branch: str = "main"
        self.github_token: str | None = None
        self.auto_sync: bool = True
        self.memory_repo_url: str = ""
        self.custom_memory_dir: Path | None = None
        self.is_private_store: bool = False

    @staticmethod
    def _detect_default_repo_dir() -> Path:
        env_dir = os.environ.get("INKLING_REPO_DIR")
        if env_dir:
            return Path(env_dir).expanduser().resolve()
        here = Path(__file__).resolve()
        for parent in here.parents:
            if (parent / ".git").exists():
                return parent
        return Path.cwd().resolve()

    @property
    def memory_dir(self) -> Path:
        if self.custom_memory_dir is not None:
            return self.custom_memory_dir
        return self.repo_dir / "memory"

    @property
    def sessions_dir(self) -> Path:
        return self.memory_dir / "sessions"

    @property
    def profile_path(self) -> Path:
        return self.memory_dir / "profile.json"

    @property
    def facts_path(self) -> Path:
        return self.memory_dir / "facts.json"

    @property
    def journal_path(self) -> Path:
        return self.memory_dir / "journal.jsonl"


MEMORY_CONFIG = MemoryConfig()


def _default_private_memory_checkout() -> Path:
    if Path("/content").exists():
        return Path("/content/inkling-memory")
    return MEMORY_CONFIG.repo_dir.parent / "inkling-memory"


def _bootstrap_private_memory_repo(repo_url: str, branch: str, token: str | None) -> tuple[bool, Path, str]:
    """Clone or pull a dedicated private memory git repo cleanly separated from the code repo."""
    dest = _default_private_memory_checkout()
    if (dest / ".git").exists():
        rem = run_git_with_token(["remote", "get-url", "origin"], repo_dir=dest)
        if rem.returncode == 0:
            res = run_git_with_token(
                ["pull", "--rebase", "--autostash", "origin", branch],
                repo_dir=dest,
                token=token,
            )
            if res.returncode != 0:
                err = _scrub_secret((res.stderr or res.stdout).strip(), token)
                if "couldn't find remote ref" not in err.lower():
                    run_git_with_token(["rebase", "--abort"], repo_dir=dest)
                    return False, dest, f"git pull failed for private memory repo: {err}"
        return True, dest, f"Synced private memory repo at {dest}"

    dest.parent.mkdir(parents=True, exist_ok=True)
    res = run_git_with_token(["clone", "--branch", branch, repo_url, str(dest)], token=token)
    if res.returncode != 0:
        # Handle brand-new empty repository gracefully by initializing locally + setting origin
        res2 = run_git_with_token(["clone", repo_url, str(dest)], token=token)
        if res2.returncode != 0:
            err = _scrub_secret((res2.stderr or res2.stdout).strip(), token)
            return False, dest, f"git clone failed for private memory repo: {err}"
    return True, dest, f"Cloned private memory repo into {dest}"


def configure_memory(
    repo_dir: str | Path | None = None,
    branch: str = "main",
    github_token: str | None = None,
    auto_sync: bool = True,
    memory_repo_url: str | None = None,
    memory_dir: str | Path | None = None,
) -> MemoryConfig:
    """Configure memory storage (dedicated private repo, custom Drive dir, or default repo `memory/`)."""
    clear_secret_cache()
    MEMORY_CONFIG.branch = branch or "main"
    MEMORY_CONFIG.github_token = resolve_github_token(github_token)
    MEMORY_CONFIG.auto_sync = bool(auto_sync)
    MEMORY_CONFIG.custom_memory_dir = None
    MEMORY_CONFIG.is_private_store = False

    explicit_mem_dir = str(memory_dir or "").strip()
    explicit_mem_repo = (memory_repo_url or "").strip()

    # Explicit custom memory directory (e.g. Google Drive) wins first
    if explicit_mem_dir:
        custom_path = Path(explicit_mem_dir).expanduser().resolve()
        custom_path.mkdir(parents=True, exist_ok=True)
        MEMORY_CONFIG.custom_memory_dir = custom_path
        MEMORY_CONFIG.is_private_store = True
        MEMORY_CONFIG.memory_repo_url = ""
        return MEMORY_CONFIG

    # Explicit private memory git repo wins next
    if explicit_mem_repo:
        ok, checkout_dir, _msg = _bootstrap_private_memory_repo(
            explicit_mem_repo,
            MEMORY_CONFIG.branch,
            MEMORY_CONFIG.github_token,
        )
        if ok:
            MEMORY_CONFIG.repo_dir = checkout_dir
            MEMORY_CONFIG.memory_repo_url = explicit_mem_repo
            MEMORY_CONFIG.is_private_store = True
            return MEMORY_CONFIG

    # Explicit local repo_dir (e.g. tests or local checkout without private store)
    if repo_dir is not None:
        MEMORY_CONFIG.repo_dir = Path(repo_dir).expanduser().resolve()
        MEMORY_CONFIG.memory_repo_url = ""
        return MEMORY_CONFIG

    # Otherwise check env / Colab Secrets for private backing store
    env_mem_dir = get_secret(("MEMORY_DIR", "INKLING_MEMORY_DIR")) or ""
    if env_mem_dir:
        custom_path = Path(env_mem_dir).expanduser().resolve()
        custom_path.mkdir(parents=True, exist_ok=True)
        MEMORY_CONFIG.custom_memory_dir = custom_path
        MEMORY_CONFIG.is_private_store = True
        MEMORY_CONFIG.memory_repo_url = ""
        return MEMORY_CONFIG

    env_mem_repo = get_secret(("MEMORY_REPO_URL", "INKLING_MEMORY_REPO")) or ""
    if env_mem_repo:
        ok, checkout_dir, _msg = _bootstrap_private_memory_repo(
            env_mem_repo,
            MEMORY_CONFIG.branch,
            MEMORY_CONFIG.github_token,
        )
        if ok:
            MEMORY_CONFIG.repo_dir = checkout_dir
            MEMORY_CONFIG.memory_repo_url = env_mem_repo
            MEMORY_CONFIG.is_private_store = True
            return MEMORY_CONFIG

    MEMORY_CONFIG.memory_repo_url = ""
    return MEMORY_CONFIG


def resolve_github_token(explicit_token: str | None = None) -> str | None:
    """Resolve GitHub token from explicit arg, env vars, or Google Colab Secrets."""
    if explicit_token and str(explicit_token).strip():
        return str(explicit_token).strip()
    if MEMORY_CONFIG.github_token:
        return MEMORY_CONFIG.github_token
    for env_key in ("GITHUB_TOKEN", "GH_TOKEN"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    for secret_key in ("GITHUB_TOKEN", "GH_TOKEN"):
        val = _read_colab_secret(secret_key)
        if val:
            return val
    return None


def _sanitize_topic(topic: str) -> str:
    cleaned = Path(topic or "MEMORY").name
    if cleaned.lower().endswith(".md"):
        cleaned = cleaned[:-3]
    cleaned = _TOPIC_RE.sub("_", cleaned).strip("._-")
    return cleaned or "MEMORY"


def _topic_path(topic: str) -> Path:
    safe_name = _sanitize_topic(topic)
    return MEMORY_CONFIG.memory_dir / f"{safe_name}.md"


def _scrub_secret(text: str, token: str | None) -> str:
    if token and token in text:
        return text.replace(token, "***")
    return text


def run_git_with_token(
    args: list[str],
    repo_dir: Path | None = None,
    token: str | None = None,
    timeout: int = 60,
) -> subprocess.CompletedProcess:
    """Run a git command cleanly with optional ephemeral GIT_ASKPASS token authentication."""
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"

    askpass_path: Path | None = None
    try:
        if token:
            fd, raw_path = tempfile.mkstemp(prefix="git_askpass_", suffix=".sh")
            askpass_path = Path(raw_path)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(
                    "#!/bin/sh\n"
                    'case "$1" in\n'
                    '  *Username*) printf "%s\\n" "$INKLING_GH_USER" ;;\n'
                    '  *) printf "%s\\n" "$INKLING_GH_TOKEN" ;;\n'
                    "esac\n"
                )
            os.chmod(askpass_path, stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)
            env["GIT_ASKPASS"] = str(askpass_path)
            env["INKLING_GH_USER"] = "x-access-token"
            env["INKLING_GH_TOKEN"] = token

        cmd = ["git"]
        if repo_dir is not None:
            cmd.extend(["-C", str(repo_dir)])
        cmd.extend(args)

        return subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    finally:
        if askpass_path is not None and askpass_path.exists():
            try:
                askpass_path.unlink()
            except OSError:
                pass


def _run_git(args: list[str], token: str | None = None) -> subprocess.CompletedProcess:
    return run_git_with_token(args, repo_dir=MEMORY_CONFIG.repo_dir, token=token)


def _ensure_git_identity() -> None:
    for key, fallback in (
        ("user.name", "Inkling Colab Agent"),
        ("user.email", "inkling-agent@users.noreply.github.com"),
    ):
        chk = _run_git(["config", "--get", key])
        if chk.returncode != 0 or not chk.stdout.strip():
            _run_git(["config", key, fallback])


def _load_json_dict(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_json_dict(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _load_journal_entries(limit: int = 20) -> list[dict[str, Any]]:
    jpath = MEMORY_CONFIG.journal_path
    if not jpath.exists():
        return []
    entries: list[dict[str, Any]] = []
    for line in jpath.read_text(encoding="utf-8", errors="replace").splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                entries.append(obj)
        except Exception:
            continue
    return entries[-limit:] if limit > 0 else entries


def memory_profile_get(section: str = "") -> str:
    """Read the living user/world identity profile (`memory/profile.json`)."""
    data = _load_json_dict(MEMORY_CONFIG.profile_path)
    if not data:
        return (
            "Living identity profile is empty (`memory/profile.json`). "
            "Use `memory_profile_set(section, key, value)` to build a stable record of user, machines, projects, and preferences."
        )
    if section.strip():
        sec = section.strip()
        if sec not in data:
            return f"Profile section '{sec}' not found. Existing sections: {sorted(data)}"
        return json.dumps({sec: data[sec]}, indent=2, ensure_ascii=False)
    return json.dumps(data, indent=2, ensure_ascii=False)


def memory_profile_set(
    section: str,
    key: str,
    value: Any,
    sync: bool | None = None,
) -> str:
    """Update a structured key in the living identity profile (`memory/profile.json`) in place."""
    sec = (section or "").strip()
    k = (key or "").strip()
    if not sec or not k:
        return "ERROR: Both `section` and `key` must be non-empty."
    data = _load_json_dict(MEMORY_CONFIG.profile_path)
    bucket = data.get(sec)
    if not isinstance(bucket, dict):
        bucket = {}
        data[sec] = bucket
    prev = bucket.get(k)
    bucket[k] = value
    data["_updated_at"] = datetime.now(timezone.utc).isoformat()
    _save_json_dict(MEMORY_CONFIG.profile_path, data)
    verb = "Updated" if prev is not None else "Added"
    summary = f"OK: {verb} profile `{sec}.{k}`."
    should_sync = MEMORY_CONFIG.auto_sync if sync is None else bool(sync)
    if should_sync:
        summary += " " + memory_sync(commit_message=f"memory(profile): update {sec}.{k}")
    return summary


def memory_fact_set(
    key: str,
    value: str,
    tags: list[str] | None = None,
    confidence: str = "high",
    sync: bool | None = None,
) -> str:
    """Store or supersede a structured living fact in `memory/facts.json` (avoids stale duplicates)."""
    clean_key = (key or "").strip()
    clean_val = (value or "").strip()
    if not clean_key or not clean_val:
        return "ERROR: Both `key` and `value` must be non-empty."
    store = _load_json_dict(MEMORY_CONFIG.facts_path)
    facts = store.get("facts")
    if not isinstance(facts, dict):
        facts = {}
        store["facts"] = facts

    now = datetime.now(timezone.utc).isoformat()
    existing = facts.get(clean_key)
    history = list(existing.get("history", [])) if isinstance(existing, dict) else []
    if isinstance(existing, dict) and existing.get("value") and existing.get("value") != clean_val:
        history.append({"value": existing["value"], "replaced_at": now})
        history = history[-5:]

    facts[clean_key] = {
        "value": clean_val,
        "tags": [str(t).strip() for t in (tags or []) if str(t).strip()],
        "confidence": (confidence or "high").strip().lower(),
        "updated_at": now,
        "history": history,
    }
    store["updated_at"] = now
    _save_json_dict(MEMORY_CONFIG.facts_path, store)
    verb = "Superseded" if existing else "Recorded"
    summary = f"OK: {verb} living fact `{clean_key}`."
    should_sync = MEMORY_CONFIG.auto_sync if sync is None else bool(sync)
    if should_sync:
        summary += " " + memory_sync(commit_message=f"memory(facts): {clean_key}")
    return summary


def memory_journal_add(
    summary: str,
    projects: list[str] | None = None,
    decisions: list[str] | None = None,
    open_threads: list[str] | None = None,
    session_id: str = "",
    sync: bool | None = None,
) -> str:
    """Append an episodic continuity entry to `memory/journal.jsonl`."""
    clean_summary = (summary or "").strip()
    if not clean_summary:
        return "ERROR: Journal `summary` must not be empty."
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "session_id": (session_id or "").strip(),
        "summary": clean_summary[:1500],
        "projects": [str(p).strip() for p in (projects or []) if str(p).strip()],
        "decisions": [str(d).strip() for d in (decisions or []) if str(d).strip()],
        "open_threads": [str(o).strip() for o in (open_threads or []) if str(o).strip()],
    }
    jpath = MEMORY_CONFIG.journal_path
    jpath.parent.mkdir(parents=True, exist_ok=True)
    with jpath.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    msg = f"OK: Recorded episodic journal entry ({entry['timestamp'][:16]} UTC)."
    should_sync = MEMORY_CONFIG.auto_sync if sync is None else bool(sync)
    if should_sync:
        msg += " " + memory_sync(commit_message="memory(journal): record session episode")
    return msg


def memory_journal_recent(limit: int = 6) -> str:
    """Read the most recent episodic session journal entries."""
    entries = _load_journal_entries(limit=max(1, min(int(limit), 25)))
    if not entries:
        return "No episodic journal entries recorded yet (`memory/journal.jsonl`)."
    lines: list[str] = []
    for e in reversed(entries):
        ts = str(e.get("timestamp", ""))[:16].replace("T", " ")
        proj = f" [{', '.join(e['projects'])}]" if e.get("projects") else ""
        block = [f"- **{ts} UTC**{proj}: {e.get('summary', '')}"]
        if e.get("decisions"):
            block.append("  Decisions: " + "; ".join(e["decisions"][:4]))
        if e.get("open_threads"):
            block.append("  Open threads: " + "; ".join(e["open_threads"][:4]))
        lines.append("\n".join(block))
    return "\n".join(lines)


def load_memory_context() -> str:
    """Build a living continuity brief from profile, episodic journal, facts, and markdown memory."""
    mem_dir = MEMORY_CONFIG.memory_dir
    if not mem_dir.exists():
        return ""

    sections: list[str] = []
    store_kind = "PRIVATE" if MEMORY_CONFIG.is_private_store else "REPO"
    header = f"[LIVING CONTINUITY MEMORY ({store_kind} `{mem_dir}`)]"

    profile = _load_json_dict(MEMORY_CONFIG.profile_path)
    profile_clean = {k: v for k, v in profile.items() if not k.startswith("_") and v}
    if profile_clean:
        p_lines: list[str] = []
        for sec, val in profile_clean.items():
            if isinstance(val, dict):
                kvs = ", ".join(f"{k}={v}" for k, v in list(val.items())[:8])
                p_lines.append(f"- {sec}: {kvs}")
            else:
                p_lines.append(f"- {sec}: {val}")
        sections.append("### Living Identity Profile (`profile.json`)\n" + "\n".join(p_lines)[:1400])

    recent_journal = _load_journal_entries(limit=4)
    if recent_journal:
        j_lines: list[str] = []
        open_threads: list[str] = []
        for e in recent_journal:
            ts = str(e.get("timestamp", ""))[:10]
            j_lines.append(f"- [{ts}] {str(e.get('summary', ''))[:220]}")
            for ot in e.get("open_threads") or []:
                if ot not in open_threads:
                    open_threads.append(ot)
        j_block = "### Recent Session Continuity (`journal.jsonl`)\n" + "\n".join(j_lines)
        if open_threads:
            j_block += "\n- Active open threads: " + "; ".join(open_threads[-5:])
        sections.append(j_block[:1500])

    facts_store = _load_json_dict(MEMORY_CONFIG.facts_path)
    facts_map = facts_store.get("facts") if isinstance(facts_store.get("facts"), dict) else {}
    if facts_map:
        sorted_facts = sorted(
            facts_map.items(),
            key=lambda kv: str(kv[1].get("updated_at", "")) if isinstance(kv[1], dict) else "",
            reverse=True,
        )[:10]
        f_lines = [
            f"- {k}: {v.get('value', '')}"
            for k, v in sorted_facts
            if isinstance(v, dict) and v.get("value")
        ]
        if f_lines:
            sections.append("### Active Living Facts (`facts.json`)\n" + "\n".join(f_lines)[:1200])

    files = sorted(p for p in mem_dir.glob("*.md") if p.is_file())
    primary = mem_dir / "MEMORY.md"
    if primary.exists():
        body = primary.read_text(encoding="utf-8", errors="replace").strip()
        if body:
            budget = max(1200, MAX_MEMORY_CONTEXT_CHARS - sum(len(s) for s in sections))
            if len(body) > budget:
                body = body[:budget] + "\n... [truncated; use memory_read to view more]"
            sections.append(f"### memory/MEMORY.md\n{body}")

    other_topics = [p.stem for p in files if p.name != "MEMORY.md"]
    if other_topics:
        sections.append(
            "### Additional memory topics (`memory_read(topic=...)`):\n"
            + ", ".join(other_topics)
        )

    if not sections:
        return ""
    return header + "\n\n" + "\n\n".join(sections)


def memory_list() -> str:
    """List all markdown memory files and structured living-memory records in `memory/`."""
    mem_dir = MEMORY_CONFIG.memory_dir
    if not mem_dir.exists():
        return f"Memory directory does not exist yet: {mem_dir}"
    lines: list[str] = []
    store_label = "private store" if MEMORY_CONFIG.is_private_store else "repo memory/"
    lines.append(f"Store: {store_label} (`{mem_dir}`)")

    profile = _load_json_dict(MEMORY_CONFIG.profile_path)
    prof_sections = [k for k in profile if not k.startswith("_")]
    if prof_sections:
        lines.append(f"- [profile.json] sections: {', '.join(prof_sections)}")

    facts_store = _load_json_dict(MEMORY_CONFIG.facts_path)
    facts_map = facts_store.get("facts") if isinstance(facts_store.get("facts"), dict) else {}
    if facts_map:
        lines.append(f"- [facts.json] {len(facts_map)} structured living fact(s)")

    journal_all = _load_journal_entries(limit=0)
    if journal_all:
        lines.append(f"- [journal.jsonl] {len(journal_all)} episodic session entry(ies)")

    files = sorted(p for p in mem_dir.glob("*.md") if p.is_file())
    for f in files:
        text = f.read_text(encoding="utf-8", errors="replace").strip()
        first_line = next((ln for ln in text.splitlines() if ln.strip()), "(empty)")
        lines.append(f"- {f.stem} ({len(text)} chars): {first_line[:100]}")

    if len(lines) == 1:
        return "(no memory files stored yet)"
    return "\n".join(lines)


def memory_read(topic: str = "MEMORY") -> str:
    """Read a memory topic file from `memory/<topic>.md`."""
    path = _topic_path(topic)
    if not path.exists():
        available = [p.stem for p in sorted(MEMORY_CONFIG.memory_dir.glob("*.md"))] if MEMORY_CONFIG.memory_dir.exists() else []
        return f"Memory topic '{_sanitize_topic(topic)}' not found. Available topics: {available}"
    content = path.read_text(encoding="utf-8", errors="replace")
    return f"Memory file: memory/{path.name}\n\n{content}"


def memory_sync(commit_message: str = "Update persistent agent memory", token: str | None = None) -> str:
    """Pull remote changes, commit `memory/`, and push to GitHub (or confirm Drive persistence)."""
    if MEMORY_CONFIG.custom_memory_dir is not None:
        return f"OK: Persistent custom memory directory active at `{MEMORY_CONFIG.custom_memory_dir}` (direct disk/Drive persistence)."

    repo = MEMORY_CONFIG.repo_dir
    if not (repo / ".git").exists():
        return f"ERROR: {repo} is not a git repository."

    MEMORY_CONFIG.memory_dir.mkdir(parents=True, exist_ok=True)
    _ensure_git_identity()

    _run_git(["add", "memory"])
    status = _run_git(["status", "--porcelain", "--", "memory"])
    has_changes = bool(status.stdout.strip())

    if has_changes:
        msg = (commit_message or "Update persistent agent memory").strip()
        commit_res = _run_git(["commit", "-m", msg, "--", "memory"])
        if commit_res.returncode != 0:
            err = (commit_res.stderr or commit_res.stdout).strip()
            return f"ERROR committing memory: {err}"

    remote_chk = _run_git(["remote", "get-url", "origin"])
    if remote_chk.returncode != 0:
        return "Committed locally to memory/ (no 'origin' remote configured)."

    remote_url = remote_chk.stdout.strip()
    resolved_token = resolve_github_token(token)
    if remote_url.startswith(("http://", "https://")) and not resolved_token:
        state = "Committed locally to memory/" if has_changes else "No new changes in memory/"
        return (
            f"{state}, but skipped GitHub push because no GITHUB_TOKEN / GH_TOKEN "
            "was found in environment or Colab Secrets."
        )

    branch = MEMORY_CONFIG.branch
    pull_res = _run_git(["pull", "--rebase", "--autostash", "origin", branch], token=resolved_token)
    if pull_res.returncode != 0:
        err = _scrub_secret((pull_res.stderr or pull_res.stdout).strip(), resolved_token)
        # Rebase may fail on a brand new remote branch; continue to push if remote ref simply didn't exist
        if "couldn't find remote ref" not in err.lower():
            _run_git(["rebase", "--abort"])
            return f"ERROR pulling before memory push: {err}"

    push_res = _run_git(["push", "origin", branch], token=resolved_token)
    if push_res.returncode != 0:
        err = _scrub_secret((push_res.stderr or push_res.stdout).strip(), resolved_token)
        return f"ERROR pushing memory to GitHub: {err}"

    action = "Committed and pushed" if has_changes else "Synced (already clean) with"
    target_label = "private memory repo" if MEMORY_CONFIG.is_private_store else f"`origin/{branch}` memory"
    return f"OK: {action} {target_label} successfully."


def memory_write(
    content: str,
    topic: str = "MEMORY",
    append: bool = True,
    sync: bool | None = None,
    commit_message: str = "",
) -> str:
    """Save a memory note under `memory/<topic>.md` and optionally sync to GitHub."""
    MEMORY_CONFIG.memory_dir.mkdir(parents=True, exist_ok=True)
    path = _topic_path(topic)
    body = (content or "").strip()
    if not body:
        return "ERROR: Refusing to write empty memory content."

    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    if append and path.exists():
        existing = path.read_text(encoding="utf-8", errors="replace").rstrip()
        updated = f"{existing}\n\n- [{timestamp}] {body}\n"
    elif append:
        updated = f"# {_sanitize_topic(topic)}\n\n- [{timestamp}] {body}\n"
    else:
        updated = body + "\n"

    path.write_text(updated, encoding="utf-8")
    summary = f"OK: Saved memory to memory/{path.name} ({len(updated)} chars)."

    should_sync = MEMORY_CONFIG.auto_sync if sync is None else bool(sync)
    if should_sync:
        msg = commit_message.strip() or f"memory({path.stem}): update {timestamp}"
        sync_status = memory_sync(commit_message=msg)
        return f"{summary} {sync_status}"
    return summary


def _tokenize_search(text: str) -> list[str]:
    return [tok for tok in re.findall(r"[a-z0-9_]+", text.lower()) if len(tok) >= 2]


def memory_search(query: str, top_k: int = 5) -> str:
    """BM25-style ranked search across markdown notes, living profile, facts, and episodic journal."""
    mem_dir = MEMORY_CONFIG.memory_dir
    if not mem_dir.exists():
        return "No memory directory found."
    q_terms = _tokenize_search(query or "")
    if not q_terms:
        return "ERROR: Query must contain at least one alphanumeric search term."

    chunks: list[tuple[str, str, list[str]]] = []
    for fpath in sorted(mem_dir.glob("*.md")):
        if not fpath.is_file():
            continue
        text = fpath.read_text(encoding="utf-8", errors="replace")
        for raw_block in re.split(r"\n{2,}", text):
            block = raw_block.strip()
            if not block:
                continue
            tokens = _tokenize_search(block)
            if tokens:
                chunks.append((fpath.name, block, tokens))

    profile = _load_json_dict(MEMORY_CONFIG.profile_path)
    for sec, val in profile.items():
        if sec.startswith("_"):
            continue
        block = f"[profile.{sec}] {json.dumps(val, ensure_ascii=False)}"
        tokens = _tokenize_search(block)
        if tokens:
            chunks.append(("profile.json", block, tokens))

    facts_store = _load_json_dict(MEMORY_CONFIG.facts_path)
    facts_map = facts_store.get("facts") if isinstance(facts_store.get("facts"), dict) else {}
    for k, v in facts_map.items():
        if not isinstance(v, dict):
            continue
        tags = " ".join(v.get("tags") or [])
        block = f"{k}: {v.get('value', '')}" + (f" (tags: {tags})" if tags else "")
        tokens = _tokenize_search(block)
        if tokens:
            chunks.append(("facts.json", block, tokens))

    for entry in _load_journal_entries(limit=100):
        ts = str(entry.get("timestamp", ""))[:10]
        parts = [f"[{ts}] {entry.get('summary', '')}"]
        if entry.get("projects"):
            parts.append("projects: " + ", ".join(entry["projects"]))
        if entry.get("decisions"):
            parts.append("decisions: " + "; ".join(entry["decisions"]))
        if entry.get("open_threads"):
            parts.append("open: " + "; ".join(entry["open_threads"]))
        block = " | ".join(parts)
        tokens = _tokenize_search(block)
        if tokens:
            chunks.append(("journal.jsonl", block, tokens))

    if not chunks:
        return "No searchable memory content stored yet."

    n_docs = len(chunks)
    avg_len = sum(len(c[2]) for c in chunks) / max(n_docs, 1)
    df: Counter[str] = Counter()
    for _, _, toks in chunks:
        for term in set(toks):
            df[term] += 1

    q_lower = (query or "").strip().lower()
    scored: list[tuple[float, str, str]] = []
    k1, b = 1.5, 0.75
    for fname, block, toks in chunks:
        tf = Counter(toks)
        doc_len = len(toks)
        score = 0.0
        for qt in q_terms:
            freq = tf.get(qt, 0)
            if freq == 0:
                # Partial prefix bonus for morphological variants (e.g. deploy -> deployed)
                freq = sum(0.5 for tok in tf if tok.startswith(qt) or qt.startswith(tok))
            if freq > 0:
                idf = math.log((n_docs - df.get(qt, 0) + 0.5) / (df.get(qt, 0) + 0.5) + 1.0)
                score += idf * ((freq * (k1 + 1.0)) / (freq + k1 * (1.0 - b + b * (doc_len / max(avg_len, 1.0)))))
        if q_lower in block.lower():
            score += 2.0
        if score > 0:
            scored.append((score, fname, block))

    if not scored:
        return f"No memory entries matched '{query}'."

    scored.sort(key=lambda item: item[0], reverse=True)
    limit = min(max(int(top_k), 1), 15)
    out = [
        f"{idx}. [{fname}] (score={sc:.2f})\n{blk[:600]}"
        for idx, (sc, fname, blk) in enumerate(scored[:limit], 1)
    ]
    return "\n\n".join(out)


def _sanitize_session_id(session_id: str) -> str:
    cleaned = Path(session_id or "session").name
    if cleaned.lower().endswith(".json"):
        cleaned = cleaned[:-5]
    cleaned = _TOPIC_RE.sub("_", cleaned).strip("._-")
    return cleaned or "session"


def save_session(
    session_id: str,
    history: list[dict[str, Any]],
    todos: list[dict[str, str]] | None = None,
    mode: str = "auto",
    model_name: str = "",
) -> Path:
    """Persist session conversation history + todos cleanly under `memory/sessions/`."""
    sdir = MEMORY_CONFIG.sessions_dir
    sdir.mkdir(parents=True, exist_ok=True)
    safe_id = _sanitize_session_id(session_id)
    path = sdir / f"{safe_id}.json"
    payload = {
        "session_id": safe_id,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "model": model_name,
        "mode": mode,
        "todos": todos or [],
        "history": history,
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def list_sessions() -> list[dict[str, Any]]:
    """Return metadata for saved sessions sorted newest-first."""
    sdir = MEMORY_CONFIG.sessions_dir
    if not sdir.exists():
        return []
    entries: list[dict[str, Any]] = []
    for p in sdir.glob("*.json"):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            hist = data.get("history") or []
            first_user = next((m.get("content", "") for m in hist if m.get("role") == "user"), "")
            entries.append(
                {
                    "session_id": data.get("session_id", p.stem),
                    "updated_at": data.get("updated_at", ""),
                    "messages": len(hist),
                    "model": data.get("model", ""),
                    "preview": str(first_user).splitlines()[0][:80] if first_user else "(empty)",
                }
            )
        except Exception:
            continue
    entries.sort(key=lambda e: e.get("updated_at", ""), reverse=True)
    return entries


def load_session(session_id: str = "latest") -> dict[str, Any]:
    """Load a saved session dict by ID or `'latest'`."""
    if session_id == "latest":
        items = list_sessions()
        if not items:
            raise FileNotFoundError("No saved sessions found.")
        session_id = items[0]["session_id"]
    path = MEMORY_CONFIG.sessions_dir / f"{_sanitize_session_id(session_id)}.json"
    if not path.exists():
        raise FileNotFoundError(f"Session '{session_id}' not found.")
    return json.loads(path.read_text(encoding="utf-8"))

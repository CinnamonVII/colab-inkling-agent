"""GitHub-backed persistent memory stored inside the repository's `memory/` directory."""

from __future__ import annotations

import json
import math
import os
import re
import stat
import subprocess
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_TOPIC_RE = re.compile(r"[^A-Za-z0-9._-]+")
MAX_MEMORY_CONTEXT_CHARS = 6000


class MemoryConfig:
    """Runtime settings for where memory files live and how GitHub sync authenticates."""

    def __init__(self) -> None:
        self.repo_dir: Path = self._detect_default_repo_dir()
        self.branch: str = "main"
        self.github_token: str | None = None
        self.auto_sync: bool = True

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
        return self.repo_dir / "memory"

    @property
    def sessions_dir(self) -> Path:
        return self.memory_dir / "sessions"


MEMORY_CONFIG = MemoryConfig()


def configure_memory(
    repo_dir: str | Path | None = None,
    branch: str = "main",
    github_token: str | None = None,
    auto_sync: bool = True,
) -> MemoryConfig:
    """Configure the repository root, target branch, and optional GitHub token for memory sync."""
    if repo_dir is not None:
        MEMORY_CONFIG.repo_dir = Path(repo_dir).expanduser().resolve()
    MEMORY_CONFIG.branch = branch or "main"
    MEMORY_CONFIG.github_token = resolve_github_token(github_token)
    MEMORY_CONFIG.auto_sync = bool(auto_sync)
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
    try:
        from google.colab import userdata  # type: ignore

        for secret_key in ("GITHUB_TOKEN", "GH_TOKEN"):
            try:
                val = (userdata.get(secret_key) or "").strip()
                if val:
                    return val
            except Exception:
                continue
    except Exception:
        pass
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


def load_memory_context() -> str:
    """Build a compact persistent-memory block from `memory/` for the agent's system prompt."""
    mem_dir = MEMORY_CONFIG.memory_dir
    if not mem_dir.exists():
        return ""

    files = sorted(p for p in mem_dir.glob("*.md") if p.is_file())
    if not files:
        return ""

    sections = ["[PERSISTENT GITHUB MEMORY (`memory/`)]"]
    primary = mem_dir / "MEMORY.md"
    if primary.exists():
        body = primary.read_text(encoding="utf-8", errors="replace").strip()
        if len(body) > MAX_MEMORY_CONTEXT_CHARS:
            body = body[:MAX_MEMORY_CONTEXT_CHARS] + "\n... [truncated; use memory_read to view more]"
        sections.append(f"### memory/MEMORY.md\n{body}")

    other_topics = [p.stem for p in files if p.name != "MEMORY.md"]
    if other_topics:
        sections.append(
            "### Additional memory topics (call `memory_read(topic=...)` to inspect):\n"
            + ", ".join(other_topics)
        )
    return "\n\n".join(sections)


def memory_list() -> str:
    """List all markdown memory files in `memory/`."""
    mem_dir = MEMORY_CONFIG.memory_dir
    if not mem_dir.exists():
        return f"Memory directory does not exist yet: {mem_dir}"
    files = sorted(p for p in mem_dir.glob("*.md") if p.is_file())
    if not files:
        return "(no memory files stored yet)"
    lines = []
    for f in files:
        text = f.read_text(encoding="utf-8", errors="replace").strip()
        first_line = next((ln for ln in text.splitlines() if ln.strip()), "(empty)")
        lines.append(f"- {f.stem} ({len(text)} chars): {first_line[:100]}")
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
    """Pull remote changes, commit `memory/`, and push to GitHub (requires GITHUB_TOKEN for HTTPS remotes)."""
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
    return f"OK: {action} `origin/{branch}` memory successfully."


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
    """BM25-style ranked search across all markdown notes in `memory/`."""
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

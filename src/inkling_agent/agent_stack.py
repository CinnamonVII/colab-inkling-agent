"""Live sync and progressive skill loader for `CinnamonVII/agent-stack`."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import tarfile
import time
from pathlib import Path
from typing import Any

import requests

from .mcp_hub import MCP_HUB
from .memory import MEMORY_CONFIG, resolve_github_token, run_git_with_token

DEFAULT_AGENT_STACK_URL = "https://github.com/CinnamonVII/agent-stack.git"
MAX_SKILL_TEXT_CHARS = 8000
_SKILL_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


class AgentStackConfig:
    """Configuration for cloning/updating `agent-stack` and storing synced skills."""

    def __init__(self) -> None:
        self.repo_url: str = DEFAULT_AGENT_STACK_URL
        self.branch: str = "main"
        self.repo_dir: Path = self._default_repo_dir()
        self.skills_dir: Path = MEMORY_CONFIG.repo_dir / ".agent_stack_cache" / "skills"
        self.github_token: str | None = None
        self.auto_check_updates: bool = True
        self.sync_interval_s: int = 300
        self.last_check_ts: float = 0.0
        self.last_remote_sha: str = ""
        self.last_sync_summary: str = ""

    @staticmethod
    def _default_repo_dir() -> Path:
        env_dir = os.environ.get("INKLING_AGENT_STACK_DIR")
        if env_dir:
            return Path(env_dir).expanduser().resolve()
        if Path("/content").exists():
            return Path("/content/agent-stack")
        sibling = MEMORY_CONFIG.repo_dir.parent / "agent-stack"
        if (sibling / ".git").exists():
            return sibling
        return MEMORY_CONFIG.repo_dir / ".agent_stack_repo"


AGENT_STACK_CONFIG = AgentStackConfig()


def configure_agent_stack(
    repo_url: str = DEFAULT_AGENT_STACK_URL,
    branch: str = "main",
    repo_dir: str | Path | None = None,
    skills_dir: str | Path | None = None,
    github_token: str | None = None,
    auto_check_updates: bool = True,
    sync_interval_s: int = 300,
) -> AgentStackConfig:
    """Configure `agent-stack` remote, local cache directories, and auto-update cadence."""
    AGENT_STACK_CONFIG.repo_url = repo_url or DEFAULT_AGENT_STACK_URL
    AGENT_STACK_CONFIG.branch = branch or "main"
    if repo_dir is not None:
        AGENT_STACK_CONFIG.repo_dir = Path(repo_dir).expanduser().resolve()
    else:
        AGENT_STACK_CONFIG.repo_dir = AgentStackConfig._default_repo_dir()
    if skills_dir is not None:
        AGENT_STACK_CONFIG.skills_dir = Path(skills_dir).expanduser().resolve()
    else:
        AGENT_STACK_CONFIG.skills_dir = MEMORY_CONFIG.repo_dir / ".agent_stack_cache" / "skills"
    AGENT_STACK_CONFIG.github_token = resolve_github_token(github_token)
    AGENT_STACK_CONFIG.auto_check_updates = bool(auto_check_updates)
    AGENT_STACK_CONFIG.sync_interval_s = max(10, int(sync_interval_s))
    return AGENT_STACK_CONFIG


def _resolve_stack_token() -> str | None:
    for env_key in ("AGENT_STACK_TOKEN", "GITHUB_TOKEN", "GH_TOKEN"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    return resolve_github_token(AGENT_STACK_CONFIG.github_token)


def _load_fixups(fixups_path: Path) -> dict[str, list[tuple[str, str]]]:
    mapping: dict[str, list[tuple[str, str]]] = {}
    if not fixups_path.exists():
        return mapping
    for line in fixups_path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) != 3:
            continue
        mapping.setdefault(parts[0], []).append((parts[1], parts[2]))
    return mapping


def _apply_fixups(skill_id: str, dest: Path, fixups: dict[str, list[tuple[str, str]]]) -> None:
    pairs = fixups.get(skill_id)
    if not pairs:
        return
    exts = (".md", ".yaml", ".yml", ".json", ".py", ".sh")
    for root, _dirs, files in os.walk(dest):
        for fname in files:
            if not fname.endswith(exts):
                continue
            p = Path(root) / fname
            text = p.read_text(encoding="utf-8", errors="ignore")
            updated = text
            for find, repl in pairs:
                updated = updated.replace(find, repl)
            if updated != text:
                p.write_text(updated, encoding="utf-8")


def _tree_digest(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(root)).encode("utf-8"))
            h.update(p.read_bytes())
    return h.hexdigest()


def _install_locked_skill(
    skill_id: str,
    repo: str,
    commit: str,
    subpath: str,
    license_name: str,
    dest: Path,
    fixups: dict[str, list[tuple[str, str]]],
) -> tuple[bool, str]:
    url = f"https://codeload.github.com/{repo}/tar.gz/{commit}"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()

    staging = dest.parent / f".staging_{skill_id}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)

    try:
        with tarfile.open(fileobj=io.BytesIO(resp.content), mode="r:gz") as tf:
            members = tf.getmembers()
            if not members:
                return False, f"{skill_id}: empty tarball"
            top_prefix = members[0].name.split("/", 1)[0]
            rel_sub = "" if subpath == "." else subpath.strip("/")
            wanted_prefix = f"{top_prefix}/{rel_sub}".rstrip("/")

            extracted = 0
            for m in members:
                if m.name != wanted_prefix and not m.name.startswith(wanted_prefix + "/"):
                    continue
                inner_rel = m.name[len(wanted_prefix) :].lstrip("/")
                if not inner_rel:
                    continue
                target = (staging / inner_rel).resolve()
                if staging.resolve() not in target.parents:
                    continue
                if m.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                elif m.isfile():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    src_f = tf.extractfile(m)
                    if src_f is not None:
                        target.write_bytes(src_f.read())
                        extracted += 1

        if not (staging / "SKILL.md").exists():
            return False, f"{skill_id}: missing SKILL.md at {repo}@{commit[:10]}:{subpath}"

        _apply_fixups(skill_id, staging, fixups)
        if dest.exists():
            shutil.rmtree(dest)
        staging.rename(dest)
        return True, f"installed {skill_id} ({repo}@{commit[:8]}, {license_name})"
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)


def _sync_repo_checkout(token: str | None) -> tuple[bool, str, str]:
    repo_dir = AGENT_STACK_CONFIG.repo_dir
    branch = AGENT_STACK_CONFIG.branch
    url = AGENT_STACK_CONFIG.repo_url

    if (repo_dir / ".git").exists():
        # Only pull if there's an origin remote (local test fixtures might already be fresh)
        rem = run_git_with_token(["remote", "get-url", "origin"], repo_dir=repo_dir)
        if rem.returncode == 0:
            res = run_git_with_token(["pull", "--rebase", "--autostash", "origin", branch], repo_dir=repo_dir, token=token)
            if res.returncode != 0:
                err = (res.stderr or res.stdout).strip()
                if token:
                    err = err.replace(token, "***")
                return False, "", f"git pull failed for {url}: {err}"
    else:
        repo_dir.parent.mkdir(parents=True, exist_ok=True)
        res = run_git_with_token(["clone", "--depth", "1", "--branch", branch, url, str(repo_dir)], token=token)
        if res.returncode != 0:
            err = (res.stderr or res.stdout).strip()
            if token:
                err = err.replace(token, "***")
            return False, "", f"git clone failed for {url}: {err}"

    head = run_git_with_token(["rev-parse", "HEAD"], repo_dir=repo_dir)
    sha = head.stdout.strip() if head.returncode == 0 else "local"
    return True, sha, "ok"


def sync_agent_stack(force: bool = False, probe_mcp: bool = True) -> str:
    """Sync skills + MCP definitions from `agent-stack`, installing anything new or changed."""
    token = _resolve_stack_token()
    ok, head_sha, msg = _sync_repo_checkout(token)
    AGENT_STACK_CONFIG.last_check_ts = time.time()
    if not ok:
        AGENT_STACK_CONFIG.last_sync_summary = msg
        return (
            f"ERROR syncing agent-stack: {msg}\n"
            "Hint: If CinnamonVII/agent-stack is private, set Colab Secret GITHUB_TOKEN (or AGENT_STACK_TOKEN)."
        )

    AGENT_STACK_CONFIG.last_remote_sha = head_sha
    repo_dir = AGENT_STACK_CONFIG.repo_dir
    skills_dir = AGENT_STACK_CONFIG.skills_dir
    skills_dir.mkdir(parents=True, exist_ok=True)

    state_path = skills_dir / ".sync_state.json"
    prev_state: dict[str, Any] = {}
    if state_path.exists() and not force:
        try:
            prev_state = json.loads(state_path.read_text(encoding="utf-8"))
        except Exception:
            prev_state = {}
    prev_skills: dict[str, str] = prev_state.get("skills", {})
    new_skills_state: dict[str, str] = {}

    fixups_path = repo_dir / "data" / "fixups.tsv"
    fixups_bytes = fixups_path.read_bytes() if fixups_path.exists() else b""
    fixups_hash = hashlib.sha256(fixups_bytes).hexdigest()[:12]
    fixups = _load_fixups(fixups_path)

    installed: list[str] = []
    unchanged: list[str] = []
    failed: list[str] = []

    lock_path = repo_dir / "data" / "skills.lock.tsv"
    if lock_path.exists():
        for line in lock_path.read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 4:
                continue
            skill_id, repo, commit, subpath = parts[:4]
            license_name = parts[4] if len(parts) > 4 else ""
            fp = f"locked:{repo}@{commit}:{subpath}:{fixups_hash}"
            dest = skills_dir / skill_id

            if not force and prev_skills.get(skill_id) == fp and (dest / "SKILL.md").exists():
                unchanged.append(skill_id)
                new_skills_state[skill_id] = fp
                continue

            try:
                ok_skill, note = _install_locked_skill(
                    skill_id=skill_id,
                    repo=repo,
                    commit=commit,
                    subpath=subpath,
                    license_name=license_name,
                    dest=dest,
                    fixups=fixups,
                )
                if ok_skill:
                    installed.append(skill_id)
                    new_skills_state[skill_id] = fp
                else:
                    failed.append(note)
            except Exception as exc:
                failed.append(f"{skill_id}: {exc}")

    bundled_root = repo_dir / "skills"
    if bundled_root.is_dir():
        for src in sorted(bundled_root.iterdir()):
            if not src.is_dir() or not (src / "SKILL.md").exists():
                continue
            skill_id = src.name
            fp = f"bundled:{_tree_digest(src)}"
            dest = skills_dir / skill_id
            if not force and prev_skills.get(skill_id) == fp and (dest / "SKILL.md").exists():
                unchanged.append(skill_id)
                new_skills_state[skill_id] = fp
                continue
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(src, dest)
            installed.append(skill_id)
            new_skills_state[skill_id] = fp

    # Prune skills that were removed upstream
    removed: list[str] = []
    for old_id in prev_skills:
        if old_id not in new_skills_state:
            old_dir = skills_dir / old_id
            if old_dir.exists():
                shutil.rmtree(old_dir, ignore_errors=True)
            removed.append(old_id)

    state_path.write_text(
        json.dumps({"head": head_sha, "skills": new_skills_state}, indent=2),
        encoding="utf-8",
    )

    mcp_path = repo_dir / "data" / "mcp.json"
    mcp_summary = MCP_HUB.load_catalog(mcp_path if mcp_path.exists() else None)
    if probe_mcp and MCP_HUB.servers:
        MCP_HUB.probe_no_auth_remote_servers(timeout=8.0)

    ready_mcps = [n for n, e in MCP_HUB.servers.items() if e.status == "ready"]
    summary = (
        f"Synced agent-stack@{head_sha[:8]}: "
        f"{len(installed)} new/updated skills {installed}, "
        f"{len(unchanged)} unchanged, {len(removed)} removed, {len(failed)} failed. "
        f"{mcp_summary} (ready now: {ready_mcps})."
    )
    if failed:
        summary += f"\nFailures: {failed}"
    AGENT_STACK_CONFIG.last_sync_summary = summary
    return summary


def maybe_sync_agent_stack() -> str | None:
    """Throttled remote-HEAD check; automatically syncs if new commits appear on agent-stack."""
    if not AGENT_STACK_CONFIG.auto_check_updates:
        return None
    now = time.time()
    if now - AGENT_STACK_CONFIG.last_check_ts < AGENT_STACK_CONFIG.sync_interval_s:
        return None
    AGENT_STACK_CONFIG.last_check_ts = now

    token = _resolve_stack_token()
    res = run_git_with_token(
        ["ls-remote", AGENT_STACK_CONFIG.repo_url, f"refs/heads/{AGENT_STACK_CONFIG.branch}"],
        token=token,
        timeout=8,
    )
    if res.returncode != 0 or not res.stdout.strip():
        return None
    remote_sha = res.stdout.split()[0].strip()
    if remote_sha and remote_sha != AGENT_STACK_CONFIG.last_remote_sha:
        return sync_agent_stack(force=False, probe_mcp=True)
    return None


def parse_skill_frontmatter(skill_md: str) -> tuple[str, str]:
    """Extract YAML frontmatter `name` and `description` cleanly without PyYAML."""
    lines = skill_md.splitlines()
    if not lines or lines[0].strip() != "---":
        return "", ""
    name = ""
    desc_lines: list[str] = []
    collecting_desc = False
    for line in lines[1:]:
        if line.strip() == "---":
            break
        if line.startswith("name:"):
            collecting_desc = False
            name = line.split(":", 1)[1].strip().strip("\"'")
        elif line.startswith("description:"):
            val = line.split(":", 1)[1].strip()
            if val in (">-", ">", "|", "|-"):
                collecting_desc = True
            else:
                collecting_desc = False
                desc_lines.append(val.strip("\"'"))
        elif collecting_desc and (line.startswith(" ") or line.startswith("\t")):
            desc_lines.append(line.strip())
        elif line and not line[0].isspace():
            collecting_desc = False
    return name, " ".join(desc_lines).strip()


def load_skills_index_context() -> str:
    """Return a compact progressive-disclosure index of all synced `agent-stack` skills."""
    skills_dir = AGENT_STACK_CONFIG.skills_dir
    if not skills_dir.exists():
        return ""
    items: list[str] = []
    for entry in sorted(skills_dir.iterdir()):
        skill_file = entry / "SKILL.md"
        if not entry.is_dir() or not skill_file.exists():
            continue
        _parsed_name, desc = parse_skill_frontmatter(skill_file.read_text(encoding="utf-8", errors="replace"))
        short_desc = (desc[:90] + "...") if len(desc) > 90 else desc
        items.append(f"- {entry.name}: {short_desc or 'Use read_skill.'}")
    if not items:
        return ""
    return "[SYNCED AGENT-STACK SKILLS (call `read_skill(name)` before following one)]\n" + "\n".join(items)


def select_relevant_skills_hint(query: str, top_k: int = 3) -> str:
    """Surface top query-relevant skills in the current turn without mutating the static system prefix."""
    skills_dir = AGENT_STACK_CONFIG.skills_dir
    if not skills_dir.exists():
        return ""
    tokens = {t for t in re.findall(r"[a-z0-9]{3,}", (query or "").lower())}
    if not tokens:
        return ""
    scored: list[tuple[int, str, str]] = []
    for entry in sorted(skills_dir.iterdir()):
        skill_file = entry / "SKILL.md"
        if not entry.is_dir() or not skill_file.exists():
            continue
        _parsed_name, desc = parse_skill_frontmatter(skill_file.read_text(encoding="utf-8", errors="replace"))
        haystack = set(re.findall(r"[a-z0-9]{3,}", f"{entry.name} {desc}".lower()))
        score = len(tokens & haystack)
        # Boost direct skill-name token hits
        name_tokens = set(re.findall(r"[a-z0-9]{3,}", entry.name.lower()))
        score += 2 * len(tokens & name_tokens)
        if score >= 2:
            scored.append((score, entry.name, desc[:110]))
    if not scored:
        return ""
    scored.sort(key=lambda item: (-item[0], item[1]))
    picks = [f"`{name}` ({desc})" for _, name, desc in scored[:top_k]]
    return "[RELEVANT SKILLS FOR THIS TURN]\nConsider `read_skill(name)` for: " + "; ".join(picks)


def _resolve_skill_dir(name: str) -> Path | None:
    skills_dir = AGENT_STACK_CONFIG.skills_dir
    if not skills_dir.exists():
        return None
    safe_id = _SKILL_NAME_RE.sub("_", Path(name or "").name).strip("._-")
    if not safe_id:
        return None
    direct = (skills_dir / safe_id).resolve()
    if direct.exists() and (direct / "SKILL.md").exists():
        return direct
    for entry in sorted(skills_dir.iterdir()):
        skill_file = entry / "SKILL.md"
        if not entry.is_dir() or not skill_file.exists():
            continue
        fm_name, _ = parse_skill_frontmatter(skill_file.read_text(encoding="utf-8", errors="replace"))
        if fm_name == safe_id or fm_name == name:
            return entry.resolve()
    return None


def tool_list_skills() -> str:
    """List all skills synced from `agent-stack`."""
    skills_dir = AGENT_STACK_CONFIG.skills_dir
    if not skills_dir.exists():
        return "No skills synced yet. Call `sync_agent_stack` first."
    rows = []
    for entry in sorted(skills_dir.iterdir()):
        skill_file = entry / "SKILL.md"
        if not entry.is_dir() or not skill_file.exists():
            continue
        _, desc = parse_skill_frontmatter(skill_file.read_text(encoding="utf-8", errors="replace"))
        rows.append(f"- {entry.name}: {desc[:180]}")
    return "\n".join(rows) if rows else "(no skills installed)"


def tool_read_skill(name: str, resource_path: str = "") -> str:
    """Read a synced skill's `SKILL.md` or an auxiliary file inside that skill's folder."""
    skill_dir = _resolve_skill_dir(name)
    if skill_dir is None:
        avail = [p.name for p in sorted(AGENT_STACK_CONFIG.skills_dir.iterdir()) if (p / "SKILL.md").exists()] if AGENT_STACK_CONFIG.skills_dir.exists() else []
        return f"ERROR: Skill '{name}' not found. Available skills: {avail}"

    rel = (resource_path or "SKILL.md").lstrip("/")
    target = (skill_dir / rel).resolve()
    if skill_dir not in target.parents and target != skill_dir:
        return "ERROR: Path traversal outside skill directory is forbidden."
    if not target.exists() or target.is_dir():
        return f"ERROR: Skill resource not found: {rel}"

    text = target.read_text(encoding="utf-8", errors="replace")
    if len(text) > MAX_SKILL_TEXT_CHARS:
        text = text[:MAX_SKILL_TEXT_CHARS] + f"\n... [truncated {len(text) - MAX_SKILL_TEXT_CHARS} chars]"
    return f"Skill `{skill_dir.name}` ({rel}):\n\n{text}"


def tool_sync_agent_stack(force: bool = False) -> str:
    """Pull `agent-stack`, install new/updated skills, and reload MCP server definitions."""
    return sync_agent_stack(force=bool(force), probe_mcp=True)

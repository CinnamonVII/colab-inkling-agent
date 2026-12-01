"""Real-world reach bridges: unified world status, Discord Bot API, and Jellyfin API."""

from __future__ import annotations

import json
import shutil
from typing import Any

import requests

from .memory import MEMORY_CONFIG, _load_json_dict, get_secret, resolve_github_token
from .proc_ssh import list_configured_ssh_aliases

DISCORD_API_BASE = "https://discord.com/api/v10"
MAX_WORLD_OUTPUT_CHARS = 8000


def _truncate(text: str, limit: int = MAX_WORLD_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated {len(text) - limit} chars]"


def _has_playwright() -> bool:
    try:
        import playwright  # noqa: F401

        return True
    except Exception:
        return False


def _detect_browser_binary() -> str | None:
    for name in ("chromium", "chromium-browser", "google-chrome", "google-chrome-stable"):
        found = shutil.which(name)
        if found:
            return found
    return None


def _load_world_map() -> dict[str, Any]:
    merged: dict[str, Any] = {}
    profile = _load_json_dict(MEMORY_CONFIG.profile_path)
    for sec in ("machines", "projects", "world"):
        if isinstance(profile.get(sec), dict) and profile[sec]:
            merged[sec] = profile[sec]

    raw_env = get_secret(("WORLD_MAP_JSON", "INKLING_WORLD_MAP"))
    if raw_env:
        try:
            parsed = json.loads(raw_env)
            if isinstance(parsed, dict):
                merged.update(parsed)
        except Exception:
            pass
    return merged


def get_world_readiness() -> dict[str, Any]:
    """Structured readiness summary for UI/status/system prompt (never exposes secret values)."""
    ssh_aliases = list_configured_ssh_aliases()
    ssh_key_ready = bool(get_secret(("SSH_PRIVATE_KEY", "SSH_KEY")))
    discord_ready = bool(get_secret(("DISCORD_BOT_TOKEN", "DISCORD_TOKEN")))
    jf_url = (get_secret(("JELLYFIN_URL",)) or "").rstrip("/")
    jf_key = bool(get_secret(("JELLYFIN_API_KEY", "JELLYFIN_TOKEN")))
    jellyfin_ready = bool(jf_url and jf_key)
    gh_ready = bool(resolve_github_token())
    blender_bin = shutil.which("blender")
    browser_bin = _detect_browser_binary()
    pw_ready = _has_playwright()

    return {
        "private_memory": {
            "ready": bool(MEMORY_CONFIG.is_private_store),
            "mode": (
                "custom_dir"
                if MEMORY_CONFIG.custom_memory_dir is not None
                else ("private_repo" if MEMORY_CONFIG.memory_repo_url else "default_repo")
            ),
            "dir": str(MEMORY_CONFIG.memory_dir),
            "github_token": gh_ready,
        },
        "ssh": {
            "ready": bool(ssh_aliases and ssh_key_ready),
            "hosts": ssh_aliases,
            "key_set": ssh_key_ready,
        },
        "discord": {
            "ready": discord_ready,
        },
        "jellyfin": {
            "ready": jellyfin_ready,
            "url_set": bool(jf_url),
        },
        "visual_feedback": {
            "web_preview_ready": bool(pw_ready or browser_bin),
            "playwright": pw_ready,
            "browser_bin": browser_bin or "",
            "local_blender": blender_bin or "",
        },
        "world_map": _load_world_map(),
    }


def load_world_context() -> str:
    """Compact real-world reach brief injected into the agent's system prompt."""
    info = get_world_readiness()
    live: list[str] = []
    if info["private_memory"]["ready"]:
        live.append(f"Private Memory ({info['private_memory']['mode']})")
    if info["ssh"]["hosts"]:
        live.append(f"SSH hosts: {', '.join(info['ssh']['hosts'][:6])}")
    if info["discord"]["ready"]:
        live.append("Discord Bot API (`discord_inspect`/`discord_send`)")
    if info["jellyfin"]["ready"]:
        live.append("Jellyfin API (`jellyfin_query`)")
    if info["visual_feedback"]["web_preview_ready"]:
        live.append("Visual Web Preview (`web_preview`)")
    if info["visual_feedback"]["local_blender"]:
        live.append("Local Blender Render (`render_blender_preview`)")
    elif info["ssh"]["hosts"]:
        live.append("Remote Blender/Desktop Preview (`render_blender_preview`/`ssh_screenshot` via SSH)")

    lines = ["[WORLD REACH & FEEDBACK BRIDGES]"]
    if live:
        lines.append("Live now: " + " | ".join(live))
    else:
        lines.append("No external world bridges configured yet. Call `world_status` to inspect exact Colab Secrets needed.")

    wmap = info.get("world_map") or {}
    if wmap:
        compact = json.dumps(wmap, ensure_ascii=False)
        lines.append(f"Known World Map: {compact[:600]}")
    return "\n".join(lines)


def tool_world_status() -> str:
    """Inspect readiness of private memory, SSH reach, Discord, Jellyfin, and visual feedback tools."""
    info = get_world_readiness()
    pm = info["private_memory"]
    ssh = info["ssh"]
    vf = info["visual_feedback"]

    lines = [
        "=== World Reach & Continuity Status ===",
        f"- Private Memory : {'READY' if pm['ready'] else 'FALLBACK (repo memory/)'} "
        f"[mode={pm['mode']}, dir={pm['dir']}, GITHUB_TOKEN={'set' if pm['github_token'] else 'missing'}]",
        "  -> To isolate personal memory privately, set Colab Secret `MEMORY_REPO_URL` (private git repo) or `MEMORY_DIR` (Google Drive path) + `GITHUB_TOKEN`.",
        f"- SSH Reach      : {'READY' if ssh['ready'] else 'NOT CONFIGURED'} "
        f"[hosts={ssh['hosts'] or 'none'}, SSH_PRIVATE_KEY={'set' if ssh['key_set'] else 'missing'}]",
        "  -> Set Colab Secrets `SSH_PRIVATE_KEY` + `SSH_HOSTS_JSON` (supports `proxy_command` for Cloudflare Tunnel SSH / Tailscale).",
        f"- Discord Bridge : {'READY' if info['discord']['ready'] else 'NOT CONFIGURED'} "
        "(Colab Secret: `DISCORD_BOT_TOKEN`)",
        f"- Jellyfin Bridge: {'READY' if info['jellyfin']['ready'] else 'NOT CONFIGURED'} "
        "(Colab Secrets: `JELLYFIN_URL` + `JELLYFIN_API_KEY`)",
        f"- Web Preview    : {'READY' if vf['web_preview_ready'] else 'UNAVAILABLE'} "
        f"[playwright={vf['playwright']}, browser={vf['browser_bin'] or 'none'}]",
        f"- Blender Render : {'LOCAL READY' if vf['local_blender'] else ('REMOTE VIA SSH' if ssh['ready'] else 'NOT INSTALLED LOCALLY')}",
    ]
    if info["world_map"]:
        lines.append("\nConfigured World Map:")
        lines.append(json.dumps(info["world_map"], indent=2, ensure_ascii=False)[:1500])
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Discord Bot REST API v10 connector
# --------------------------------------------------------------------------
def _discord_headers() -> tuple[dict[str, str] | None, str]:
    token = get_secret(("DISCORD_BOT_TOKEN", "DISCORD_TOKEN"))
    if not token:
        return None, "ERROR: Discord bridge not configured. Set `DISCORD_BOT_TOKEN` in Colab Secrets or environment."
    return {
        "Authorization": f"Bot {token}",
        "User-Agent": "InklingAgentBridge/1.0",
        "Content-Type": "application/json",
    }, ""


def tool_discord_inspect(
    action: str = "me",
    guild_id: str = "",
    channel_id: str = "",
    limit: int = 15,
) -> str:
    """Read-only inspection of a Discord bot/server (`me`, `guilds`, `channels`, `messages`)."""
    headers, err = _discord_headers()
    if headers is None:
        return err

    act = (action or "me").strip().lower()
    clamped_limit = min(max(int(limit), 1), 50)
    try:
        if act == "me":
            r = requests.get(f"{DISCORD_API_BASE}/users/@me", headers=headers, timeout=15)
            r.raise_for_status()
            d = r.json()
            return f"Discord Bot: {d.get('username')}#{d.get('discriminator', '0')} (id={d.get('id')})"

        if act == "guilds":
            r = requests.get(f"{DISCORD_API_BASE}/users/@me/guilds", headers=headers, timeout=15)
            r.raise_for_status()
            guilds = r.json()
            if not guilds:
                return "Bot is not in any guilds."
            return "\n".join(f"- {g.get('name')} (id={g.get('id')})" for g in guilds[:clamped_limit])

        if act == "channels":
            if not guild_id.strip():
                return "ERROR: `guild_id` is required for action='channels'."
            r = requests.get(f"{DISCORD_API_BASE}/guilds/{guild_id.strip()}/channels", headers=headers, timeout=15)
            r.raise_for_status()
            chans = r.json()
            lines = [
                f"- #{c.get('name')} (id={c.get('id')}, type={c.get('type')})"
                for c in chans
                if c.get("name")
            ]
            return _truncate("\n".join(lines) if lines else "(no channels)")

        if act == "messages":
            if not channel_id.strip():
                return "ERROR: `channel_id` is required for action='messages'."
            r = requests.get(
                f"{DISCORD_API_BASE}/channels/{channel_id.strip()}/messages",
                headers=headers,
                params={"limit": clamped_limit},
                timeout=15,
            )
            r.raise_for_status()
            msgs = r.json()
            if not msgs:
                return "(no recent messages)"
            lines = []
            for m in reversed(msgs):
                author = (m.get("author") or {}).get("username", "unknown")
                ts = str(m.get("timestamp", ""))[:19]
                body = (m.get("content") or "").strip()
                atts = len(m.get("attachments") or [])
                suffix = f" [+{atts} attachment(s)]" if atts else ""
                lines.append(f"[{ts}] {author}: {body}{suffix}")
            return _truncate("\n".join(lines))

        return f"ERROR: Unsupported Discord inspect action '{act}'. Use: me | guilds | channels | messages."
    except Exception as exc:
        return f"ERROR calling Discord API ({act}): {exc}"


def tool_discord_send(channel_id: str, content: str) -> str:
    """Send a message to a Discord channel via the configured bot (`DISCORD_BOT_TOKEN`)."""
    headers, err = _discord_headers()
    if headers is None:
        return err
    cid = (channel_id or "").strip()
    body = (content or "").strip()
    if not cid or not body:
        return "ERROR: Both `channel_id` and `content` are required."
    try:
        r = requests.post(
            f"{DISCORD_API_BASE}/channels/{cid}/messages",
            headers=headers,
            json={"content": body[:2000]},
            timeout=15,
        )
        r.raise_for_status()
        d = r.json()
        return f"OK: Sent Discord message id={d.get('id')} to channel {cid}."
    except Exception as exc:
        return f"ERROR sending Discord message: {exc}"


# --------------------------------------------------------------------------
# Jellyfin Media Server REST API connector
# --------------------------------------------------------------------------
def tool_jellyfin_query(
    action: str = "status",
    query: str = "",
    limit: int = 15,
) -> str:
    """Inspect a Jellyfin server (`status`, `sessions`, `libraries`, `search`, `recent`)."""
    base = (get_secret(("JELLYFIN_URL",)) or "").rstrip("/")
    api_key = get_secret(("JELLYFIN_API_KEY", "JELLYFIN_TOKEN"))
    if not base or not api_key:
        return (
            "ERROR: Jellyfin bridge not configured. Set `JELLYFIN_URL` and `JELLYFIN_API_KEY` "
            "in Colab Secrets or environment."
        )

    headers = {"X-Emby-Token": api_key, "Accept": "application/json"}
    act = (action or "status").strip().lower()
    clamped_limit = min(max(int(limit), 1), 40)

    try:
        if act == "status":
            r = requests.get(f"{base}/System/Info", headers=headers, timeout=15)
            r.raise_for_status()
            d = r.json()
            return (
                f"Jellyfin Server: {d.get('ServerName', 'Jellyfin')} v{d.get('Version', '?')} "
                f"(OS={d.get('OperatingSystem', '?')}, id={d.get('Id', '?')})"
            )

        if act == "sessions":
            r = requests.get(f"{base}/Sessions", headers=headers, timeout=15)
            r.raise_for_status()
            sessions = r.json()
            if not sessions:
                return "No active Jellyfin sessions."
            lines = []
            for s in sessions[:clamped_limit]:
                user = s.get("UserName") or "anon"
                client = s.get("Client") or "?"
                now_playing = (s.get("NowPlayingItem") or {}).get("Name")
                state = f"Playing: {now_playing}" if now_playing else "Idle"
                lines.append(f"- {user} ({client}): {state}")
            return "\n".join(lines)

        if act == "libraries":
            r = requests.get(f"{base}/Library/VirtualFolders", headers=headers, timeout=15)
            r.raise_for_status()
            libs = r.json()
            if not libs:
                return "No Jellyfin libraries found."
            return "\n".join(
                f"- {lib.get('Name')} ({lib.get('CollectionType', 'mixed')}): {lib.get('Locations', [])}"
                for lib in libs[:clamped_limit]
            )

        if act == "search":
            if not query.strip():
                return "ERROR: `query` is required for action='search'."
            r = requests.get(
                f"{base}/Items",
                headers=headers,
                params={"SearchTerm": query.strip(), "Recursive": "true", "Limit": clamped_limit},
                timeout=15,
            )
            r.raise_for_status()
            items = r.json().get("Items") or []
            if not items:
                return f"No Jellyfin items matched '{query}'."
            return _truncate(
                "\n".join(
                    f"- {it.get('Name')} [{it.get('Type')}, {it.get('ProductionYear', '?')}] (id={it.get('Id')})"
                    for it in items
                )
            )

        if act == "recent":
            r = requests.get(
                f"{base}/Items",
                headers=headers,
                params={
                    "Recursive": "true",
                    "SortBy": "DateCreated",
                    "SortOrder": "Descending",
                    "Limit": clamped_limit,
                },
                timeout=15,
            )
            r.raise_for_status()
            items = r.json().get("Items") or []
            if not items:
                return "No recent items returned by Jellyfin."
            return _truncate(
                "\n".join(
                    f"- {it.get('Name')} [{it.get('Type')}, {it.get('ProductionYear', '?')}]"
                    for it in items
                )
            )

        return f"ERROR: Unsupported Jellyfin action '{act}'. Use: status | sessions | libraries | search | recent."
    except Exception as exc:
        return f"ERROR querying Jellyfin ({act}): {exc}"

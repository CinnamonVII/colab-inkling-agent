"""MCP client hub loading `agent-stack/data/mcp.json` and bridging tools to the agent."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .memory import resolve_github_token

MAX_MCP_OUTPUT_CHARS = 8000


def _run_coro(coro: Any, timeout: float = 45.0) -> Any:
    """Execute an async coroutine safely even inside a running Jupyter/Gradio event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(asyncio.wait_for(coro, timeout=timeout))

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(lambda: asyncio.run(asyncio.wait_for(coro, timeout=timeout)))
        return future.result(timeout=timeout + 5.0)


def check_requirement(req: str) -> tuple[bool, str]:
    """Mirror agent-stack `requires` checks (`node`, `uv`, `path:...`, `command:...`)."""
    if req == "node":
        ok = bool(shutil.which("node") or shutil.which("npx"))
        return ok, "" if ok else "needs node/npx"
    if req == "uv":
        ok = bool(shutil.which("uv") or shutil.which("uvx"))
        return ok, "" if ok else "needs uv/uvx"
    if req.startswith("path:"):
        target = Path(os.path.expanduser(req.split(":", 1)[1]))
        ok = target.exists()
        return ok, "" if ok else f"missing path {target}"
    if req.startswith("command:"):
        cmd = req.split(":", 1)[1]
        ok = bool(shutil.which(cmd))
        return ok, "" if ok else f"missing command {cmd}"
    ok = bool(shutil.which(req))
    return ok, "" if ok else f"missing dependency {req}"


@dataclass
class McpServerEntry:
    name: str
    transport: str  # "remote" or "local"
    enabled: bool
    status: str  # "ready", "auth_needed", "unmet_requires", "disabled"
    reason: str = ""
    url: str = ""
    command: str = ""
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    auth: dict[str, Any] = field(default_factory=dict)
    note: str = ""
    tools_cache: list[dict[str, Any]] = field(default_factory=list)
    last_error: str = ""


class McpHub:
    """Loads MCP catalog from `agent-stack/data/mcp.json` and calls servers on demand."""

    def __init__(self) -> None:
        self.catalog_path: Path | None = None
        self.servers: dict[str, McpServerEntry] = {}
        self.catalog_hash: str = ""
        self.last_probe_ts: float = 0.0

    def load_catalog(self, mcp_json_path: Path | None) -> str:
        self.catalog_path = mcp_json_path
        self.servers = {}
        if mcp_json_path is None or not mcp_json_path.exists():
            return "No mcp.json found."

        raw = mcp_json_path.read_text(encoding="utf-8")
        data = json.loads(raw)
        for item in data.get("servers", []):
            name = item.get("name", "")
            if not name:
                continue
            enabled = bool(item.get("enabled", True))
            transport = item.get("type", "local")
            unmet_reasons: list[str] = []
            for req in item.get("requires", []):
                ok, why = check_requirement(req)
                if not ok:
                    unmet_reasons.append(why)

            auth = item.get("auth") or {}
            auth_env = auth.get("env")
            auth_missing = False
            if auth_env:
                token_val = os.environ.get(auth_env, "").strip()
                if not token_val and auth_env == "GITHUB_MCP_PAT":
                    token_val = resolve_github_token() or ""
                if not token_val:
                    auth_missing = True

            if not enabled:
                status = "disabled"
                reason = "disabled in mcp.json"
            elif unmet_reasons:
                status = "unmet_requires"
                reason = "; ".join(unmet_reasons)
            elif auth_missing:
                status = "auth_needed"
                reason = f"missing env/secret {auth_env}"
            else:
                status = "ready"
                reason = ""

            self.servers[name] = McpServerEntry(
                name=name,
                transport=transport,
                enabled=enabled,
                status=status,
                reason=reason,
                url=item.get("url", ""),
                command=item.get("command", ""),
                args=list(item.get("args") or []),
                env=dict(item.get("env") or {}),
                auth=dict(auth),
                note=item.get("note", ""),
            )
        return f"Loaded {len(self.servers)} MCP entries from {mcp_json_path}"

    def _resolve_headers(self, entry: McpServerEntry) -> dict[str, str]:
        headers: dict[str, str] = {}
        auth_env = entry.auth.get("env")
        if auth_env:
            token = os.environ.get(auth_env, "").strip()
            if not token and auth_env == "GITHUB_MCP_PAT":
                token = resolve_github_token() or ""
            if token:
                scheme = (entry.auth.get("scheme") or "bearer").strip()
                prefix = "Bearer" if scheme.lower() == "bearer" else scheme
                headers["Authorization"] = f"{prefix} {token}"
        return headers

    async def _with_session(self, entry: McpServerEntry, fn):
        from mcp import ClientSession

        if entry.transport == "remote":
            import httpx

            try:
                from mcp.client.streamable_http import streamable_http_client
            except ImportError:  # pragma: no cover - fallback for older mcp releases
                from mcp.client.streamable_http import streamablehttp_client as streamable_http_client

            headers = self._resolve_headers(entry)
            async with httpx.AsyncClient(headers=headers, timeout=30.0, follow_redirects=True) as http_client:
                try:
                    ctx = streamable_http_client(entry.url, http_client=http_client)
                except TypeError:
                    ctx = streamable_http_client(entry.url, headers=headers)
                async with ctx as streams:
                    read_stream, write_stream = streams[0], streams[1]
                    async with ClientSession(read_stream, write_stream) as session:
                        await session.initialize()
                        return await fn(session)

        from mcp import StdioServerParameters
        from mcp.client.stdio import stdio_client

        merged_env = os.environ.copy()
        for k, v in entry.env.items():
            merged_env[k] = os.path.expanduser(str(v))
        params = StdioServerParameters(
            command=os.path.expanduser(entry.command),
            args=entry.args,
            env=merged_env,
        )
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                return await fn(session)

    def discover_tools(self, server_name: str, timeout: float = 20.0) -> list[dict[str, Any]]:
        entry = self.servers.get(server_name)
        if entry is None:
            raise KeyError(f"Unknown MCP server '{server_name}'. Available: {sorted(self.servers)}")
        if entry.status != "ready":
            raise RuntimeError(f"MCP server '{server_name}' is not ready ({entry.status}: {entry.reason}).")

        async def _list(session):
            res = await session.list_tools()
            items = []
            for t in getattr(res, "tools", []):
                items.append(
                    {
                        "name": t.name,
                        "description": getattr(t, "description", "") or "",
                        "inputSchema": getattr(t, "inputSchema", None) or {},
                    }
                )
            return items

        try:
            tools = _run_coro(self._with_session(entry, _list), timeout=timeout)
            entry.tools_cache = tools
            entry.last_error = ""
            return tools
        except Exception as exc:
            entry.last_error = str(exc)
            raise

    def probe_no_auth_remote_servers(self, timeout: float = 8.0) -> None:
        """Best-effort discovery of unauthenticated remote MCP servers (e.g., context7)."""
        self.last_probe_ts = time.time()
        for entry in self.servers.values():
            if entry.transport == "remote" and entry.status == "ready" and not entry.auth:
                # Skip known interactive OAuth-only endpoints during silent boot probe
                if "oauth" in entry.note.lower():
                    continue
                try:
                    self.discover_tools(entry.name, timeout=timeout)
                except Exception:
                    pass

    def call_tool(self, server_name: str, tool_name: str, arguments: Any = None, timeout: float = 45.0) -> str:
        entry = self.servers.get(server_name)
        if entry is None:
            return f"ERROR: Unknown MCP server '{server_name}'. Available: {sorted(self.servers)}"
        if entry.status != "ready":
            return f"ERROR: MCP server '{server_name}' is {entry.status} ({entry.reason})."

        if isinstance(arguments, str):
            raw = arguments.strip()
            kwargs = json.loads(raw) if raw else {}
        elif isinstance(arguments, dict):
            kwargs = arguments
        elif arguments is None:
            kwargs = {}
        else:
            return f"ERROR: MCP arguments must be a JSON object or string, got {type(arguments).__name__}."

        async def _call(session):
            return await session.call_tool(tool_name, kwargs)

        try:
            res = _run_coro(self._with_session(entry, _call), timeout=timeout)
            entry.last_error = ""
        except Exception as exc:
            entry.last_error = str(exc)
            return f"ERROR calling MCP tool '{server_name}.{tool_name}': {exc}"

        parts: list[str] = []
        if getattr(res, "isError", False):
            parts.append("[MCP isError=True]")
        for block in getattr(res, "content", []) or []:
            text = getattr(block, "text", None)
            if text is not None:
                parts.append(str(text))
            elif hasattr(block, "model_dump"):
                parts.append(json.dumps(block.model_dump(), ensure_ascii=False))
            else:
                parts.append(str(block))

        structured = getattr(res, "structuredContent", None)
        if structured and not parts:
            parts.append(json.dumps(structured, indent=2, ensure_ascii=False))

        out = "\n".join(parts) if parts else "(MCP tool returned empty content)"
        if len(out) > MAX_MCP_OUTPUT_CHARS:
            out = out[:MAX_MCP_OUTPUT_CHARS] + f"\n... [truncated {len(out) - MAX_MCP_OUTPUT_CHARS} chars]"
        return out

    def load_index_context(self) -> str:
        if not self.servers:
            return ""
        ready_lines = []
        for name, entry in self.servers.items():
            if entry.status != "ready":
                continue
            cached_names = [t["name"] for t in entry.tools_cache]
            suffix = f" -> tools: {', '.join(cached_names)}" if cached_names else ""
            ready_lines.append(f"- {name} ({entry.transport}){suffix}")
        if not ready_lines:
            return ""
        return (
            "[AGENT-STACK MCP SERVERS READY (`mcp_list_tools` + `mcp_call`)]\n"
            + "\n".join(ready_lines)
        )


MCP_HUB = McpHub()


def tool_mcp_list_servers() -> str:
    """List all MCP servers synced from `agent-stack/data/mcp.json` and their Colab readiness."""
    if not MCP_HUB.servers:
        return "No MCP catalog loaded yet. Call `sync_agent_stack` first if agent-stack has not been synced."
    lines = []
    for name, entry in MCP_HUB.servers.items():
        status_str = entry.status if not entry.reason else f"{entry.status}: {entry.reason}"
        tools_str = f" | cached tools: {[t['name'] for t in entry.tools_cache]}" if entry.tools_cache else ""
        note_str = f" — {entry.note}" if entry.note else ""
        lines.append(f"- {name} [{entry.transport}] ({status_str}){tools_str}{note_str}")
    return "\n".join(lines)


def tool_mcp_list_tools(server: str) -> str:
    """Connect to an available MCP server from `agent-stack` and return its tools and JSON schemas."""
    try:
        tools = MCP_HUB.discover_tools(server)
    except Exception as exc:
        return f"ERROR discovering tools for '{server}': {exc}"
    if not tools:
        return f"Server '{server}' exposed 0 tools."
    formatted = []
    for t in tools:
        schema_str = json.dumps(t.get("inputSchema") or {}, ensure_ascii=False)
        formatted.append(f"- {t['name']}: {t['description']}\n  schema: {schema_str}")
    text = "\n".join(formatted)
    if len(text) > MAX_MCP_OUTPUT_CHARS:
        text = text[:MAX_MCP_OUTPUT_CHARS] + f"\n... [truncated {len(text) - MAX_MCP_OUTPUT_CHARS} chars]"
    return text


def tool_mcp_call(server: str, tool: str, arguments: Any = "{}") -> str:
    """Invoke a tool on any ready MCP server configured in `agent-stack`."""
    return MCP_HUB.call_tool(server_name=server, tool_name=tool, arguments=arguments)

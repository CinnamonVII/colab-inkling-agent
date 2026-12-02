"""Zero-dependency stdlib HTTP + SSE Custom Coding Workbench UI (replaces Gradio)."""

from __future__ import annotations

import json
import os
import queue
import re
import select
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

from .agent import DEFAULT_SYSTEM_PROMPT, ToolAgent
from .agent_stack import AGENT_STACK_CONFIG
from .feedback import get_visual_artifact
from .harness import CodingHarness
from .mcp_hub import MCP_HUB
from .tools import get_session_todos
from .world import get_world_readiness

_HTML_PATH = Path(__file__).with_name("web_ui.html")
_ACTIVE_WEB: dict[str, Any] = {"server": None, "thread": None, "tunnel": None, "cleanup": []}


def _list_skill_names() -> list[str]:
    skills_dir = AGENT_STACK_CONFIG.skills_dir
    if not skills_dir.exists():
        return []
    return sorted(
        p.name for p in skills_dir.iterdir() if p.is_dir() and (p / "SKILL.md").exists()
    )


def build_status_payload(harness: CodingHarness) -> dict[str, Any]:
    from .memory import list_sessions

    return {
        "tier": harness.agent.config.get("tier", "custom"),
        "model": harness.agent.model_name,
        "backend": harness.agent.config.get("backend", "openai"),
        "context_len": int(harness.agent.config.get("context_len", 32768)),
        "est_tokens": harness.estimated_context_tokens(),
        "mode": harness.mode,
        "session_id": harness.session_id,
        "saved_sessions": list_sessions()[:10],
        "workdir": str(harness.workdir),
        "history_len": len(harness.history),
        "edits_count": len(harness.edit_history),
        "todos": get_session_todos(),
        "last_stats": getattr(harness.agent, "last_stats", {}) or {},
        "agent_stack_sha": AGENT_STACK_CONFIG.last_remote_sha[:8],
        "skills": _list_skill_names(),
        "mcp_servers": [
            {"name": n, "status": e.status, "transport": e.transport}
            for n, e in MCP_HUB.servers.items()
        ],
        "default_temp": float(harness.agent.config.get("default_temp", 0.6)),
        "default_top_p": float(harness.agent.config.get("default_top_p", 1.0)),
        "world": get_world_readiness(),
    }


class _ReusableHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def handle_error(self, request: Any, client_address: Any) -> None:
        _, exc, _ = sys.exc_info()
        if isinstance(exc, (BrokenPipeError, ConnectionResetError)):
            return
        super().handle_error(request, client_address)


def create_web_server(
    agent: ToolAgent,
    harness: CodingHarness | None = None,
    host: str = "127.0.0.1",
    port: int = 7860,
    quiet: bool = True,
) -> ThreadingHTTPServer:
    """Create a threaded stdlib HTTP + SSE server backing the custom workbench UI."""
    active_harness = harness or CodingHarness(agent=agent, mode="auto")
    pending_approvals: dict[str, tuple[threading.Event, list[str]]] = {}
    approval_lock = threading.Lock()
    state_lock = threading.Lock()
    display_log: list[dict[str, Any]] = [
        {"role": m.get("role", "assistant"), "text": m.get("content", "")}
        for m in active_harness.history
    ]
    queued_followups: list[dict[str, Any]] = []
    live_state: dict[str, Any] = {
        "is_busy": False,
        "est_tokens": None,
        "live_tok_per_s": 0.0,
        "live_ttft_s": None,
        "live_completion_tokens": 0,
        "live_elapsed_s": 0.0,
        "pending_approval": None,
    }
    html_bytes = _HTML_PATH.read_bytes()
    # Warm world/secret cache on the caller thread so HTTP worker threads never block on Colab userdata IPC
    get_world_readiness()

    def _queued_summary() -> list[dict[str, str]]:
        return [{"id": q["id"], "preview": q["preview"]} for q in queued_followups]

    def _make_queue_item(req: dict[str, Any]) -> dict[str, Any]:
        msg = str(req.get("message", ""))
        imgs = req.get("images") or None
        preview = (msg.strip() or f"[Attached {len(imgs or [])} image(s)]").replace("\n", " ")[:120]
        return {"id": uuid.uuid4().hex[:8], "req": dict(req), "preview": preview}

    def _current_status() -> dict[str, Any]:
        payload = build_status_payload(active_harness)
        with state_lock:
            payload["messages"] = [dict(m) for m in display_log]
            payload["is_busy"] = bool(live_state["is_busy"])
            payload["live_tok_per_s"] = live_state["live_tok_per_s"]
            payload["live_ttft_s"] = live_state["live_ttft_s"]
            payload["live_completion_tokens"] = live_state["live_completion_tokens"]
            payload["live_elapsed_s"] = live_state["live_elapsed_s"]
            payload["pending_approval"] = live_state["pending_approval"]
            payload["queued_followups"] = _queued_summary()
            if live_state["is_busy"] and live_state["est_tokens"] is not None:
                payload["est_tokens"] = live_state["est_tokens"]
        return payload

    class WorkbenchHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            if not quiet:
                super().log_message(format, *args)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def _send_headers_common(self, status: int, content_type: str, content_len: int) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(content_len))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, HEAD, OPTIONS")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

        def _send_bytes(self, status: int, content_type: str, body: bytes, head_only: bool = False) -> None:
            try:
                self._send_headers_common(status, content_type, len(body))
                if not head_only and body:
                    self.wfile.write(body)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

        def _send_json(self, status: int, data: dict[str, Any], head_only: bool = False) -> None:
            self._send_bytes(
                status,
                "application/json; charset=utf-8",
                json.dumps(data, ensure_ascii=False).encode("utf-8"),
                head_only=head_only,
            )

        def do_OPTIONS(self) -> None:
            self._send_bytes(HTTPStatus.NO_CONTENT, "text/plain; charset=utf-8", b"", head_only=True)

        def do_HEAD(self) -> None:
            self._serve_get(head_only=True)

        def do_GET(self) -> None:
            self._serve_get(head_only=False)

        def _serve_get(self, head_only: bool = False) -> None:
            path = urlparse(self.path).path
            if path == "/" or path == "/index.html":
                self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", html_bytes, head_only=head_only)
            elif path == "/api/status":
                self._send_json(HTTPStatus.OK, _current_status(), head_only=head_only)
            elif path.startswith("/api/artifact/"):
                aid = path.split("/api/artifact/", 1)[1].strip("/")
                art = get_visual_artifact(aid)
                if art is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown artifact: {aid}"}, head_only=head_only)
                else:
                    self._send_bytes(HTTPStatus.OK, art["mime"], art["bytes"], head_only=head_only)
            elif path == "/favicon.ico":
                self._send_bytes(HTTPStatus.NO_CONTENT, "image/x-icon", b"", head_only=True)
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {path}"}, head_only=head_only)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            try:
                req = self._read_json()
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
                return

            if path == "/api/command":
                cmd = str(req.get("command", ""))
                should_exit, output = active_harness.handle_command(cmd)
                cmd_name = cmd.strip().split(maxsplit=1)[0].lower() if cmd.strip() else ""
                with state_lock:
                    if cmd_name == "/clear":
                        display_log.clear()
                    elif cmd_name == "/resume":
                        display_log[:] = [
                            {"role": m.get("role", "assistant"), "text": m.get("content", "")}
                            for m in active_harness.history
                        ]
                        display_log.append({"role": "harness", "text": output})
                    else:
                        display_log.append({"role": "user", "text": cmd})
                        display_log.append({"role": "harness", "text": output})
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "exit": should_exit,
                        "output": output,
                        "status": _current_status(),
                    },
                )
                return

            if path == "/api/approve":
                req_id = str(req.get("id", ""))
                decision = str(req.get("decision", "n")).strip().lower() or "n"
                with approval_lock:
                    pair = pending_approvals.get(req_id)
                if pair is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Approval expired."})
                    return
                ev, box = pair
                box.append(decision)
                ev.set()
                self._send_json(HTTPStatus.OK, {"ok": True})
                return

            if path == "/api/queue":
                item = _make_queue_item(req)
                with state_lock:
                    queued_followups.append(item)
                    q_summary = _queued_summary()
                self._send_json(HTTPStatus.OK, {"ok": True, "id": item["id"], "queued": q_summary})
                return

            if path == "/api/queue/cancel":
                qid = str(req.get("id", "")).strip()
                with state_lock:
                    if qid:
                        queued_followups[:] = [q for q in queued_followups if q["id"] != qid]
                    else:
                        queued_followups.clear()
                    q_summary = _queued_summary()
                self._send_json(HTTPStatus.OK, {"ok": True, "queued": q_summary})
                return

            if path == "/api/chat":
                self._handle_chat_sse(req)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {path}"})

        def _handle_chat_sse(self, req: dict[str, Any]) -> None:
            with state_lock:
                if live_state["is_busy"]:
                    item = _make_queue_item(req)
                    queued_followups.append(item)
                    q_summary = _queued_summary()
                    already_busy = True
                else:
                    live_state["is_busy"] = True
                    q_summary = []
                    already_busy = False

            if already_busy:
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Accel-Buffering", "no")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Transfer-Encoding", "chunked")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                frame = f"data: {json.dumps({'type': 'queued', 'queued': q_summary}, ensure_ascii=False)}\n\n".encode("utf-8")
                try:
                    self.wfile.write(f"{len(frame):x}\r\n".encode("ascii") + frame + b"\r\n0\r\n\r\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                return

            out_q: queue.Queue[dict[str, Any] | None] = queue.Queue()
            followup_hint = (
                "[QUEUED FOLLOW-UP]\n"
                "The user submitted this follow-up while you were finishing the previous turn. "
                "Address this follow-up clearly first, then continue and resume any unfinished task or in-progress checklist items from before."
            )

            def _web_approval(fn_name: str, raw_args: str) -> str:
                req_id = uuid.uuid4().hex[:10]
                ev = threading.Event()
                box: list[str] = []
                approval_payload = {
                    "type": "approval",
                    "id": req_id,
                    "tool": fn_name,
                    "args": raw_args[:400],
                }
                with approval_lock:
                    pending_approvals[req_id] = (ev, box)
                with state_lock:
                    live_state["pending_approval"] = approval_payload
                out_q.put(approval_payload)
                try:
                    if ev.wait(timeout=120):
                        return box[0] if box else "n"
                    return "n"
                finally:
                    with approval_lock:
                        pending_approvals.pop(req_id, None)
                    with state_lock:
                        live_state["pending_approval"] = None

            def _run_single_turn(turn_req: dict[str, Any], is_followup: bool) -> None:
                user_msg = str(turn_req.get("message", ""))
                images_in = turn_req.get("images") or None
                is_compact_cmd = user_msg.strip().lower().startswith("/compact")
                user_display = user_msg + (f"\n[Attached {len(images_in)} image(s)]" if images_in else "")
                ctx_len = int(active_harness.agent.config.get("context_len", 32768))
                extra_user_toks = 0 if is_compact_cmd else (len(user_msg) // 4)
                base_tokens = active_harness.estimated_context_tokens() + extra_user_toks
                compacted_rechecked = False
                t_stream = time.perf_counter()
                first_chunk_t: float | None = None
                if hasattr(active_harness.agent, "last_stats") and isinstance(active_harness.agent.last_stats, dict):
                    active_harness.agent.last_stats.clear()

                with state_lock:
                    display_log.append({"role": "user", "text": user_display})
                    assistant_entry: dict[str, Any] = {"role": "assistant", "text": ""}
                    display_log.append(assistant_entry)
                    live_state["is_busy"] = True
                    live_state["est_tokens"] = base_tokens
                    live_state["live_tok_per_s"] = 0.0
                    live_state["live_ttft_s"] = None
                    live_state["live_completion_tokens"] = 0
                    live_state["live_elapsed_s"] = 0.0
                    q_now = _queued_summary()

                if is_followup:
                    out_q.put({"type": "next_turn", "role": "user", "text": user_display, "queued": q_now})

                try:
                    for text in active_harness.stream_turn(
                        user_input=user_msg,
                        system_prompt=str(turn_req.get("system_prompt") or DEFAULT_SYSTEM_PROMPT),
                        tools_enabled=bool(turn_req.get("tools_enabled", True)),
                        max_tokens=int(turn_req.get("max_tokens", 8192)),
                        temperature=turn_req.get("temperature"),
                        top_p=turn_req.get("top_p"),
                        show_thinking=bool(turn_req.get("show_thinking", True)),
                        max_tool_steps=int(turn_req.get("max_tool_steps", 16)),
                        images=images_in,
                        extra_system_context=followup_hint if is_followup else "",
                    ):
                        now = time.perf_counter()
                        if first_chunk_t is None and text:
                            first_chunk_t = now
                        if not compacted_rechecked and (
                            "[/Compacted Summary]" in text or text.startswith("[Auto-Compact:")
                        ):
                            base_tokens = active_harness.estimated_context_tokens() + extra_user_toks
                            compacted_rechecked = True

                        agent_stats = getattr(active_harness.agent, "last_stats", None) or {}
                        fallback_toks = len(text) // 4
                        toks_now = int(agent_stats.get("completion_tokens") or fallback_toks)
                        est_now = base_tokens if (is_compact_cmd and compacted_rechecked) else (base_tokens + fallback_toks)
                        if "ttft_s" in agent_stats:
                            ttft_now = round(float(agent_stats["ttft_s"]), 2)
                        elif first_chunk_t is not None:
                            ttft_now = round(first_chunk_t - t_stream, 2)
                        else:
                            ttft_now = round(now - t_stream, 2)
                        if "tok_per_s" in agent_stats:
                            tps_now = float(agent_stats["tok_per_s"])
                        else:
                            gen_win = max(0.05, now - (first_chunk_t or t_stream))
                            tps_now = round(fallback_toks / gen_win, 1) if fallback_toks > 0 else 0.0
                        elapsed_now = round(float(agent_stats.get("elapsed_s") or (now - t_stream)), 2)

                        with state_lock:
                            assistant_entry["text"] = text
                            live_state["est_tokens"] = est_now
                            live_state["live_tok_per_s"] = tps_now
                            live_state["live_ttft_s"] = ttft_now
                            live_state["live_completion_tokens"] = toks_now
                            live_state["live_elapsed_s"] = elapsed_now
                        out_q.put(
                            {
                                "type": "chunk",
                                "text": text,
                                "est_tokens": est_now,
                                "context_len": ctx_len,
                                "live_tok_per_s": tps_now,
                                "live_ttft_s": ttft_now,
                                "completion_tokens": toks_now,
                                "elapsed_s": elapsed_now,
                            }
                        )
                    final_stats = dict(getattr(active_harness.agent, "last_stats", None) or {})
                    if not final_stats:
                        final_stats = {
                            "elapsed_s": round(time.perf_counter() - t_stream, 3),
                            "ttft_s": round((first_chunk_t - t_stream) if first_chunk_t else (time.perf_counter() - t_stream), 3),
                            "completion_tokens": int(live_state["live_completion_tokens"]),
                            "tok_per_s": float(live_state["live_tok_per_s"]),
                        }
                    with state_lock:
                        assistant_entry["stats"] = final_stats
                    out_q.put({"type": "done", "stats": final_stats})
                except Exception as exc:
                    err_txt = f"ERROR: {exc}"
                    with state_lock:
                        assistant_entry["text"] = err_txt
                    out_q.put({"type": "error", "error": str(exc)})

            def _worker() -> None:
                orig_cb = active_harness.approval_cb
                active_harness.approval_cb = _web_approval
                try:
                    current_req = req
                    is_followup = False
                    while True:
                        _run_single_turn(current_req, is_followup=is_followup)
                        with state_lock:
                            if not queued_followups:
                                break
                            next_item = queued_followups.pop(0)
                        current_req = next_item["req"]
                        is_followup = True
                finally:
                    active_harness.approval_cb = orig_cb
                    with state_lock:
                        live_state["is_busy"] = False
                        live_state["est_tokens"] = None
                        live_state["live_ttft_s"] = None
                        live_state["live_completion_tokens"] = 0
                        live_state["live_elapsed_s"] = 0.0
                        live_state["pending_approval"] = None
                    out_q.put(None)

            threading.Thread(target=_worker, daemon=True).start()

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            def _write_chunk(raw: bytes) -> None:
                if not raw:
                    return
                self.wfile.write(f"{len(raw):x}\r\n".encode("ascii") + raw + b"\r\n")
                self.wfile.flush()

            try:
                _write_chunk(b": connected\n\n")
                while True:
                    try:
                        item = out_q.get(timeout=15.0)
                    except queue.Empty:
                        _write_chunk(b": keepalive\n\n")
                        continue
                    if item is None:
                        break
                    frame = f"data: {json.dumps(item, ensure_ascii=False)}\n\n".encode("utf-8")
                    _write_chunk(frame)
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

    server = _ReusableHTTPServer((host, port), WorkbenchHandler)
    return server


def _find_free_port(preferred: int = 7860) -> int:
    for port in range(preferred, preferred + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return preferred


def _start_cloudflared_tunnel(port: int, timeout_s: float = 25.0) -> tuple[subprocess.Popen | None, str | None]:
    """Start a public HTTPS quick tunnel via cloudflared (--protocol http2 for Colab reliability)."""
    bin_path = shutil.which("cloudflared") or str(Path.home() / ".local" / "bin" / "cloudflared")
    if not Path(bin_path).exists():
        try:
            Path(bin_path).parent.mkdir(parents=True, exist_ok=True)
            url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
            print("Installing cloudflared for public HTTPS access...")
            subprocess.run(["curl", "-fsSL", url, "-o", bin_path], check=True, timeout=45)
            os.chmod(bin_path, 0o755)
        except Exception as exc:
            print(f"Warning: could not download cloudflared ({exc}).")
            return None, None

    proc = subprocess.Popen(
        [
            bin_path,
            "tunnel",
            "--protocol",
            "http2",
            "--url",
            f"http://127.0.0.1:{port}",
            "--no-autoupdate",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    found_url: list[str] = []
    found_ev = threading.Event()
    recent_lines: list[str] = []
    url_re = re.compile(r"https://[a-zA-Z0-9.-]+\.trycloudflare\.com")

    def _reader() -> None:
        try:
            if not proc.stdout:
                return
            for line in proc.stdout:
                clean = line.rstrip()
                if len(recent_lines) < 40:
                    recent_lines.append(clean)
                if not found_ev.is_set():
                    m = url_re.search(clean)
                    if m:
                        found_url.append(m.group(0))
                        found_ev.set()
        finally:
            found_ev.set()

    threading.Thread(target=_reader, daemon=True).start()
    found_ev.wait(timeout=timeout_s)
    if found_url:
        return proc, found_url[0]
    if recent_lines:
        print("Cloudflared tunnel did not return URL. Last output:\n" + "\n".join(recent_lines[-8:]))
    if proc.poll() is None:
        proc.terminate()
    return None, None


def _verify_url_reachable(base_url: str, timeout_s: float = 12.0, initial_delay_s: float = 0.0) -> bool:
    """Poll `{base_url}/api/status` until HTTP 200 JSON to confirm DNS + reverse proxy routing."""
    if initial_delay_s > 0:
        time.sleep(initial_delay_s)
    deadline = time.perf_counter() + timeout_s
    target = f"{base_url.rstrip('/')}/api/status"
    while time.perf_counter() < deadline:
        try:
            resp = requests.get(target, timeout=6)
            ctype = resp.headers.get("Content-Type", "").lower()
            if resp.status_code == 200 and "html" not in ctype:
                return True
        except Exception:
            pass
        time.sleep(1.0)
    return False


def _extract_localhost_run_url(line: str) -> str | None:
    """Extract the assigned tunnel URL from localhost.run output, ignoring banner/docs URLs."""
    lower = line.lower()
    if "admin.localhost.run" in lower or "localhost.run/docs" in lower:
        return None
    m = re.search(r"https://[a-zA-Z0-9.-]+\.lhr\.life\b", line)
    if m:
        return m.group(0)
    m = re.search(r"https://(?!admin\.|www\.)[a-zA-Z0-9-]+\.localhost\.run\b", line)
    if m and "tunneled" in lower:
        return m.group(0)
    return None


def _start_localhost_run_tunnel(port: int, timeout_s: float = 18.0) -> tuple[subprocess.Popen | None, str | None]:
    """Fallback zero-signup SSH HTTP tunnel via nokey@localhost.run."""
    if not shutil.which("ssh"):
        return None, None
    proc = subprocess.Popen(
        [
            "ssh",
            "-T",
            "-n",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "UserKnownHostsFile=/dev/null",
            "-o",
            "ServerAliveInterval=30",
            "-R",
            f"80:127.0.0.1:{port}",
            "nokey@localhost.run",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    found: list[str] = []
    recent_lines: list[str] = []
    ev = threading.Event()

    def _reader() -> None:
        try:
            if not proc.stdout:
                return
            for line in proc.stdout:
                clean = line.rstrip()
                if clean and len(recent_lines) < 40 and not clean.startswith("   "):
                    recent_lines.append(clean)
                if not ev.is_set():
                    url = _extract_localhost_run_url(clean)
                    if url:
                        found.append(url)
                        ev.set()
        finally:
            ev.set()

    threading.Thread(target=_reader, daemon=True).start()
    ev.wait(timeout=timeout_s)
    if found and _verify_url_reachable(found[0], timeout_s=10.0, initial_delay_s=0.5):
        return proc, found[0]
    if recent_lines and not found:
        print("localhost.run tunnel did not return URL. Last output:\n" + "\n".join(recent_lines[-6:]))
    if proc.poll() is None:
        proc.terminate()
    return None, None


def _start_pinggy_tunnel(port: int, timeout_s: float = 18.0) -> tuple[subprocess.Popen | None, str | None]:
    """Fallback zero-signup SSH HTTP tunnel over port 443 via free@a.pinggy.io."""
    if not shutil.which("ssh") or not shutil.which("ssh-keygen"):
        return None, None
    try:
        import pty
    except ImportError:
        return None, None

    key_dir = tempfile.mkdtemp(prefix="inkling_pinggy_")
    key_path = Path(key_dir) / "id_ed25519"
    try:
        subprocess.run(
            ["ssh-keygen", "-t", "ed25519", "-N", "", "-f", str(key_path), "-q"],
            check=True,
            timeout=10,
        )
        master, slave = pty.openpty()
    except Exception:
        shutil.rmtree(key_dir, ignore_errors=True)
        return None, None

    try:
        proc = subprocess.Popen(
            [
                "ssh",
                "-T",
                "-p",
                "443",
                "-i",
                str(key_path),
                "-o",
                "ConnectTimeout=10",
                "-o",
                "StrictHostKeyChecking=no",
                "-o",
                "UserKnownHostsFile=/dev/null",
                "-o",
                "ServerAliveInterval=30",
                "-R",
                f"0:127.0.0.1:{port}",
                "free@a.pinggy.io",
            ],
            stdin=slave,
            stdout=slave,
            stderr=slave,
            close_fds=True,
        )
    except Exception:
        os.close(slave)
        os.close(master)
        shutil.rmtree(key_dir, ignore_errors=True)
        return None, None
    os.close(slave)

    found: list[str] = []
    ev = threading.Event()
    url_re = re.compile(r"https://[a-zA-Z0-9.-]+\.(?:run\.pinggy-free\.link|free\.pinggy\.net|a\.free\.pinggy\.link)\b")

    def _cleanup() -> None:
        try:
            os.close(master)
        except OSError:
            pass
        shutil.rmtree(key_dir, ignore_errors=True)

    def _reader() -> None:
        buf = ""
        sent_pw = False
        try:
            while True:
                r, _, _ = select.select([master], [], [], 0.5)
                if not r:
                    if proc.poll() is not None:
                        break
                    continue
                try:
                    chunk = os.read(master, 4096)
                except OSError:
                    break
                if not chunk:
                    break
                text = chunk.decode("utf-8", errors="replace")
                buf = (buf + text)[-4096:]
                if not sent_pw and "password:" in buf.lower():
                    sent_pw = True
                    try:
                        os.write(master, b"\n")
                    except OSError:
                        pass
                if not ev.is_set():
                    m = url_re.search(buf)
                    if m:
                        found.append(m.group(0))
                        ev.set()
        finally:
            ev.set()

    threading.Thread(target=_reader, daemon=True).start()
    ev.wait(timeout=timeout_s)
    if found and _verify_url_reachable(found[0], timeout_s=10.0, initial_delay_s=0.5):
        _ACTIVE_WEB["cleanup"].append(_cleanup)
        return proc, found[0]
    if proc.poll() is None:
        proc.terminate()
    _cleanup()
    return None, None


def _start_public_tunnel(port: int) -> tuple[subprocess.Popen | None, str | None]:
    """Start and verify a public HTTPS tunnel (cloudflared http2 -> localhost.run -> pinggy:443)."""
    tun_proc, url = _start_cloudflared_tunnel(port)
    if url:
        if _verify_url_reachable(url, timeout_s=25.0, initial_delay_s=2.0):
            return tun_proc, url
        print(f"Cloudflare URL {url} failed health check; trying fallback tunnel...")
        if tun_proc is not None and tun_proc.poll() is None:
            tun_proc.terminate()
    tun_proc, url = _start_localhost_run_tunnel(port)
    if url:
        return tun_proc, url
    return _start_pinggy_tunnel(port)


def stop_ui() -> None:
    """Stop active custom web server and optional tunnel."""
    srv = _ACTIVE_WEB.get("server")
    if srv is not None:
        srv.shutdown()
        srv.server_close()
        _ACTIVE_WEB["server"] = None
    tun = _ACTIVE_WEB.get("tunnel")
    if tun is not None and tun.poll() is None:
        tun.terminate()
        _ACTIVE_WEB["tunnel"] = None
    for fn in list(_ACTIVE_WEB.get("cleanup") or []):
        try:
            fn()
        except Exception:
            pass
    _ACTIVE_WEB["cleanup"] = []


def launch_ui(
    agent: ToolAgent,
    harness: CodingHarness | None = None,
    share: bool = True,
    debug: bool = False,
    port: int = 7860,
    block: bool = True,
) -> dict[str, Any]:
    """Launch the custom Fast/SSE Web Workbench UI and expose it on Colab or localhost."""
    stop_ui()
    listen_port = _find_free_port(port)
    in_colab = "google.colab" in sys.modules
    bind_host = "0.0.0.0" if in_colab else "127.0.0.1"
    server = create_web_server(agent=agent, harness=harness, host=bind_host, port=listen_port, quiet=not debug)
    listen_port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    _ACTIVE_WEB["server"] = server
    _ACTIVE_WEB["thread"] = thread

    local_url = f"http://127.0.0.1:{listen_port}"
    colab_proxy_url = None
    public_url = None

    if in_colab:
        try:
            from google.colab import output  # type: ignore

            try:
                colab_proxy_url = output.eval_js(f"google.colab.kernel.proxyPort({listen_port}, {{'cache': false}})")
            except Exception:
                colab_proxy_url = output.eval_js(f"google.colab.kernel.proxyPort({listen_port})")
        except Exception:
            colab_proxy_url = None

    if share:
        tun_proc, public_url = _start_public_tunnel(listen_port)
        _ACTIVE_WEB["tunnel"] = tun_proc

    if public_url:
        print(f"\nOpen Workbench (Public HTTPS): {public_url}")
    if colab_proxy_url:
        print(f"Open Workbench (Colab Proxy) : {colab_proxy_url}")
    if not public_url and not colab_proxy_url:
        print("\nWarning: public tunnel unreachable; only local loopback URL is active.")
    print(f"Local Server                 : {local_url}")
    api_url = (agent.config or {}).get("api_base_url")
    if api_url:
        print(f"Model API (local)            : {api_url}")

    if in_colab:
        try:
            from IPython.display import HTML, display

            links: list[str] = []
            if public_url:
                links.append(
                    f'<a href="{public_url}" target="_blank" rel="noopener noreferrer">Public HTTPS ({public_url})</a>'
                )
            if colab_proxy_url:
                links.append(
                    f'<a href="{colab_proxy_url}" target="_blank" rel="noopener noreferrer">Colab Proxy</a>'
                )
            if not links:
                links.append(f'<a href="{local_url}" target="_blank" rel="noopener noreferrer">{local_url}</a>')
            display(HTML("<p><strong>Inkling Workbench Ready:</strong> " + " | ".join(links) + "</p>"))
        except Exception:
            pass

    if block:
        print("Workbench running. Interrupt the Colab cell (Stop) to shut down.")
        try:
            while thread.is_alive():
                time.sleep(1.0)
        except KeyboardInterrupt:
            stop_ui()

    return {
        "port": listen_port,
        "local_url": local_url,
        "colab_proxy_url": colab_proxy_url,
        "public_url": public_url,
    }

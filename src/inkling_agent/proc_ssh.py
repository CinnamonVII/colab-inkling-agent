"""Background daemon process manager and OpenSSH remote execution/transfer tools."""

from __future__ import annotations

import atexit
import json
import os
import shlex
import stat
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .memory import resolve_github_token

MAX_BG_LOG_CHARS = 8000
MAX_SSH_OUTPUT_CHARS = 8000


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated {len(text) - limit} chars]"


@dataclass
class BackgroundTask:
    task_id: str
    command: str
    log_path: Path
    proc: subprocess.Popen
    started_at: float = field(default_factory=time.time)


class BackgroundProcessManager:
    """Manages non-blocking background shell processes (servers, builds, watchers)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tasks: dict[str, BackgroundTask] = {}
        self._counter = 0
        self._log_dir = Path(tempfile.gettempdir()) / "inkling_bg_logs"
        self._log_dir.mkdir(parents=True, exist_ok=True)
        atexit.register(self.stop_all)

    def start(self, command: str, name: str = "", cwd: str | None = None) -> str:
        with self._lock:
            self._counter += 1
            safe_suffix = "".join(c for c in (name or "") if c.isalnum() or c in "-_")[:24]
            task_id = f"bg_{self._counter}" + (f"_{safe_suffix}" if safe_suffix else "")
            log_path = self._log_dir / f"{task_id}.log"
            log_fh = open(log_path, "w", encoding="utf-8")
            proc = subprocess.Popen(
                command,
                shell=True,
                cwd=cwd,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            log_fh.close()
            self._tasks[task_id] = BackgroundTask(
                task_id=task_id,
                command=command,
                log_path=log_path,
                proc=proc,
            )
        time.sleep(0.15)
        state = "running" if proc.poll() is None else f"exited({proc.returncode})"
        return f"OK: Started `{task_id}` (pid={proc.pid}, status={state}, log={log_path})"

    def logs(self, task_id: str, tail_lines: int = 80) -> str:
        task = self._tasks.get(task_id)
        if task is None:
            return f"ERROR: Unknown background task '{task_id}'. Active: {sorted(self._tasks)}"
        if not task.log_path.exists():
            return f"{task_id}: log file missing."
        lines = task.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        n = max(1, min(int(tail_lines), 500))
        snippet = "\n".join(lines[-n:]) if lines else "(no output yet)"
        state = "running" if task.proc.poll() is None else f"exited({task.proc.returncode})"
        return _truncate(f"[{task_id} | pid={task.proc.pid} | {state}]\n{snippet}", MAX_BG_LOG_CHARS)

    def status(self, task_id: str = "") -> str:
        if task_id:
            return self.logs(task_id, tail_lines=25)
        if not self._tasks:
            return "No background tasks started in this session."
        rows = []
        for tid, task in self._tasks.items():
            code = task.proc.poll()
            state = "running" if code is None else f"exited({code})"
            elapsed = time.time() - task.started_at
            rows.append(f"- {tid} [{state}, {elapsed:.0f}s, pid={task.proc.pid}]: {task.command}")
        return "\n".join(rows)

    def stop(self, task_id: str) -> str:
        task = self._tasks.get(task_id)
        if task is None:
            return f"ERROR: Unknown background task '{task_id}'. Active: {sorted(self._tasks)}"
        if task.proc.poll() is not None:
            return f"`{task_id}` already exited with code {task.proc.returncode}."
        try:
            pgid = os.getpgid(task.proc.pid)
            os.killpg(pgid, 15)
            for _ in range(20):
                if task.proc.poll() is not None:
                    break
                time.sleep(0.1)
            if task.proc.poll() is None:
                os.killpg(pgid, 9)
        except Exception:
            task.proc.kill()
        return f"OK: Stopped `{task_id}` (code={task.proc.poll()})."

    def stop_all(self) -> None:
        for tid, task in list(self._tasks.items()):
            if task.proc.poll() is None:
                try:
                    self.stop(tid)
                except Exception:
                    pass


BG_MANAGER = BackgroundProcessManager()


def tool_bg_start(command: str, name: str = "", cwd: str = "") -> str:
    """Start a non-blocking background shell process (dev server, build, watcher) and return task_id."""
    try:
        return BG_MANAGER.start(command=command, name=name, cwd=cwd or None)
    except Exception as exc:
        return f"ERROR starting background task: {exc}"


def tool_bg_status(task_id: str = "") -> str:
    """Check running/exited status (and recent logs if task_id provided) for background tasks."""
    return BG_MANAGER.status(task_id=task_id)


def tool_bg_logs(task_id: str, tail_lines: int = 80) -> str:
    """Read the last `tail_lines` from a background task's combined stdout/stderr log."""
    return BG_MANAGER.logs(task_id=task_id, tail_lines=tail_lines)


def tool_bg_stop(task_id: str) -> str:
    """Terminate a running background task cleanly."""
    return BG_MANAGER.stop(task_id=task_id)


# --------------------------------------------------------------------------
# OpenSSH remote client tools
# --------------------------------------------------------------------------
def _get_secret(keys: tuple[str, ...]) -> str | None:
    for k in keys:
        val = os.environ.get(k, "").strip()
        if val:
            return val
    try:
        from google.colab import userdata  # type: ignore

        for k in keys:
            try:
                val = (userdata.get(k) or "").strip()
                if val:
                    return val
            except Exception:
                continue
    except Exception:
        pass
    # Keep symmetry with memory.py secret resolution if user only uses custom tokens
    _ = resolve_github_token
    return None


def _parse_ssh_config_hosts() -> list[str]:
    cfg_path = Path.home() / ".ssh" / "config"
    if not cfg_path.exists():
        return []
    hosts = []
    for line in cfg_path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.lower().startswith("host "):
            for token in s.split()[1:]:
                if "*" not in token and "?" not in token:
                    hosts.append(token)
    return hosts


def _resolve_host_spec(host: str, user: str = "", port: int = 22) -> dict[str, Any]:
    raw_json = _get_secret(("SSH_HOSTS_JSON", "SSH_HOSTS"))
    if raw_json:
        try:
            mapping = json.loads(raw_json)
            if isinstance(mapping, dict) and host in mapping:
                spec = mapping[host]
                if isinstance(spec, str):
                    return {
                        "target": spec,
                        "port": int(port),
                        "key_path": "",
                        "proxy_command": "",
                        "jump_host": "",
                        "projects": {},
                        "notes": "",
                    }
                if isinstance(spec, dict):
                    target = spec.get("host") or spec.get("hostname") or host
                    u = user or spec.get("user", "")
                    p = int(spec.get("port", port))
                    full = f"{u}@{target}" if u and "@" not in target else target
                    return {
                        "target": full,
                        "port": p,
                        "key_path": str(spec.get("key_path", "")),
                        "proxy_command": str(spec.get("proxy_command", "") or spec.get("proxy", "")),
                        "jump_host": str(spec.get("jump_host", "") or spec.get("proxy_jump", "")),
                        "projects": spec.get("projects") if isinstance(spec.get("projects"), dict) else {},
                        "notes": str(spec.get("notes", "")),
                    }
        except Exception:
            pass
    full = f"{user}@{host}" if user and "@" not in host else host
    return {
        "target": full,
        "port": int(port),
        "key_path": "",
        "proxy_command": "",
        "jump_host": "",
        "projects": {},
        "notes": "",
    }


def _resolve_host_alias(host: str, user: str = "", port: int = 22) -> tuple[str, int, str]:
    spec = _resolve_host_spec(host, user=user, port=port)
    return spec["target"], spec["port"], spec["key_path"]


def list_configured_ssh_aliases() -> list[str]:
    aliases: list[str] = []
    raw_json = _get_secret(("SSH_HOSTS_JSON", "SSH_HOSTS"))
    if raw_json:
        try:
            mapping = json.loads(raw_json)
            if isinstance(mapping, dict):
                aliases.extend(str(k) for k in mapping.keys())
        except Exception:
            pass
    for alias in _parse_ssh_config_hosts():
        if alias not in aliases:
            aliases.append(alias)
    return aliases


def _with_ephemeral_ssh_key():
    class _Ctx:
        def __init__(self) -> None:
            self.key_file: Path | None = None
            self.known_hosts_file: Path | None = None

        def __enter__(self):
            key_text = _get_secret(("SSH_PRIVATE_KEY", "SSH_KEY"))
            if key_text:
                normalized = key_text.replace("\\n", "\n").rstrip() + "\n"
                fd, raw = tempfile.mkstemp(prefix="inkling_ssh_", suffix=".key")
                self.key_file = Path(raw)
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(normalized)
                os.chmod(self.key_file, stat.S_IRUSR | stat.S_IWUSR)

            kh_text = _get_secret(("SSH_KNOWN_HOSTS",))
            if kh_text:
                fd2, raw2 = tempfile.mkstemp(prefix="inkling_kh_", suffix=".txt")
                self.known_hosts_file = Path(raw2)
                with os.fdopen(fd2, "w", encoding="utf-8") as fh:
                    fh.write(kh_text.rstrip() + "\n")
                os.chmod(self.known_hosts_file, stat.S_IRUSR | stat.S_IWUSR)
            return self

        def __exit__(self, *_args):
            for p in (self.key_file, self.known_hosts_file):
                if p is not None and p.exists():
                    try:
                        p.unlink()
                    except OSError:
                        pass

    return _Ctx()


def tool_ssh_hosts() -> str:
    """List SSH host aliases configured in SSH_HOSTS_JSON or ~/.ssh/config and key readiness."""
    rows: list[str] = []
    raw_json = _get_secret(("SSH_HOSTS_JSON", "SSH_HOSTS"))
    if raw_json:
        try:
            mapping = json.loads(raw_json)
            if isinstance(mapping, dict):
                for alias, spec in mapping.items():
                    if isinstance(spec, str):
                        rows.append(f"- {alias} (secret SSH_HOSTS_JSON): {spec}")
                    elif isinstance(spec, dict):
                        desc = f"{spec.get('user', '')}@{spec.get('host', spec.get('hostname', ''))}:{spec.get('port', 22)}"
                        extras: list[str] = []
                        if spec.get("proxy_command") or spec.get("proxy"):
                            extras.append("via ProxyCommand")
                        if spec.get("jump_host") or spec.get("proxy_jump"):
                            extras.append(f"via -J {spec.get('jump_host') or spec.get('proxy_jump')}")
                        if spec.get("notes"):
                            extras.append(str(spec["notes"]))
                        if isinstance(spec.get("projects"), dict) and spec["projects"]:
                            proj_str = ", ".join(f"{k}={v}" for k, v in spec["projects"].items())
                            extras.append(f"projects: {proj_str}")
                        suffix = f" ({'; '.join(extras)})" if extras else ""
                        rows.append(f"- {alias} (secret SSH_HOSTS_JSON): {desc}{suffix}")
        except Exception as exc:
            rows.append(f"- ERROR parsing SSH_HOSTS_JSON: {exc}")

    for alias in _parse_ssh_config_hosts():
        rows.append(f"- {alias} (~/.ssh/config)")

    has_secret_key = bool(_get_secret(("SSH_PRIVATE_KEY", "SSH_KEY")))
    default_keys = [p.name for p in (Path.home() / ".ssh").glob("id_*") if not p.name.endswith(".pub")] if (Path.home() / ".ssh").exists() else []
    auth_info = f"secret_key={'set' if has_secret_key else 'unset'}, local_keys={default_keys}"
    if not rows:
        return (
            f"No preconfigured SSH host aliases ({auth_info}). "
            "You can still pass `user@hostname` directly to `ssh_exec`, or configure `SSH_PRIVATE_KEY` + `SSH_HOSTS_JSON` in Colab Secrets."
        )
    return f"SSH Auth: {auth_info}\nHosts:\n" + "\n".join(rows)


def _append_ssh_transport_opts(cmd: list[str], spec: dict[str, Any], ctx: Any) -> None:
    if ctx.known_hosts_file is not None:
        cmd.extend(["-o", f"UserKnownHostsFile={ctx.known_hosts_file}"])
    if spec.get("proxy_command"):
        cmd.extend(["-o", f"ProxyCommand={spec['proxy_command']}"])
    if spec.get("jump_host"):
        cmd.extend(["-J", spec["jump_host"]])
    if spec.get("key_path"):
        cmd.extend(["-i", os.path.expanduser(spec["key_path"])])
    elif ctx.key_file is not None:
        cmd.extend(["-i", str(ctx.key_file)])


def tool_ssh_exec(
    host: str,
    command: str,
    port: int = 22,
    user: str = "",
    timeout: int = 60,
    accept_new_host_key: bool = True,
) -> str:
    """Run a non-interactive shell command on a remote machine via OpenSSH (`ssh`)."""
    spec = _resolve_host_spec(host, user=user, port=port)
    target, resolved_port = spec["target"], spec["port"]
    clamped_timeout = min(max(int(timeout), 5), 180)

    with _with_ephemeral_ssh_key() as ctx:
        cmd = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            f"ConnectTimeout={min(15, clamped_timeout)}",
            "-o",
            f"StrictHostKeyChecking={'accept-new' if accept_new_host_key else 'yes'}",
            "-p",
            str(resolved_port),
        ]
        _append_ssh_transport_opts(cmd, spec, ctx)
        cmd.extend([target, command])

        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=clamped_timeout)
            parts = [f"host={target} exit_code={proc.returncode}"]
            if proc.stdout.strip():
                parts.append(f"[stdout]\n{proc.stdout.rstrip()}")
            if proc.stderr.strip():
                parts.append(f"[stderr]\n{proc.stderr.rstrip()}")
            return _truncate("\n".join(parts), MAX_SSH_OUTPUT_CHARS)
        except subprocess.TimeoutExpired:
            return f"ERROR: SSH command to {target} timed out after {clamped_timeout}s."
        except FileNotFoundError:
            return "ERROR: `ssh` binary not installed on this machine."
        except Exception as exc:
            return f"ERROR running ssh: {exc}"


def tool_ssh_read_file(
    host: str,
    remote_path: str,
    start_line: int = 1,
    end_line: int = 200,
    port: int = 22,
    user: str = "",
) -> str:
    """Read a numbered line range from a file on a remote SSH host (read-only)."""
    s = max(1, int(start_line))
    e = max(s, int(end_line))
    quoted = shlex.quote(remote_path)
    cmd = f"nl -ba {quoted} | sed -n '{s},{e}p'"
    return tool_ssh_exec(host=host, command=cmd, port=port, user=user, timeout=30)


def tool_ssh_list_dir(
    host: str,
    remote_path: str = ".",
    max_entries: int = 120,
    port: int = 22,
    user: str = "",
) -> str:
    """List files inside a directory on a remote SSH host (read-only)."""
    limit = min(max(int(max_entries), 1), 300)
    quoted = shlex.quote(remote_path or ".")
    cmd = f"ls -la {quoted} | head -n {limit + 2}"
    return tool_ssh_exec(host=host, command=cmd, port=port, user=user, timeout=30)


def tool_ssh_scp(
    local_path: str,
    remote_path: str,
    host: str,
    direction: str = "upload",
    port: int = 22,
    user: str = "",
    accept_new_host_key: bool = True,
) -> str:
    """Upload or download a file between Colab and a remote host via `scp`."""
    if direction not in ("upload", "download"):
        return "ERROR: `direction` must be 'upload' or 'download'."
    spec = _resolve_host_spec(host, user=user, port=port)
    target, resolved_port = spec["target"], spec["port"]
    local_p = str(Path(local_path).expanduser())
    if direction == "upload" and not Path(local_p).exists():
        return f"ERROR: Local file not found for upload: {local_p}"

    remote_spec = f"{target}:{shlex.quote(remote_path)}"
    src, dst = (local_p, remote_spec) if direction == "upload" else (remote_spec, local_p)
    if direction == "download":
        Path(local_p).parent.mkdir(parents=True, exist_ok=True)

    with _with_ephemeral_ssh_key() as ctx:
        cmd = [
            "scp",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=15",
            "-o",
            f"StrictHostKeyChecking={'accept-new' if accept_new_host_key else 'yes'}",
            "-P",
            str(resolved_port),
        ]
        _append_ssh_transport_opts(cmd, spec, ctx)
        cmd.extend([src, dst])

        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            if proc.returncode != 0:
                err = (proc.stderr or proc.stdout).strip()
                return f"ERROR scp ({direction}) failed (code={proc.returncode}): {err}"
            return f"OK: scp {direction} complete ({src} -> {dst})"
        except FileNotFoundError:
            return "ERROR: `scp` binary not installed on this machine."
        except Exception as exc:
            return f"ERROR running scp: {exc}"

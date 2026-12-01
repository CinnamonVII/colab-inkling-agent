"""Empirical self-knowledge: tool/skill/MCP telemetry, unused overhead detection, and reflections."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .agent_stack import AGENT_STACK_CONFIG
from .mcp_hub import MCP_HUB
from .memory import MEMORY_CONFIG, memory_sync

_TELEMETRY_LOCK = threading.Lock()


def _telemetry_path() -> Path:
    return MEMORY_CONFIG.memory_dir / "telemetry.json"


def _reflections_path() -> Path:
    return MEMORY_CONFIG.memory_dir / "reflections.json"


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _bump_bucket(bucket: dict[str, Any], key: str, ok: bool, elapsed_ms: float, err_snippet: str) -> None:
    row = bucket.get(key)
    if not isinstance(row, dict):
        row = {"calls": 0, "successes": 0, "errors": 0, "total_ms": 0.0, "last_used": "", "last_error": ""}
        bucket[key] = row
    row["calls"] = int(row.get("calls", 0)) + 1
    if ok:
        row["successes"] = int(row.get("successes", 0)) + 1
    else:
        row["errors"] = int(row.get("errors", 0)) + 1
        row["last_error"] = err_snippet[:240]
    row["total_ms"] = round(float(row.get("total_ms", 0.0)) + max(0.0, float(elapsed_ms)), 1)
    row["last_used"] = datetime.now(timezone.utc).isoformat()


def _parse_args_dict(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str) and raw_args.strip():
        try:
            obj = json.loads(raw_args)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return {}


def record_tool_outcome(tool_name: str, raw_args: Any, output: str, elapsed_ms: float) -> None:
    """Persist empirical outcome for every tool, skill read, and MCP server call."""
    if not tool_name:
        return
    text = str(output or "")
    is_err = (
        text.startswith(("ERROR", "BLOCKED", "DENIED"))
        or "[MCP isError=True]" in text
    )
    ok = not is_err
    err_snippet = text.splitlines()[0][:240] if is_err and text else ""
    args = _parse_args_dict(raw_args)

    try:
        with _TELEMETRY_LOCK:
            path = _telemetry_path()
            data = _read_json(path)
            tools_b = data.setdefault("tools", {})
            skills_b = data.setdefault("skills", {})
            mcps_b = data.setdefault("mcps", {})

            _bump_bucket(tools_b, tool_name, ok, elapsed_ms, err_snippet)

            if tool_name == "read_skill":
                sname = str(args.get("name", "")).strip()
                if sname:
                    _bump_bucket(skills_b, sname, ok, elapsed_ms, err_snippet)
            elif tool_name in ("mcp_call", "mcp_list_tools"):
                srv = str(args.get("server", "")).strip()
                tname = str(args.get("tool", "")).strip()
                if srv:
                    _bump_bucket(mcps_b, srv, ok, elapsed_ms, err_snippet)
                if srv and tname:
                    _bump_bucket(mcps_b, f"{srv}.{tname}", ok, elapsed_ms, err_snippet)

            data["updated_at"] = datetime.now(timezone.utc).isoformat()
            _write_json(path, data)
    except Exception:
        # Never allow telemetry I/O to break tool execution
        pass


def _installed_skill_names() -> list[str]:
    sdir = AGENT_STACK_CONFIG.skills_dir
    if not sdir.exists():
        return []
    return sorted(p.name for p in sdir.iterdir() if p.is_dir() and (p / "SKILL.md").exists())


def tool_self_log_lesson(
    area: str,
    lesson: str,
    evidence: str = "",
    sync: bool | None = None,
) -> str:
    """Record a grounded self-knowledge lesson (what actually works vs overhead) in `memory/reflections.json`."""
    clean_area = (area or "").strip()
    clean_lesson = (lesson or "").strip()
    if not clean_area or not clean_lesson:
        return "ERROR: Both `area` and `lesson` are required."

    now = datetime.now(timezone.utc).isoformat()
    with _TELEMETRY_LOCK:
        path = _reflections_path()
        data = _read_json(path)
        lessons = data.get("lessons")
        if not isinstance(lessons, dict):
            lessons = {}
            data["lessons"] = lessons
        lessons[clean_area] = {
            "lesson": clean_lesson[:600],
            "evidence": (evidence or "").strip()[:300],
            "updated_at": now,
        }
        data["updated_at"] = now
        _write_json(path, data)

    msg = f"OK: Logged self-knowledge lesson for `{clean_area}`."
    should_sync = MEMORY_CONFIG.auto_sync if sync is None else bool(sync)
    if should_sync:
        msg += " " + memory_sync(commit_message=f"memory(reflect): lesson for {clean_area}")
    return msg


def _format_bucket_stats(bucket: dict[str, Any], limit: int = 12) -> tuple[list[str], list[str]]:
    reliable: list[str] = []
    struggling: list[str] = []
    ranked = sorted(
        ((k, v) for k, v in bucket.items() if isinstance(v, dict) and v.get("calls", 0) > 0),
        key=lambda kv: (-int(kv[1].get("calls", 0)), kv[0]),
    )
    for name, row in ranked[:limit]:
        calls = int(row.get("calls", 0))
        succ = int(row.get("successes", 0))
        errs = int(row.get("errors", 0))
        avg_ms = float(row.get("total_ms", 0.0)) / max(calls, 1)
        rate = (succ / max(calls, 1)) * 100.0
        line = f"- `{name}`: {succ}/{calls} ok ({rate:.0f}%), avg {avg_ms:.0f}ms"
        if errs > 0 and rate < 80.0:
            err_note = f" | last_err: {row.get('last_error', '')[:100]}" if row.get("last_error") else ""
            struggling.append(line + err_note)
        else:
            reliable.append(line)
    return reliable, struggling


def tool_self_reflect(scope: str = "all") -> str:
    """Empirical scorecard of tool, skill, and MCP reliability, unused overhead, and self-lessons."""
    sc = (scope or "all").strip().lower()
    data = _read_json(_telemetry_path())
    refl = _read_json(_reflections_path())

    tools_b = data.get("tools") if isinstance(data.get("tools"), dict) else {}
    skills_b = data.get("skills") if isinstance(data.get("skills"), dict) else {}
    mcps_b = data.get("mcps") if isinstance(data.get("mcps"), dict) else {}
    lessons = refl.get("lessons") if isinstance(refl.get("lessons"), dict) else {}

    sections: list[str] = ["=== Honest Self-Knowledge & Empirical Scorecard ==="]

    if sc in ("all", "tools"):
        rel, flk = _format_bucket_stats(tools_b, limit=15)
        total_calls = sum(int(v.get("calls", 0)) for v in tools_b.values() if isinstance(v, dict))
        sections.append(f"\n[Tools] ({total_calls} total recorded calls)")
        sections.extend(rel or ["- (no tool calls recorded yet)"])
        if flk:
            sections.append("Struggling / Error-Prone Tools:")
            sections.extend(flk)

    if sc in ("all", "skills"):
        installed = _installed_skill_names()
        used_skills = {k for k, v in skills_b.items() if isinstance(v, dict) and v.get("calls", 0) > 0}
        unused_skills = [s for s in installed if s not in used_skills]
        rel, flk = _format_bucket_stats(skills_b, limit=12)
        sections.append(f"\n[Skills] ({len(used_skills)}/{len(installed)} installed skills actually used)")
        sections.extend(rel + flk if (rel or flk) else ["- (no skills read yet)"])
        if unused_skills:
            sections.append(
                f"Unused Skill Overhead ({len(unused_skills)} loaded into prompt with 0 calls): "
                + ", ".join(unused_skills[:15])
                + ("..." if len(unused_skills) > 15 else "")
            )

    if sc in ("all", "mcps", "mcp"):
        all_mcps = sorted(MCP_HUB.servers.keys())
        used_mcps = {k.split(".", 1)[0] for k, v in mcps_b.items() if isinstance(v, dict) and v.get("calls", 0) > 0}
        unused_ready = [n for n in all_mcps if MCP_HUB.servers[n].status == "ready" and n not in used_mcps]
        unready = [f"{n} ({MCP_HUB.servers[n].status})" for n in all_mcps if MCP_HUB.servers[n].status != "ready"]
        rel, flk = _format_bucket_stats(mcps_b, limit=12)
        sections.append(f"\n[MCP Servers] ({len(used_mcps)}/{len(all_mcps)} catalog servers empirically used)")
        sections.extend(rel + flk if (rel or flk) else ["- (no MCP calls recorded yet)"])
        if unused_ready:
            sections.append("Ready but Unused MCPs (potential overhead): " + ", ".join(unused_ready))
        if unready:
            sections.append("Unavailable MCPs in catalog: " + ", ".join(unready[:12]))

    if sc in ("all", "lessons"):
        sections.append(f"\n[Recorded Self-Lessons] ({len(lessons)})")
        if lessons:
            for area, item in sorted(lessons.items()):
                if isinstance(item, dict):
                    ev = f" (evidence: {item['evidence']})" if item.get("evidence") else ""
                    sections.append(f"- `{area}`: {item.get('lesson', '')}{ev}")
        else:
            sections.append("- (none yet — call `self_log_lesson(area, lesson, evidence)` to record empirical insights)")

    return "\n".join(sections)


def load_self_knowledge_context() -> str:
    """Compact empirical self-knowledge digest for the agent's system prompt."""
    data = _read_json(_telemetry_path())
    refl = _read_json(_reflections_path())
    tools_b = data.get("tools") if isinstance(data.get("tools"), dict) else {}
    mcps_b = data.get("mcps") if isinstance(data.get("mcps"), dict) else {}
    lessons = refl.get("lessons") if isinstance(refl.get("lessons"), dict) else {}

    if not tools_b and not lessons:
        return ""

    lines = ["[EMPIRICAL SELF-KNOWLEDGE (use `self_reflect` / `self_log_lesson`)]"]
    ranked = sorted(
        ((k, v) for k, v in tools_b.items() if isinstance(v, dict) and v.get("calls", 0) > 0),
        key=lambda kv: (-int(kv[1].get("calls", 0)), kv[0]),
    )
    if ranked:
        top_str = ", ".join(
            f"{k}({int(v['successes'])}/{int(v['calls'])})"
            for k, v in ranked[:6]
        )
        lines.append(f"- Proven tools: {top_str}")

    flaky = [
        f"{k}({int(v['errors'])}/{int(v['calls'])} err)"
        for k, v in list(tools_b.items()) + list(mcps_b.items())
        if isinstance(v, dict) and int(v.get("calls", 0)) >= 2 and int(v.get("errors", 0)) / int(v["calls"]) >= 0.4
    ]
    if flaky:
        lines.append(f"- Flaky/failing recently: {', '.join(flaky[:5])}")

    if lessons:
        for area, item in list(lessons.items())[-4:]:
            if isinstance(item, dict) and item.get("lesson"):
                lines.append(f"- Lesson [{area}]: {item['lesson'][:140]}")

    return "\n".join(lines)[:700]

"""AST symbol outlining, reference search, and syntax/type/lint diagnostics."""

from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
from pathlib import Path

MAX_INTEL_CHARS = 8000
_SKIP_DIRS = {".git", "node_modules", "__pycache__", ".ipynb_checkpoints", ".agent_stack_cache", ".venv"}

_GENERIC_DEF_RE = re.compile(
    r"^\s*(?:export\s+(?:default\s+)?)?(?:(?:public|private|protected|final|abstract|static|async)\s+)*"
    r"(?:function\s+&?([A-Za-z_]\w*)|(?:class|interface|trait)\s+([A-Za-z_]\w*)|"
    r"(?:const|let|var)\s+([A-Za-z_]\w*)\s*=\s*(?:async\s+)?(?:\([^)]*\)|[A-Za-z_]\w*)\s*=>|"
    r"(?:pub\s+)?(?:fn|struct|enum|trait|impl)\s+([A-Za-z_]\w*)|"
    r"func\s+(?:\([^)]+\)\s*)?([A-Za-z_]\w*))"
)

_WP_HOOK_RE = re.compile(
    r"\b(add_action|add_filter|add_shortcode|register_rest_route)\s*\(\s*['\"]([^'\"]+)['\"]"
)


def _truncate(text: str, limit: int = MAX_INTEL_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated {len(text) - limit} chars]"


def _format_py_func(node: ast.FunctionDef | ast.AsyncFunctionDef, indent: int = 0) -> str:
    prefix = "  " * indent + ("async def " if isinstance(node, ast.AsyncFunctionDef) else "def ")
    args = [a.arg for a in node.args.posonlyargs + node.args.args]
    if node.args.vararg:
        args.append(f"*{node.args.vararg.arg}")
    for a in node.args.kwonlyargs:
        args.append(a.arg)
    if node.args.kwarg:
        args.append(f"**{node.args.kwarg.arg}")
    ret = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
    end_ln = getattr(node, "end_lineno", node.lineno)
    return f"{prefix}{node.name}({', '.join(args)}){ret}  [L{node.lineno}-{end_ln}]"


def _outline_python(path: Path, text: str) -> str:
    tree = ast.parse(text, filename=str(path))
    lines: list[str] = [f"Outline for {path} ({len(text.splitlines())} lines):"]
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            end_ln = getattr(node, "end_lineno", node.lineno)
            bases = [ast.unparse(b) for b in node.bases]
            base_str = f"({', '.join(bases)})" if bases else ""
            lines.append(f"class {node.name}{base_str}  [L{node.lineno}-{end_ln}]")
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    lines.append(_format_py_func(sub, indent=1))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            lines.append(_format_py_func(node, indent=0))
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id.isupper():
                    lines.append(f"const {tgt.id}  [L{node.lineno}]")
    return "\n".join(lines) if len(lines) > 1 else f"{path}: no top-level classes or functions found."


def _outline_generic(path: Path, text: str) -> str:
    lines: list[str] = [f"Outline for {path} ({len(text.splitlines())} lines):"]
    is_php = path.suffix.lower() in {".php", ".inc"}
    for idx, raw in enumerate(text.splitlines(), 1):
        m = _GENERIC_DEF_RE.match(raw)
        if m:
            sym = next((g for g in m.groups() if g), "")
            lines.append(f"L{idx}: {raw.strip()[:120]} ({sym})")
        elif is_php:
            hm = _WP_HOOK_RE.search(raw)
            if hm:
                lines.append(f"L{idx}: [hook {hm.group(1)}] {raw.strip()[:120]}")
    return "\n".join(lines) if len(lines) > 1 else f"{path}: no symbol headers matched."


def tool_code_outline(path: str) -> str:
    """Inspect classes, functions, methods, signatures, and line ranges of a source file."""
    p = Path(path).expanduser()
    if not p.exists():
        return f"ERROR: File not found: {p}"
    if p.is_dir():
        return f"ERROR: Path is a directory, not a file: {p}"
    text = p.read_text(encoding="utf-8", errors="replace")
    try:
        if p.suffix == ".py":
            return _truncate(_outline_python(p, text))
        return _truncate(_outline_generic(p, text))
    except SyntaxError as exc:
        return f"SYNTAX ERROR in {p}:{exc.lineno}:{exc.offset}: {exc.msg}"
    except Exception as exc:
        return f"ERROR outlining {p}: {exc}"


def tool_code_references(symbol: str, directory: str = ".", max_results: int = 60) -> str:
    """Locate symbol definitions first (AST/headers) followed by usage references across the codebase."""
    sym = (symbol or "").strip()
    if not sym:
        return "ERROR: `symbol` must not be empty."
    root = Path(directory).expanduser()
    if not root.exists():
        return f"ERROR: Path not found: {root}"

    word_re = re.compile(rf"\b{re.escape(sym)}\b")
    py_def_re = re.compile(rf"^\s*(?:async\s+)?(?:def|class)\s+{re.escape(sym)}\b")
    limit = min(max(int(max_results), 1), 200)

    definitions: list[str] = []
    usages: list[str] = []

    files_to_scan: list[Path] = [root] if root.is_file() else []
    if root.is_dir():
        for cur, dirs, files in os.walk(root):
            dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS)
            for fname in sorted(files):
                files_to_scan.append(Path(cur) / fname)

    for fpath in files_to_scan:
        rel = str(fpath.relative_to(root)) if root.is_dir() else str(fpath)
        try:
            raw = fpath.read_bytes()
            if b"\x00" in raw[:4096]:
                continue
            lines = raw.decode("utf-8", errors="replace").splitlines()
        except Exception:
            continue

        for lineno, line in enumerate(lines, 1):
            if not word_re.search(line):
                continue
            entry = f"{rel}:{lineno}: {line.strip()[:160]}"
            is_def = bool(py_def_re.match(line)) or bool(
                (gm := _GENERIC_DEF_RE.match(line)) and sym in [g for g in gm.groups() if g]
            )
            if is_def:
                definitions.append(entry)
            else:
                usages.append(entry)
            if len(definitions) + len(usages) >= limit * 2:
                break

    out: list[str] = []
    if definitions:
        out.append("[Definitions]")
        out.extend(definitions[:limit])
    if usages:
        rem = max(1, limit - len(definitions))
        out.append("[References]")
        out.extend(usages[:rem])
    if not out:
        return f"No definitions or references found for `{sym}` in {root}."
    return _truncate("\n".join(out))


def tool_code_diagnostics(path: str = ".") -> str:
    """Run syntax checks (`ast.parse` on Python) plus optional ruff/pyright/tsc diagnostics."""
    target = Path(path).expanduser()
    if not target.exists():
        return f"ERROR: Path not found: {target}"

    findings: list[str] = []
    py_files = [target] if target.is_file() and target.suffix == ".py" else []
    if target.is_dir():
        for cur, dirs, files in os.walk(target):
            dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS)
            for fname in sorted(files):
                if fname.endswith(".py"):
                    py_files.append(Path(cur) / fname)

    syntax_errors = 0
    for fpath in py_files[:500]:
        try:
            ast.parse(fpath.read_text(encoding="utf-8", errors="replace"), filename=str(fpath))
        except SyntaxError as exc:
            syntax_errors += 1
            rel = fpath.relative_to(target) if target.is_dir() else fpath
            findings.append(f"[syntax] {rel}:{exc.lineno}:{exc.offset or 0}: {exc.msg}")

    linters_run: list[str] = []
    for tool_name, cmd in (
        ("ruff", ["ruff", "check", "--output-format", "concise", str(target)]),
        ("pyright", ["pyright", "--outputjson", str(target)]),
    ):
        if shutil.which(tool_name):
            linters_run.append(tool_name)
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
                if proc.returncode != 0 and (proc.stdout or proc.stderr).strip():
                    out_txt = (proc.stdout or proc.stderr).strip()
                    findings.append(f"[{tool_name}]\n{_truncate(out_txt, 3000)}")
            except Exception as exc:
                findings.append(f"[{tool_name} error] {exc}")

    if target.is_dir() and (target / "tsconfig.json").exists() and shutil.which("tsc"):
        linters_run.append("tsc")
        try:
            proc = subprocess.run(["tsc", "--noEmit", "-p", str(target / "tsconfig.json")], capture_output=True, text=True, timeout=30)
            if proc.returncode != 0 and proc.stdout.strip():
                findings.append(f"[tsc]\n{_truncate(proc.stdout.strip(), 3000)}")
        except Exception as exc:
            findings.append(f"[tsc error] {exc}")

    php_files = [target] if target.is_file() and target.suffix.lower() == ".php" else []
    if target.is_dir():
        for cur, dirs, files in os.walk(target):
            dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS)
            for fname in sorted(files):
                if fname.lower().endswith(".php"):
                    php_files.append(Path(cur) / fname)
    if php_files and shutil.which("php"):
        linters_run.append("php -l")
        for fpath in php_files[:100]:
            try:
                proc = subprocess.run(["php", "-l", str(fpath)], capture_output=True, text=True, timeout=10)
                if proc.returncode != 0:
                    syntax_errors += 1
                    findings.append(f"[php -l] {(proc.stderr or proc.stdout).strip()[:240]}")
            except Exception as exc:
                findings.append(f"[php -l error] {exc}")

    checked_parts = [f"{len(py_files)} Python file(s)"]
    if php_files:
        checked_parts.append(f"{len(php_files)} PHP file(s)")
    header = f"Checked {' + '.join(checked_parts)}" + (f" ({', '.join(linters_run)})" if linters_run else "")
    if not findings:
        return f"OK: {header} — 0 diagnostics reported."
    return _truncate(f"{header} — {syntax_errors} syntax error(s):\n" + "\n".join(findings))

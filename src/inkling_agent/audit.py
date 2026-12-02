"""White-box OSS source-code security auditing for WordPress plugins and npm packages.

Strictly defensive static analysis, public OSS package fetching for local source review,
entrypoint/sink mapping, optional Semgrep integration, and responsible-disclosure guidance.
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import zipfile
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlparse

import requests

MAX_AUDIT_OUTPUT_CHARS = 8000
_SKIP_DIRS = {
    ".git",
    "node_modules",
    "vendor",
    "__pycache__",
    ".venv",
    "dist",
    "build",
    "coverage",
    ".next",
    ".nuxt",
}

_WP_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,80}$")
_NPM_PKG_RE = re.compile(r"^(?:@[a-z0-9][a-z0-9._~-]*/)?[a-z0-9][a-z0-9._~-]{0,120}$")

AUDIT_MODE_GUIDANCE = (
    "[WHITE-BOX OSS SECURITY AUDIT MODE — WORDPRESS & NPM]\n"
    "Focus: legal, white-box static source-code auditing of open-source WordPress plugins (PHP/JS) and npm packages (JS/TS).\n"
    "Workflow (optimized for 32K context):\n"
    "1. Fetch or locate source code (`audit_fetch_wp_plugin`, `audit_fetch_npm_package`, or local path), then run `audit_scan_code` first.\n"
    "2. Batch `read_file`, `code_outline`, and `code_references` on flagged entrypoints/sinks to trace full source -> guard -> sink data flow.\n"
    "3. Eliminate false positives strictly:\n"
    "   - WordPress: verify `current_user_can(...)`, `wp_verify_nonce`/`check_ajax_referer`, `permission_callback`, `$wpdb->prepare`, `absint`/`sanitize_*`/`esc_*`.\n"
    "   - npm: verify input reachability from exported APIs/CLI/routes, `Object.hasOwn`/`__proto__` guards, `path.resolve` root checks, shell arg escaping.\n"
    "4. Report ONLY verified code-level findings with: Title + CWE, exact version & `file:line`, source-to-sink root cause, defensive impact/CVSS rationale, and a concrete minimal fix diff.\n"
    "5. Stay strictly defensive: analyze source code and write remediation patches; never target live sites or generate weaponized exploit payloads."
)


def _truncate(text: str, limit: int = MAX_AUDIT_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    head = max(300, limit // 3)
    tail = max(300, limit - head)
    omitted = len(text) - (head + tail)
    if omitted <= 0:
        return text[:limit]
    return f"{text[:head]}\n... [truncated {omitted} chars] ...\n{text[-tail:]}"


def _audit_workspace_root() -> Path:
    root = Path(tempfile.gettempdir()) / "inkling_audits"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _safe_extract_zip(data: bytes, dest: Path) -> int:
    """Extract a ZIP archive while preventing Zip-Slip path traversal."""
    dest_resolved = dest.resolve()
    extracted = 0
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            target = (dest_resolved / info.filename).resolve()
            if dest_resolved not in target.parents:
                raise ValueError(f"Blocked unsafe ZIP entry path: {info.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted += 1
    return extracted


def _safe_extract_tar(data: bytes, dest: Path) -> int:
    """Extract a gzipped TAR archive while preventing Tar-Slip and symlink escapes."""
    dest_resolved = dest.resolve()
    extracted = 0
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
        for member in tf.getmembers():
            if member.issym() or member.islnk() or not member.isfile():
                continue
            target = (dest_resolved / member.name).resolve()
            if dest_resolved not in target.parents:
                raise ValueError(f"Blocked unsafe TAR entry path: {member.name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(member)
            if src is not None:
                with src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                extracted += 1
    return extracted


def tool_audit_fetch_wp_plugin(slug: str, dest_dir: str = "") -> str:
    """Download and safely extract a public WordPress.org plugin ZIP for local white-box source review."""
    clean_slug = (slug or "").strip().lower()
    if not _WP_SLUG_RE.match(clean_slug):
        return "ERROR: Invalid WordPress plugin slug. Expected lowercase letters, digits, or hyphens (e.g. 'contact-form-7')."

    api_url = f"https://api.wordpress.org/plugins/info/1.2/?action=plugin_information&slug={quote(clean_slug)}"
    try:
        meta_resp = requests.get(api_url, timeout=20, headers={"User-Agent": "InklingAudit/1.0"})
        meta_resp.raise_for_status()
        meta = meta_resp.json()
    except Exception as exc:
        return f"ERROR fetching WordPress.org metadata for '{clean_slug}': {exc}"

    if not isinstance(meta, dict) or meta.get("error"):
        return f"ERROR: WordPress plugin '{clean_slug}' not found: {meta.get('error') if isinstance(meta, dict) else meta}"

    dl_url = str(meta.get("download_link") or "").strip()
    if not dl_url:
        return f"ERROR: No public download_link returned for WordPress plugin '{clean_slug}'."
    parsed_host = (urlparse(dl_url).hostname or "").lower()
    if not (parsed_host == "wordpress.org" or parsed_host.endswith(".wordpress.org")):
        return f"ERROR: Refusing non-wordpress.org download host: {parsed_host}"

    target_dir = Path(dest_dir).expanduser().resolve() if dest_dir.strip() else (_audit_workspace_root() / f"wp_{clean_slug}")
    if target_dir.exists():
        shutil.rmtree(target_dir, ignore_errors=True)
    target_dir.mkdir(parents=True, exist_ok=True)

    try:
        zip_resp = requests.get(dl_url, timeout=60, headers={"User-Agent": "InklingAudit/1.0"})
        zip_resp.raise_for_status()
        file_count = _safe_extract_zip(zip_resp.content, target_dir)
    except Exception as exc:
        return f"ERROR downloading/extracting '{clean_slug}': {exc}"

    php_files = sorted(target_dir.rglob("*.php"))
    js_files = sorted(target_dir.rglob("*.js"))
    plugin_root = target_dir / clean_slug if (target_dir / clean_slug).is_dir() else target_dir
    return (
        f"OK: Extracted WordPress plugin `{meta.get('name', clean_slug)}` (slug={clean_slug})\n"
        f"- Version       : {meta.get('version', 'unknown')} | Last updated: {meta.get('last_updated', 'unknown')}\n"
        f"- Active Installs: {meta.get('active_installs', 'unknown')} | Requires PHP: {meta.get('requires_php', 'n/a')}\n"
        f"- Local Path    : {plugin_root}\n"
        f"- Files         : {file_count} total ({len(php_files)} PHP, {len(js_files)} JS)\n"
        f"Next step: call `audit_scan_code(path='{plugin_root}', ecosystem='wordpress')`."
    )


def tool_audit_fetch_npm_package(package: str, dest_dir: str = "") -> str:
    """Download and safely extract a public npm package tarball for local white-box source review."""
    raw = (package or "").strip()
    if not raw:
        return "ERROR: `package` is required (e.g. 'lodash' or '@scope/pkg@1.2.3')."

    # Parse optional @version suffix while preserving @scope/name
    version = "latest"
    if raw.startswith("@"):
        slash_idx = raw.find("/")
        if slash_idx == -1:
            return f"ERROR: Invalid scoped npm package name: '{raw}'"
        at_idx = raw.find("@", slash_idx + 1)
        if at_idx != -1:
            pkg_name, version = raw[:at_idx], raw[at_idx + 1 :] or "latest"
        else:
            pkg_name = raw
    else:
        if "@" in raw:
            pkg_name, version = raw.split("@", 1)
            version = version or "latest"
        else:
            pkg_name = raw

    if not _NPM_PKG_RE.match(pkg_name):
        return f"ERROR: Invalid npm package name '{pkg_name}'."

    api_url = f"https://registry.npmjs.org/{quote(pkg_name, safe='@/')}/{quote(version, safe='')}"
    try:
        meta_resp = requests.get(api_url, timeout=20, headers={"User-Agent": "InklingAudit/1.0"})
        meta_resp.raise_for_status()
        meta = meta_resp.json()
    except Exception as exc:
        return f"ERROR fetching npm registry metadata for '{pkg_name}@{version}': {exc}"

    dist = meta.get("dist") if isinstance(meta, dict) else None
    tarball_url = str((dist or {}).get("tarball") or "").strip()
    if not tarball_url:
        return f"ERROR: No tarball URL found for npm package '{pkg_name}@{version}'."
    parsed_host = (urlparse(tarball_url).hostname or "").lower()
    if not (parsed_host == "npmjs.org" or parsed_host.endswith(".npmjs.org")):
        return f"ERROR: Refusing non-npmjs.org tarball host: {parsed_host}"

    safe_dir = re.sub(r"[^a-zA-Z0-9._-]+", "_", pkg_name.lstrip("@"))
    target_dir = Path(dest_dir).expanduser().resolve() if dest_dir.strip() else (_audit_workspace_root() / f"npm_{safe_dir}")
    if target_dir.exists():
        shutil.rmtree(target_dir, ignore_errors=True)
    target_dir.mkdir(parents=True, exist_ok=True)

    try:
        tb_resp = requests.get(tarball_url, timeout=60, headers={"User-Agent": "InklingAudit/1.0"})
        tb_resp.raise_for_status()
        file_count = _safe_extract_tar(tb_resp.content, target_dir)
    except Exception as exc:
        return f"ERROR downloading/extracting '{pkg_name}': {exc}"

    pkg_root = target_dir / "package" if (target_dir / "package").is_dir() else target_dir
    scripts = meta.get("scripts") if isinstance(meta.get("scripts"), dict) else {}
    lifecycle = {k: scripts[k] for k in ("preinstall", "install", "postinstall", "prepare") if k in scripts}
    deps = meta.get("dependencies") if isinstance(meta.get("dependencies"), dict) else {}
    js_ts_count = sum(1 for p in pkg_root.rglob("*") if p.suffix.lower() in {".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx"})

    lines = [
        f"OK: Extracted npm package `{meta.get('name', pkg_name)}@{meta.get('version', version)}`",
        f"- License     : {meta.get('license', 'unknown')} | Dependencies: {len(deps)}",
        f"- Main / Bin  : main={meta.get('main', 'none')} | bin={meta.get('bin', 'none')}",
        f"- Local Path  : {pkg_root}",
        f"- Files       : {file_count} total ({js_ts_count} JS/TS)",
    ]
    if lifecycle:
        lines.append(f"- Lifecycle Scripts (audit closely!): {json.dumps(lifecycle, ensure_ascii=False)}")
    lines.append(f"Next step: call `audit_scan_code(path='{pkg_root}', ecosystem='npm')`.")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Deterministic Static Source-Code Patterns (WordPress PHP + npm JS/TS)
# --------------------------------------------------------------------------
_WP_SINK_PATTERNS: list[tuple[str, str, re.Pattern[str]]] = [
    ("HIGH", "WP_SQL_UNPREPARED", re.compile(r"\$wpdb->(?:query|get_results|get_var|get_row|get_col)\s*\((?!.*->prepare\s*\().*\$", re.IGNORECASE)),
    ("HIGH", "WP_FILE_UPLOAD", re.compile(r"(?:\$_FILES\b|\b(?:wp_handle_upload|media_handle_upload|move_uploaded_file)\s*\()", re.IGNORECASE)),
    ("HIGH", "WP_AUTH_OR_PRIV_SINK", re.compile(r"\b(?:wp_set_auth_cookie|wp_set_current_user|wp_update_user|wp_insert_user)\s*\(", re.IGNORECASE)),
    ("HIGH", "WP_ARBITRARY_OPTION_OR_META", re.compile(r"\b(?:update_option|update_site_option|update_user_meta)\s*\(\s*\$", re.IGNORECASE)),
    ("HIGH", "PHP_DESERIALIZE", re.compile(r"\b(?:maybe_)?unserialize\s*\(", re.IGNORECASE)),
    ("HIGH", "PHP_CMD_OR_EVAL", re.compile(r"\b(?:exec|shell_exec|system|passthru|proc_open|popen|eval|assert)\s*\(", re.IGNORECASE)),
    ("HIGH", "PHP_DYNAMIC_INCLUDE", re.compile(r"\b(?:include|require)(?:_once)?\s*(?:\(\s*|\s+)\$", re.IGNORECASE)),
    ("MEDIUM", "WP_OPTION_UPDATE", re.compile(r"\b(?:update_option|update_site_option|update_user_meta)\s*\(.*\$_(?:POST|GET|REQUEST)\b", re.IGNORECASE)),
    ("MEDIUM", "PHP_FILE_OP", re.compile(r"\b(?:file_put_contents|unlink|wp_delete_file|extractTo|copy)\s*\(", re.IGNORECASE)),
    ("MEDIUM", "WP_SSRF_OR_REDIRECT", re.compile(r"\b(?:wp_remote_get|wp_remote_post|wp_remote_request|curl_exec|wp_redirect)\s*\(.*\$", re.IGNORECASE)),
    ("MEDIUM", "PHP_RAW_SUPERGLOBAL_ECHO", re.compile(r"\b(?:echo|print)\s+.*\$_(?:GET|POST|REQUEST|COOKIE|SERVER)\b", re.IGNORECASE)),
]

_WP_ENTRYPOINT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("UNAUTH_AJAX", re.compile(r"add_action\s*\(\s*['\"]wp_ajax_nopriv_([^'\"]+)['\"]", re.IGNORECASE)),
    ("AUTH_AJAX", re.compile(r"add_action\s*\(\s*['\"]wp_ajax_([^'\"]+)['\"]", re.IGNORECASE)),
    ("UNAUTH_ADMIN_POST", re.compile(r"add_action\s*\(\s*['\"]admin_post_nopriv_([^'\"]+)['\"]", re.IGNORECASE)),
    ("ADMIN_POST", re.compile(r"add_action\s*\(\s*['\"]admin_post_([^'\"]+)['\"]", re.IGNORECASE)),
    ("SHORTCODE", re.compile(r"add_shortcode\s*\(\s*['\"]([^'\"]+)['\"]", re.IGNORECASE)),
    ("BLOCK_TYPE", re.compile(r"register_block_type\s*\(\s*['\"]([^'\"]+)['\"]", re.IGNORECASE)),
    ("REST_ROUTE", re.compile(r"register_rest_route\s*\(\s*['\"]([^'\"]+)['\"]\s*,\s*['\"]([^'\"]+)['\"]", re.IGNORECASE)),
]

_JS_SINK_PATTERNS: list[tuple[str, str, re.Pattern[str]]] = [
    ("HIGH", "JS_CMD_EXEC", re.compile(r"\b(?:exec|execSync|spawnSync|spawn)\s*\([^)]*(?:\$\{|\+|shell\s*:\s*true)", re.IGNORECASE)),
    ("HIGH", "JS_CODE_EVAL", re.compile(r"\b(?:eval\s*\(|new\s+Function\s*\(|vm\.runIn(?:New|This)?Context\s*\()")),
    ("HIGH", "JS_PROTO_POLLUTION", re.compile(r"(?:__proto__|constructor\s*\[\s*['\"]prototype['\"]\]|prototype\s*\[)")),
    ("MEDIUM", "JS_PATH_FS_SINK", re.compile(r"\b(?:fs\.(?:readFile|writeFile|unlink|rm|createReadStream|createWriteStream)(?:Sync)?)\s*\(")),
    ("MEDIUM", "JS_HTML_XSS", re.compile(r"(?:\.innerHTML\s*=|\.outerHTML\s*=|document\.write\s*\(|dangerouslySetInnerHTML)")),
    ("MEDIUM", "JS_TEMPLATE_OR_YAML", re.compile(r"\b(?:yaml\.load\s*\(|ejs\.render\s*\(|pug\.render\s*\(|handlebars\.compile\s*\(|_\.template\s*\()")),
    ("MEDIUM", "JS_DYNAMIC_FETCH", re.compile(r"\b(?:fetch|axios(?:\.(?:get|post|request))?|http\.get|https\.get|https\.request)\s*\(\s*(?!['\"`])")),
]

_SEVERITY_ORDER = {"HIGH": 0, "MEDIUM": 1, "INFO": 2}


def _iter_source_files(root: Path, exts: set[str], max_files: int = 600) -> list[Path]:
    if root.is_file():
        return [root] if root.suffix.lower() in exts else []
    found: list[Path] = []
    for cur, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS)
        for fname in sorted(files):
            low = fname.lower()
            if low.endswith((".min.js", ".bundle.js", ".min.css")):
                continue
            p = Path(cur) / fname
            if p.suffix.lower() in exts:
                found.append(p)
                if len(found) >= max_files:
                    return found
    return found


def _scan_wordpress(root: Path) -> tuple[list[str], list[tuple[str, str]]]:
    php_files = _iter_source_files(root, {".php", ".inc"})
    entrypoints: list[str] = []
    findings: list[tuple[str, str]] = []

    for fpath in php_files:
        rel = str(fpath.relative_to(root)) if root.is_dir() else str(fpath)
        try:
            text = fpath.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        lines = text.splitlines()
        has_cap = bool(re.search(r"\bcurrent_user_can\s*\(", text))
        has_nonce = bool(re.search(r"\b(?:wp_verify_nonce|check_ajax_referer|check_admin_referer)\s*\(", text))
        guard_tag = f"cap={'yes' if has_cap else 'NO'}, nonce={'yes' if has_nonce else 'NO'}"

        for idx, line in enumerate(lines, 1):
            for kind, pat in _WP_ENTRYPOINT_PATTERNS:
                m = pat.search(line)
                if not m:
                    continue
                if kind == "REST_ROUTE":
                    window = "\n".join(lines[idx - 1 : min(len(lines), idx + 25)])
                    perm_open = bool(re.search(r"permission_callback['\"]?\s*=>\s*['\"]?__return_true", window))
                    perm_missing = "permission_callback" not in window
                    perm_note = " [OPEN: __return_true]" if perm_open else (" [MISSING permission_callback]" if perm_missing else "")
                    entrypoints.append(f"- [REST] {rel}:{idx} `{m.group(1)}/{m.group(2)}`{perm_note}")
                    if perm_open or perm_missing:
                        findings.append(("HIGH", f"[WP_REST_PERMISSION] {rel}:{idx}: REST route `{m.group(1)}/{m.group(2)}`{perm_note}"))
                else:
                    entrypoints.append(f"- [{kind}] {rel}:{idx} `{m.group(1)}` ({guard_tag})")
                    if kind in ("UNAUTH_AJAX", "UNAUTH_ADMIN_POST"):
                        findings.append(("HIGH", f"[WP_{kind}] {rel}:{idx}: Unauthenticated handler `{m.group(1)}` ({guard_tag})"))
                    elif kind in ("AUTH_AJAX", "ADMIN_POST") and (not has_cap or not has_nonce):
                        findings.append(("MEDIUM", f"[WP_MISSING_GUARD] {rel}:{idx}: Handler `{m.group(1)}` in file with {guard_tag}"))

            for sev, rule_id, pat in _WP_SINK_PATTERNS:
                if pat.search(line):
                    findings.append((sev, f"[{rule_id}] {rel}:{idx}: {line.strip()[:140]}"))

    return entrypoints, findings


def _scan_npm(root: Path) -> tuple[list[str], list[tuple[str, str]]]:
    js_files = _iter_source_files(root, {".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx"})
    entrypoints: list[str] = []
    findings: list[tuple[str, str]] = []

    pkg_json = (root / "package.json") if root.is_dir() else (root.parent / "package.json")
    if pkg_json.exists():
        try:
            pkg = json.loads(pkg_json.read_text(encoding="utf-8", errors="replace"))
            if isinstance(pkg, dict):
                entrypoints.append(
                    f"- [PACKAGE] {pkg.get('name', '?')}@{pkg.get('version', '?')} "
                    f"main={pkg.get('main', 'none')} bin={pkg.get('bin', 'none')}"
                )
                scripts = pkg.get("scripts") if isinstance(pkg.get("scripts"), dict) else {}
                for hook in ("preinstall", "install", "postinstall"):
                    if hook in scripts:
                        findings.append(("HIGH", f"[NPM_LIFECYCLE_SCRIPT] package.json `{hook}`: {str(scripts[hook])[:140]}"))
        except Exception:
            pass

    for fpath in js_files:
        rel = str(fpath.relative_to(root)) if root.is_dir() else str(fpath)
        try:
            text = fpath.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        lines = text.splitlines()
        for idx, line in enumerate(lines, 1):
            if re.search(r"\b(?:app|router|fastify)\.(?:get|post|put|delete|patch|all|use)\s*\(", line):
                entrypoints.append(f"- [ROUTE] {rel}:{idx}: {line.strip()[:120]}")
            for sev, rule_id, pat in _JS_SINK_PATTERNS:
                if pat.search(line):
                    findings.append((sev, f"[{rule_id}] {rel}:{idx}: {line.strip()[:140]}"))
            # Flag dynamic bracket property assignment in loops/merges without __proto__ check in file
            if re.search(r"\w+\s*\[\s*\w+\s*\]\s*=", line) and "Object.hasOwn" not in text and "__proto__" not in text:
                ctx_window = " ".join(lines[max(0, idx - 3) : idx])
                if re.search(r"(?:merge|extend|assign|clone|deep|set|for\s*\()", f"{rel} {ctx_window}", re.IGNORECASE):
                    findings.append(("MEDIUM", f"[JS_DYNAMIC_PROP_ASSIGN] {rel}:{idx}: {line.strip()[:140]}"))

    return entrypoints, findings


def _run_optional_semgrep(root: Path, max_hits: int = 15) -> list[tuple[str, str]]:
    if not shutil.which("semgrep"):
        return []
    try:
        proc = subprocess.run(
            ["semgrep", "--config", "auto", "--json", "--quiet", str(root)],
            capture_output=True,
            text=True,
            timeout=45,
        )
        if not proc.stdout.strip():
            return []
        data = json.loads(proc.stdout)
        results = data.get("results") if isinstance(data, dict) else []
        out: list[tuple[str, str]] = []
        for item in (results or [])[:max_hits]:
            check_id = item.get("check_id", "semgrep")
            fpath = item.get("path", "")
            line = (item.get("start") or {}).get("line", 0)
            extra = item.get("extra") or {}
            sev_raw = str(extra.get("severity", "WARNING")).upper()
            sev = "HIGH" if sev_raw == "ERROR" else "MEDIUM"
            msg = str(extra.get("message", "")).replace("\n", " ")[:140]
            out.append((sev, f"[SEMGREP:{check_id}] {fpath}:{line}: {msg}"))
        return out
    except Exception:
        return []


def tool_audit_scan_code(
    path: str = ".",
    ecosystem: str = "auto",
    use_semgrep: bool = True,
    max_findings: int = 40,
) -> str:
    """Static white-box security scan of WordPress (PHP) and/or npm (JS/TS) source code."""
    root = Path(path).expanduser()
    if not root.exists():
        return f"ERROR: Path not found: {root}"

    eco = (ecosystem or "auto").strip().lower()
    if eco == "auto":
        has_php = bool(_iter_source_files(root, {".php"}, max_files=3))
        has_js = bool(_iter_source_files(root, {".js", ".mjs", ".cjs", ".ts"}, max_files=3)) or (
            root.is_dir() and (root / "package.json").exists()
        )
        if has_php and has_js:
            eco = "both"
        elif has_php:
            eco = "wordpress"
        elif has_js:
            eco = "npm"
        else:
            eco = "both"

    entrypoints: list[str] = []
    findings: list[tuple[str, str]] = []

    if eco in ("wordpress", "wp", "php", "both"):
        ep, fd = _scan_wordpress(root)
        entrypoints.extend(ep)
        findings.extend(fd)
    if eco in ("npm", "js", "ts", "node", "both"):
        ep, fd = _scan_npm(root)
        entrypoints.extend(ep)
        findings.extend(fd)

    semgrep_used = False
    if use_semgrep and shutil.which("semgrep"):
        semgrep_used = True
        findings.extend(_run_optional_semgrep(root))

    # Deduplicate and rank HIGH -> MEDIUM -> INFO
    seen: set[str] = set()
    unique_findings: list[tuple[str, str]] = []
    for sev, desc in findings:
        if desc not in seen:
            seen.add(desc)
            unique_findings.append((sev, desc))
    unique_findings.sort(key=lambda item: (_SEVERITY_ORDER.get(item[0], 9), item[1]))

    limit = min(max(int(max_findings), 5), 100)
    sections = [
        f"=== White-Box Static Security Audit ({eco}) : {root} ===",
        f"Summary: {len(entrypoints)} entrypoint(s), {len(unique_findings)} candidate sink(s)"
        + (" [semgrep=enabled]" if semgrep_used else " [semgrep=not installed]"),
    ]
    if entrypoints:
        sections.append("\n[Entrypoints / Attack Surface]")
        sections.extend(entrypoints[:25])
        if len(entrypoints) > 25:
            sections.append(f"... (+{len(entrypoints) - 25} more entrypoints)")

    sections.append("\n[Candidate Sinks — Inspect with read_file to Confirm or Rule Out False Positives]")
    if unique_findings:
        for sev, desc in unique_findings[:limit]:
            sections.append(f"- ({sev}) {desc}")
        if len(unique_findings) > limit:
            sections.append(f"... (+{len(unique_findings) - limit} more candidates)")
    else:
        sections.append("- No high-risk static sink patterns matched.")

    return _truncate("\n".join(sections))

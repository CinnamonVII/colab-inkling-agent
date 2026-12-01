"""Visual feedback loop: browser previews, Blender renders, remote screenshots, and UI artifacts."""

from __future__ import annotations

import base64
import mimetypes
import re
import shlex
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from .proc_ssh import tool_ssh_exec, tool_ssh_scp

MAX_IMAGE_BYTES = 15 * 1024 * 1024
MAX_ARTIFACTS = 64

_ARTIFACT_LOCK = threading.Lock()
_ARTIFACTS: dict[str, dict[str, Any]] = {}
_ARTIFACT_ORDER: list[str] = []
_PENDING_VISUALS: list[dict[str, str]] = []


def encode_image_data_url(image_or_path: str) -> str:
    """Convert an existing local image path into a base64 data URL (or return existing data URL)."""
    raw = (image_or_path or "").strip()
    if raw.startswith("data:image/"):
        return raw
    p = Path(raw).expanduser()
    if not p.exists() or p.is_dir():
        raise FileNotFoundError(f"Image file not found: {p}")
    size = p.stat().st_size
    if size > MAX_IMAGE_BYTES:
        raise ValueError(f"Image exceeds 15 MB limit ({size} bytes): {p}")
    mime, _ = mimetypes.guess_type(str(p))
    if not mime or not mime.startswith("image/"):
        ext_map = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
            ".gif": "image/gif",
        }
        mime = ext_map.get(p.suffix.lower())
    if not mime:
        raise ValueError(f"Unsupported image extension '{p.suffix}' for {p}")
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def register_visual_artifact(data_url: str, label: str = "Visual Feedback") -> dict[str, str]:
    """Store an image in the in-memory artifact cache and return its UI endpoint metadata."""
    match = re.match(r"^data:(image/[a-zA-Z0-9.+-]+);base64,(.+)$", data_url, re.DOTALL)
    if not match:
        raise ValueError("Invalid image data URL for artifact registration.")
    mime = match.group(1)
    raw_bytes = base64.b64decode(match.group(2))
    aid = uuid.uuid4().hex[:12]
    clean_label = (label or "Visual Feedback").replace("\n", " ").strip()[:120]

    with _ARTIFACT_LOCK:
        _ARTIFACTS[aid] = {
            "id": aid,
            "mime": mime,
            "bytes": raw_bytes,
            "label": clean_label,
            "created_at": time.time(),
        }
        _ARTIFACT_ORDER.append(aid)
        while len(_ARTIFACT_ORDER) > MAX_ARTIFACTS:
            old_id = _ARTIFACT_ORDER.pop(0)
            _ARTIFACTS.pop(old_id, None)

    return {
        "id": aid,
        "url": f"/api/artifact/{aid}",
        "label": clean_label,
        "data_url": data_url,
    }


def get_visual_artifact(artifact_id: str) -> dict[str, Any] | None:
    with _ARTIFACT_LOCK:
        item = _ARTIFACTS.get(artifact_id)
        return dict(item) if item is not None else None


def queue_visual_feedback(image_or_path: str, label: str = "") -> dict[str, str]:
    """Encode an image, register it for inline UI display, and queue it for the model's next step."""
    data_url = encode_image_data_url(image_or_path)
    if not label:
        label = Path(image_or_path).name if not image_or_path.startswith("data:") else "Visual Feedback"
    meta = register_visual_artifact(data_url, label=label)
    with _ARTIFACT_LOCK:
        _PENDING_VISUALS.append(meta)
    return meta


def pop_pending_visuals() -> list[dict[str, str]]:
    """Drain queued visual feedback artifacts (both data_url for LLM and /api/artifact URL for UI)."""
    with _ARTIFACT_LOCK:
        items = list(_PENDING_VISUALS)
        _PENDING_VISUALS.clear()
    return items


def pop_pending_images() -> list[str]:
    """Backwards-compatible helper returning only the base64 data URLs of queued visuals."""
    return [item["data_url"] for item in pop_pending_visuals()]


def _artifact_temp_path(prefix: str, suffix: str = ".png") -> Path:
    d = Path(tempfile.gettempdir()) / "inkling_visuals"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{prefix}_{uuid.uuid4().hex[:8]}{suffix}"


def _find_chromium_binary() -> str | None:
    for name in ("chromium", "chromium-browser", "google-chrome", "google-chrome-stable"):
        found = shutil.which(name)
        if found:
            return found
    return None


def tool_web_preview(
    url: str,
    viewport_width: int = 1280,
    viewport_height: int = 800,
    full_page: bool = False,
    wait_ms: int = 1000,
) -> str:
    """Render a live web URL in a headless browser, capture console errors + PNG, and attach visually."""
    target_url = (url or "").strip()
    if not target_url:
        return "ERROR: `url` is required."
    if not target_url.startswith(("http://", "https://", "file://")):
        target_url = "http://" + target_url

    vw = min(max(int(viewport_width), 320), 2560)
    vh = min(max(int(viewport_height), 240), 2560)
    wait = min(max(int(wait_ms), 0), 10000)
    out_png = _artifact_temp_path("web_preview", ".png")

    # Path 1: Playwright sync API (rich console + pageerror + DOM text + screenshot)
    try:
        from playwright.sync_api import sync_playwright  # type: ignore

        console_errors: list[str] = []
        page_errors: list[str] = []
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True)
            try:
                page = browser.new_page(viewport={"width": vw, "height": vh})
                page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
                page.on("pageerror", lambda exc: page_errors.append(str(exc)))
                resp = page.goto(target_url, wait_until="domcontentloaded", timeout=25000)
                if wait > 0:
                    page.wait_for_timeout(wait)
                title = page.title() or "(no title)"
                body_text = (page.inner_text("body") or "").strip()[:800]
                page.screenshot(path=str(out_png), full_page=bool(full_page))
                status_code = resp.status if resp is not None else "n/a"
            finally:
                browser.close()

        meta = queue_visual_feedback(str(out_png), label=f"Web Preview: {target_url}")
        parts = [
            f"OK: Captured visual web preview of `{target_url}` (status={status_code}, viewport={vw}x{vh}).",
            f"Title: {title}",
            f"Artifact: {meta['url']} (attached to next model step for visual inspection)",
        ]
        if page_errors:
            parts.append("Page Errors:\n- " + "\n- ".join(page_errors[:8]))
        if console_errors:
            parts.append("Console Errors:\n- " + "\n- ".join(console_errors[:8]))
        if body_text:
            parts.append(f"Visible Text Snippet:\n{body_text}")
        return "\n".join(parts)
    except ImportError:
        pass
    except Exception as pw_exc:
        # Fall through to CLI Chromium if Playwright launch failed (e.g. missing browser binary)
        pw_err = str(pw_exc)
    else:
        pw_err = ""

    # Path 2: Direct headless Chromium/Chrome CLI fallback
    chrome_bin = _find_chromium_binary()
    if chrome_bin:
        cmd = [
            chrome_bin,
            "--headless=new",
            "--no-sandbox",
            "--disable-gpu",
            f"--window-size={vw},{vh}",
            f"--screenshot={out_png}",
            target_url,
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            if out_png.exists() and out_png.stat().st_size > 0:
                meta = queue_visual_feedback(str(out_png), label=f"Web Preview: {target_url}")
                return (
                    f"OK: Captured headless browser preview of `{target_url}` ({vw}x{vh}, exit={proc.returncode}).\n"
                    f"Artifact: {meta['url']} (attached for visual inspection on the next step)"
                )
            err_tail = (proc.stderr or proc.stdout).strip()[:400]
            return f"ERROR: Headless browser did not produce screenshot (exit={proc.returncode}): {err_tail}"
        except Exception as exc:
            return f"ERROR running headless browser `{chrome_bin}`: {exc}"

    extra = f" (Playwright error: {pw_err})" if pw_err else ""
    return (
        f"ERROR: No headless browser available for `web_preview`{extra}. "
        "Install Playwright (`pip install playwright && playwright install chromium`) or chromium."
    )


def _parse_resolution(resolution: str) -> tuple[int, int]:
    m = re.match(r"^\s*(\d{2,4})\s*[xX]\s*(\d{2,4})\s*$", str(resolution or "960x540"))
    if not m:
        return 960, 540
    return min(max(int(m.group(1)), 128), 3840), min(max(int(m.group(2)), 128), 2160)


def tool_render_blender_preview(
    blend_path: str = "",
    script_code: str = "",
    host: str = "",
    engine: str = "EEVEE",
    resolution: str = "960x540",
    samples: int = 16,
    frame: int = 1,
) -> str:
    """Render a Blender `.blend` file or `bpy` script (locally or on an SSH host) and attach PNG visually."""
    if not blend_path.strip() and not script_code.strip():
        return "ERROR: Provide either `blend_path` or `script_code`."

    res_x, res_y = _parse_resolution(resolution)
    clamped_samples = min(max(int(samples), 1), 256)
    frame_num = int(frame)
    engine_norm = (engine or "EEVEE").strip().upper()
    out_png = _artifact_temp_path("blender_render", ".png")

    driver_py = (
        "import bpy, os\n"
        + (script_code + "\n" if script_code.strip() else "")
        + "scene = bpy.context.scene\n"
        + f"scene.render.resolution_x = {res_x}\n"
        + f"scene.render.resolution_y = {res_y}\n"
        + "scene.render.resolution_percentage = 100\n"
        + "scene.render.image_settings.file_format = 'PNG'\n"
        + f"scene.frame_set({frame_num})\n"
        + (
            "if 'CYCLES' in '"
            + engine_norm
            + "':\n"
            + "    scene.render.engine = 'CYCLES'\n"
            + f"    scene.cycles.samples = {clamped_samples}\n"
            + "else:\n"
            + "    for eng in ('BLENDER_EEVEE_NEXT', 'BLENDER_EEVEE', 'CYCLES'):\n"
            + "        try:\n"
            + "            scene.render.engine = eng\n"
            + "            break\n"
            + "        except Exception:\n"
            + "            continue\n"
        )
        + "out_path = os.environ['INKLING_BLENDER_OUT']\n"
        + "scene.render.filepath = out_path\n"
        + "bpy.ops.render.render(write_still=True)\n"
    )

    if host.strip():
        remote_tag = uuid.uuid4().hex[:8]
        remote_script = f"/tmp/inkling_render_{remote_tag}.py"
        remote_png = f"/tmp/inkling_render_{remote_tag}.png"
        local_script = _artifact_temp_path("blender_driver", ".py")
        local_script.write_text(driver_py, encoding="utf-8")
        try:
            up = tool_ssh_scp(str(local_script), remote_script, host=host.strip(), direction="upload")
            if up.startswith("ERROR"):
                return f"ERROR uploading Blender render script to {host}: {up}"

            blend_arg = shlex.quote(blend_path.strip()) if blend_path.strip() else ""
            cmd = (
                f"INKLING_BLENDER_OUT={shlex.quote(remote_png)} "
                f"blender -b {blend_arg} --python {shlex.quote(remote_script)}"
            )
            run_out = tool_ssh_exec(host=host.strip(), command=cmd, timeout=180)
            dl = tool_ssh_scp(str(out_png), remote_png, host=host.strip(), direction="download")
            # Best-effort cleanup of remote temp files
            tool_ssh_exec(
                host=host.strip(),
                command=f"rm -f {shlex.quote(remote_script)} {shlex.quote(remote_png)}",
                timeout=15,
            )
            if dl.startswith("ERROR") or not out_png.exists():
                return f"ERROR rendering Blender preview on `{host}`:\n{run_out}\n{dl}"

            label = f"Blender Render ({host}): {Path(blend_path).name if blend_path else 'bpy script'}"
            meta = queue_visual_feedback(str(out_png), label=label)
            return (
                f"OK: Rendered Blender preview on `{host}` ({res_x}x{res_y}, frame={frame_num}).\n"
                f"Artifact: {meta['url']} (attached for visual inspection on the next step)\n"
                f"{run_out[:600]}"
            )
        finally:
            if local_script.exists():
                local_script.unlink(missing_ok=True)

    blender_bin = shutil.which("blender")
    if not blender_bin:
        return (
            "ERROR: `blender` is not installed locally in Colab. "
            "Pass `host='deck'` (or another configured SSH host with Blender) to render remotely and inspect visually."
        )

    local_script = _artifact_temp_path("blender_driver", ".py")
    local_script.write_text(driver_py, encoding="utf-8")
    try:
        cmd = [blender_bin, "-b"]
        if blend_path.strip():
            cmd.append(str(Path(blend_path).expanduser()))
        cmd.extend(["--python", str(local_script)])
        env = dict(**__import__("os").environ)
        env["INKLING_BLENDER_OUT"] = str(out_png)
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=180)
        if proc.returncode != 0 or not out_png.exists():
            err = (proc.stderr or proc.stdout).strip()[:800]
            return f"ERROR: Local Blender render failed (exit={proc.returncode}): {err}"
        label = f"Blender Render: {Path(blend_path).name if blend_path else 'bpy script'}"
        meta = queue_visual_feedback(str(out_png), label=label)
        return (
            f"OK: Rendered local Blender preview ({res_x}x{res_y}, frame={frame_num}).\n"
            f"Artifact: {meta['url']} (attached for visual inspection on the next step)"
        )
    except Exception as exc:
        return f"ERROR running local Blender render: {exc}"
    finally:
        if local_script.exists():
            local_script.unlink(missing_ok=True)


def tool_ssh_screenshot(host: str, remote_path: str = "", display: str = ":0") -> str:
    """Fetch a remote image or capture a remote desktop screenshot over SSH and attach it visually."""
    h = (host or "").strip()
    if not h:
        return "ERROR: `host` is required."
    local_png = _artifact_temp_path("ssh_shot", Path(remote_path).suffix if remote_path.strip() else ".png")

    if remote_path.strip():
        dl = tool_ssh_scp(str(local_png), remote_path.strip(), host=h, direction="download")
        if dl.startswith("ERROR") or not local_png.exists():
            return f"ERROR downloading remote image `{remote_path}` from `{h}`: {dl}"
        meta = queue_visual_feedback(str(local_png), label=f"Remote Image ({h}): {Path(remote_path).name}")
        return (
            f"OK: Downloaded `{h}:{remote_path}` and attached visually.\n"
            f"Artifact: {meta['url']} (attached for visual inspection on the next step)"
        )

    remote_tmp = f"/tmp/inkling_shot_{uuid.uuid4().hex[:8]}.png"
    capture_cmd = (
        f"DISPLAY={shlex.quote(display)} WAYLAND_DISPLAY=${{WAYLAND_DISPLAY:-wayland-0}} "
        f"XDG_RUNTIME_DIR=${{XDG_RUNTIME_DIR:-/run/user/$(id -u)}} "
        "sh -c '"
        f"if command -v spectacle >/dev/null 2>&1; then spectacle -b -f -n -o {shlex.quote(remote_tmp)}; "
        f"elif command -v grim >/dev/null 2>&1; then grim {shlex.quote(remote_tmp)}; "
        f"elif command -v scrot >/dev/null 2>&1; then scrot {shlex.quote(remote_tmp)}; "
        f"elif command -v import >/dev/null 2>&1; then import -window root {shlex.quote(remote_tmp)}; "
        "else echo NO_SCREENSHOT_TOOL >&2; exit 127; fi'"
    )
    run_out = tool_ssh_exec(host=h, command=capture_cmd, timeout=30)
    dl = tool_ssh_scp(str(local_png), remote_tmp, host=h, direction="download")
    tool_ssh_exec(host=h, command=f"rm -f {shlex.quote(remote_tmp)}", timeout=15)
    if dl.startswith("ERROR") or not local_png.exists():
        return f"ERROR capturing desktop screenshot on `{h}`:\n{run_out}\n{dl}"
    meta = queue_visual_feedback(str(local_png), label=f"Remote Screen ({h})")
    return (
        f"OK: Captured desktop screenshot from `{h}` and attached visually.\n"
        f"Artifact: {meta['url']} (attached for visual inspection on the next step)"
    )

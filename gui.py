#!/usr/bin/env python3
"""YouTube Video to Text — Local Web UI (synced with Google Colab version).

Runs a local FastAPI + HTML/CSS/JS interface in your browser using the
project's self-contained .venv, models/, tmp_audio/, and output/ folders.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import glob
import io
import logging
import os
import re
import shutil
import site
import socket
import subprocess
import sys
import threading
import time
import webbrowser
import zipfile
from datetime import datetime
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_DIR / "models"
TMP_AUDIO_DIR = PROJECT_DIR / "tmp_audio"
OUTPUT_DIR = PROJECT_DIR / "output"
COOKIE_PATH = TMP_AUDIO_DIR / "cookies.txt"
for _d in (MODELS_DIR, TMP_AUDIO_DIR, OUTPUT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Keep HuggingFace / CTranslate2 caches inside the project directory
os.environ.setdefault("HF_HOME", str(MODELS_DIR / "hf_cache"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ["HF_HUB_VERBOSITY"] = "error"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_XET_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TQDM_DISABLE"] = "0"
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)


def _register_cuda_libs() -> None:
    """Register nvidia-cublas-cu12 / nvidia-cudnn-cu12 libraries inside the venv."""
    if sys.platform == "win32":
        site_packages = Path(sys.prefix) / "Lib" / "site-packages"
        candidate_dirs = [
            site_packages / "nvidia" / "cublas" / "bin",
            site_packages / "nvidia" / "cudnn" / "bin",
            site_packages / "nvidia" / "cuda_runtime" / "bin",
        ]
        path_entries = os.environ.get("PATH", "").split(os.pathsep)
        for dll_dir in candidate_dirs:
            if dll_dir.is_dir():
                try:
                    os.add_dll_directory(str(dll_dir))
                except OSError:
                    pass
                dll_str = str(dll_dir)
                if dll_str not in path_entries:
                    path_entries.insert(0, dll_str)
        os.environ["PATH"] = os.pathsep.join(path_entries)
    else:
        search_roots = list(site.getsitepackages()) + [site.getusersitepackages()]
        patterns = [
            "nvidia/cublas/lib/libcublasLt.so.12",
            "nvidia/cublas/lib/libcublas.so.12",
            "nvidia/cudnn/lib/libcudnn.so.9",
            "nvidia/cudnn/lib/libcudnn_ops.so.9",
            "nvidia/cudnn/lib/libcudnn_cnn.so.9",
        ]
        for root in search_roots:
            for pat in patterns:
                for so_path in sorted(glob.glob(os.path.join(root, pat))):
                    try:
                        ctypes.CDLL(so_path, mode=ctypes.RTLD_GLOBAL)
                    except OSError:
                        pass


_register_cuda_libs()

import ctranslate2  # noqa: E402
import imageio_ffmpeg  # noqa: E402
import numpy as np  # noqa: E402
import uvicorn  # noqa: E402
import yt_dlp  # noqa: E402
from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse  # noqa: E402
from faster_whisper import WhisperModel  # noqa: E402

logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub.utils._http").setLevel(logging.ERROR)

FFMPEG_EXE = shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()


def detect_gpu_name() -> str | None:
    try:
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
            creationflags=creationflags,
        ).strip()
        if out:
            return out.splitlines()[0].strip()
    except Exception:
        pass
    try:
        if ctranslate2.get_cuda_device_count() > 0:
            return "CUDA GPU"
    except Exception:
        pass
    return None


GPU_NAME = detect_gpu_name()

MODEL_CACHE: dict = {"key": None, "model": None}
STATE_LOCK = threading.Lock()
CANCEL_EVENT = threading.Event()
WORKER_THREAD: threading.Thread | None = None

JOB_STATE: dict = {
    "running": False,
    "status": "idle",        # idle | running | done | stopped | error
    "message": "",
    "progress": 0.0,
    "eta": "",
    "current": 0,
    "total": 0,
    "logs": [],
    "files": [],
}


def sanitize_filename(name: str, max_len: int = 120) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip().strip(".")
    cleaned = re.sub(r"\s+", " ", cleaned)
    return (cleaned[:max_len].rstrip(" .") if len(cleaned) > max_len else cleaned) or "video"


def fmt_hms(seconds: float) -> str:
    total = max(0, int(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"


def fmt_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def set_state(**kwargs) -> None:
    with STATE_LOCK:
        JOB_STATE.update(kwargs)


def add_log(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    with STATE_LOCK:
        JOB_STATE["logs"].append(f"[{ts}] {msg}")


def list_output_files() -> list[dict]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = sorted(
        (p for p in OUTPUT_DIR.iterdir() if p.is_file() and p.suffix.lower() != ".zip"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return [{"name": p.name, "size": fmt_size(p.stat().st_size)} for p in paths]


def fmt_eta(seconds: float | int | None) -> str:
    if seconds is None or seconds <= 0 or seconds > 86400:
        return ""
    s = int(round(seconds))
    if s < 60:
        return f"~{s}s"
    m, sec = divmod(s, 60)
    if m < 60:
        return f"~{m}m {sec:02d}s"
    h, m = divmod(m, 60)
    return f"~{h}h {m:02d}m"


def get_model(model_name: str) -> tuple[WhisperModel, str, str]:
    cuda_ok = False
    try:
        cuda_ok = ctranslate2.get_cuda_device_count() > 0
    except Exception:
        cuda_ok = False
    device = "cuda" if cuda_ok else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    key = (model_name, device, compute_type)
    if MODEL_CACHE["key"] != key or MODEL_CACHE["model"] is None:
        model_source = model_name
        try:
            from faster_whisper.utils import _MODELS
            from huggingface_hub import snapshot_download
            from tqdm import tqdm as _PlainTqdm

            repo_id = _MODELS.get(model_name)
            if repo_id:
                class _SilentModelTqdm(_PlainTqdm):
                    def __init__(self, *args, **kwargs):
                        kwargs["file"] = io.StringIO()
                        kwargs["disable"] = False
                        self._t0 = time.perf_counter()
                        super().__init__(*args, **kwargs)

                    def update(self, n=1):
                        res = super().update(n)
                        if self.total and self.total >= 1_000_000:
                            pct = min(100.0, (self.n / self.total) * 100.0)
                            elapsed = time.perf_counter() - self._t0
                            eta_s = None
                            if elapsed > 0.3 and self.n > 0:
                                rate = self.n / elapsed
                                eta_s = max(0.0, (self.total - self.n) / rate)
                            set_state(
                                progress=round(pct, 1),
                                eta=fmt_eta(eta_s),
                                message=f"Downloading model ({model_name})...",
                            )
                        return res

                set_state(progress=0.0, eta="", message=f"Downloading model ({model_name})...")
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    model_source = snapshot_download(
                        repo_id,
                        cache_dir=str(MODELS_DIR),
                        allow_patterns=[
                            "config.json",
                            "preprocessor_config.json",
                            "model.bin",
                            "tokenizer.json",
                            "vocabulary.*",
                        ],
                        tqdm_class=_SilentModelTqdm,
                    )
        except Exception:
            model_source = model_name

        set_state(progress=100.0, eta="", message=f"Loading model ({model_name})...")
        MODEL_CACHE["model"] = WhisperModel(
            model_source,
            device=device,
            compute_type=compute_type,
            download_root=str(MODELS_DIR),
        )
        MODEL_CACHE["key"] = key
    return MODEL_CACHE["model"], device, compute_type


def _is_playlist_url(url: str) -> bool:
    from urllib.parse import parse_qs, urlparse

    parsed = urlparse(url)
    path = parsed.path.lower()
    qs = parse_qs(parsed.query)
    if "v" in qs or "youtu.be" in parsed.netloc.lower() or "/shorts/" in path:
        return False
    return "/playlist" in path or "list" in qs


def expand_entries(urls: list[str], cookie_path: str | None) -> list[dict]:
    entries: list[dict] = []
    for url in urls:
        if CANCEL_EVENT.is_set():
            raise InterruptedError("Stopped by user")
        opts: dict = {
            "quiet": True,
            "no_warnings": True,
            "extract_flat": "in_playlist",
            "noplaylist": not _is_playlist_url(url),
        }
        if cookie_path:
            opts["cookiefile"] = cookie_path
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=False)
        if not info:
            continue
        if info.get("_type") == "playlist" and info.get("entries"):
            for item in info["entries"]:
                if not item:
                    continue
                vurl = item.get("url") or item.get("webpage_url")
                if vurl and not vurl.startswith("http"):
                    vurl = f"https://www.youtube.com/watch?v={vurl}"
                entries.append(
                    {"url": vurl, "id": item.get("id") or "unknown", "title": item.get("title") or "video"}
                )
        else:
            entries.append(
                {
                    "url": info.get("webpage_url") or url,
                    "id": info.get("id") or "unknown",
                    "title": info.get("title") or "video",
                }
            )
    return entries


def download_audio(
    video_url: str,
    video_id: str,
    cookie_path: str | None,
    idx: int,
    total: int,
    display_title: str,
) -> tuple[Path, str, str]:
    safe_id = sanitize_filename(video_id)
    outtmpl = str(TMP_AUDIO_DIR / f"{safe_id}.%(ext)s")

    def _progress_hook(d: dict) -> None:
        if CANCEL_EVENT.is_set():
            raise InterruptedError("Stopped by user")
        st = d.get("status")
        if st == "downloading":
            total_b = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            done_b = d.get("downloaded_bytes") or 0
            if total_b > 0:
                pct = min(100.0, (done_b / total_b) * 100.0)
                set_state(
                    progress=round(pct, 1),
                    eta=fmt_eta(d.get("eta")),
                    message=f"[{idx}/{total}] Downloading: {display_title}",
                )
        elif st == "finished":
            set_state(progress=100.0, eta="", message=f"[{idx}/{total}] Preparing audio: {display_title}")

    client_profiles: list[list[str] | None] = [
        None,
        None,
        ["mweb", "web"],
    ]

    last_err: Exception | None = None
    for attempt, clients in enumerate(client_profiles, start=1):
        if CANCEL_EVENT.is_set():
            raise InterruptedError("Stopped by user")

        for old_f in TMP_AUDIO_DIR.glob(f"{safe_id}.*"):
            old_f.unlink(missing_ok=True)

        opts: dict = {
            "format": "bestaudio/best",
            "outtmpl": outtmpl,
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
            "retries": 3,
            "fragment_retries": 3,
            "ffmpeg_location": FFMPEG_EXE,
            "progress_hooks": [_progress_hook],
        }
        if cookie_path:
            opts["cookiefile"] = cookie_path
        elif clients:
            opts["extractor_args"] = {"youtube": {"player_client": clients}}

        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(video_url, download=True)
                vid = info.get("id") or video_id
                title = info.get("title") or vid
            matches = [
                p for p in sorted(TMP_AUDIO_DIR.glob(f"{safe_id}.*"))
                if not p.name.endswith(".part")
            ]
            if not matches:
                raise FileNotFoundError(f"Audio file not found: {video_url}")
            return matches[0], vid, title
        except InterruptedError:
            raise
        except Exception as exc:
            last_err = exc
            err_text = str(exc).lower()
            is_403 = "403" in err_text or "forbidden" in err_text
            if is_403 and attempt < len(client_profiles):
                add_log(
                    f"[{idx}/{total}] HTTP 403, retrying ({attempt + 1}/{len(client_profiles)})..."
                )
                set_state(
                    progress=0.0,
                    eta="",
                    message=f"[{idx}/{total}] HTTP 403, retrying ({attempt + 1}/{len(client_profiles)})...",
                )
                for _ in range(10):
                    if CANCEL_EVENT.is_set():
                        raise InterruptedError("Stopped by user")
                    time.sleep(0.2)
                continue
            raise

    assert last_err is not None
    raise last_err


def load_audio_pcm(audio_path: Path) -> np.ndarray:
    """Decode audio directly with ffmpeg to 16kHz mono float32 PCM (avoids PyAV issues)."""
    cmd = [
        FFMPEG_EXE,
        "-nostdin",
        "-threads",
        "0",
        "-i",
        str(audio_path),
        "-f",
        "f32le",
        "-ac",
        "1",
        "-acodec",
        "pcm_f32le",
        "-ar",
        "16000",
        "pipe:1",
    ]
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, creationflags=creationflags)
    return np.frombuffer(out, np.float32)


def write_outputs(segments: list[tuple[float, float, str]], base_name: str, with_timestamps: bool) -> list[Path]:
    if with_timestamps:
        ts_path = OUTPUT_DIR / f"{base_name}_timestamps.txt"
        ts_path.write_text(
            "\n".join(f"[{fmt_hms(s)} -> {fmt_hms(e)}] {t}" for s, e, t in segments) + "\n",
            encoding="utf-8",
        )
        return [ts_path]
    plain_path = OUTPUT_DIR / f"{base_name}.txt"
    plain_path.write_text("\n".join(t for _, _, t in segments) + "\n", encoding="utf-8")
    return [plain_path]


def run_worker(urls: list[str], model_name: str, language: str | None, with_timestamps: bool, cookie_path: str | None) -> None:
    produced: list[Path] = []
    ok_count = 0
    err_count = 0
    try:
        set_state(status="running", message=f"Resolving {len(urls)} URL(s)...", progress=0.0, current=0, total=0)
        add_log(f"Resolving {len(urls)} URL(s)...")
        entries = expand_entries(urls, cookie_path)
        if not entries:
            add_log("No valid videos found.")
            set_state(running=False, status="error", message="No valid videos found.", progress=0.0)
            return

        total = len(entries)
        set_state(total=total, message=f"Preparing model: {model_name}...", progress=0.0)
        add_log(f"Found {total} video(s). Preparing model: {model_name}")
        model, device, compute_type = get_model(model_name)
        add_log(f"Model ready ({model_name} · {device}/{compute_type})")

        for idx, entry in enumerate(entries, start=1):
            if CANCEL_EVENT.is_set():
                raise InterruptedError("Stopped by user")

            vurl, vid, title = entry["url"], entry["id"], entry["title"]
            set_state(current=idx, message=f"[{idx}/{total}] Downloading: {title}", progress=0.0)
            add_log(f"[{idx}/{total}] Downloading: {title}")

            audio_path: Path | None = None
            t0 = time.perf_counter()
            try:
                audio_path, actual_id, actual_title = download_audio(vurl, vid, cookie_path, idx, total, title)
                if CANCEL_EVENT.is_set():
                    raise InterruptedError("Stopped by user")

                base_name = sanitize_filename(f"{actual_title} [{actual_id}]")
                set_state(message=f"[{idx}/{total}] Transcribing: {actual_title}", progress=0.0, eta="")
                add_log(f"[{idx}/{total}] Transcribing: {actual_title}")

                audio_pcm = load_audio_pcm(audio_path)
                t_tr = time.perf_counter()
                segs_gen, info = model.transcribe(audio_pcm, language=language, beam_size=5, vad_filter=True)
                duration = getattr(info, "duration", 0.0) or 0.0
                segments: list[tuple[float, float, str]] = []
                for seg in segs_gen:
                    if CANCEL_EVENT.is_set():
                        raise InterruptedError("Stopped by user")
                    txt = seg.text.strip()
                    if txt:
                        segments.append((seg.start, seg.end, txt))
                    if duration > 0:
                        frac = min(1.0, seg.end / duration)
                        pct = frac * 100.0
                        eta_s = None
                        elapsed_tr = time.perf_counter() - t_tr
                        if frac >= 0.02 and elapsed_tr > 0.3:
                            eta_s = max(0.0, elapsed_tr * (1.0 - frac) / frac)
                        set_state(
                            progress=round(pct, 1),
                            eta=fmt_eta(eta_s),
                            message=f"[{idx}/{total}] Transcribing: {actual_title}",
                        )

                written = write_outputs(segments, base_name, with_timestamps=with_timestamps)
                produced.extend(written)
                elapsed = time.perf_counter() - t0
                ok_count += 1
                add_log(
                    f"[{idx}/{total}] Done ({elapsed:.1f}s · {info.language} {info.language_probability * 100:.0f}%)"
                )
                set_state(files=list_output_files(), progress=100.0)
            except InterruptedError:
                raise
            except Exception as exc:
                err_count += 1
                add_log(f"[{idx}/{total}] ERROR ({vurl}): {exc}")
            finally:
                if audio_path and audio_path.is_file():
                    try:
                        audio_path.unlink()
                    except OSError:
                        pass

        final_msg = f"Completed — {ok_count} succeeded" + (f", {err_count} failed" if err_count else "")
        add_log(final_msg)
        set_state(
            running=False,
            status="done" if err_count == 0 else "error",
            message=final_msg,
            progress=100.0 if ok_count > 0 else 0.0,
            files=list_output_files(),
        )
    except InterruptedError:
        add_log("Stopped by user.")
        set_state(
            running=False,
            status="stopped",
            message=f"Stopped — {ok_count} completed",
            files=list_output_files(),
        )
    except Exception as exc:
        add_log(f"FATAL: {exc}")
        set_state(running=False, status="error", message=f"Error: {exc}")


HTML_APP = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>YouTube Video to Text</title>
<style>
  :root {
    --bg: #1e1e1e;
    --bar: #222222;
    --input: #141414;
    --control: #2a2a2a;
    --control-hover: #333333;
    --border: #262626;
    --border-strong: #3a3a3a;
    --text: #d4d4d4;
    --muted: #8c8c8c;
    --dim: #626262;
    --accent: #5a5a5a;
    --accent-hover: #6e6e6e;
    --green: #3fb950;
    --red: #e5484d;
    --amber: #e5a00d;
    --radius: 6px;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    height: 100%;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    font-size: 16px;
    line-height: 1.45;
    -webkit-font-smoothing: antialiased;
    overflow: hidden;
  }

  .app {
    height: 100dvh;
    width: 100%;
    display: flex;
    flex-direction: column;
  }

  /* Flat Utility Header Bar */
  .header {
    height: 52px;
    background: var(--bar);
    padding: 0 18px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    min-width: 0;
    flex-shrink: 0;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 18px;
    font-weight: 600;
    letter-spacing: -0.01em;
    color: var(--text);
    user-select: none;
  }
  .brand-icon {
    width: 24px;
    height: 24px;
    display: grid;
    place-items: center;
    color: var(--text);
  }
  .brand-icon svg {
    stroke: var(--text);
    width: 20px;
    height: 20px;
  }
  .hw-badge {
    font-family: 'Cascadia Code', Consolas, monospace;
    font-size: 14px;
    font-weight: 500;
    color: var(--muted);
    display: inline-flex;
    align-items: center;
    gap: 7px;
    min-width: 0;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    user-select: none;
  }
  .hw-badge.gpu .dot { background: var(--green); }
  .hw-badge.cpu .dot { background: var(--amber); }
  .dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--muted);
  }

  /* Edge-to-Edge Split-Pane Workbench */
  .main {
    flex: 1;
    min-height: 0;
    min-width: 0;
    display: grid;
    grid-template-columns: minmax(0, 1.05fr) minmax(0, 0.95fr);
  }

  .left-col {
    min-height: 0;
    min-width: 0;
    display: grid;
    grid-template-rows: minmax(365px, calc(50% + 44px)) minmax(0, 1fr);
  }
  .left-col > .panel:first-child {
    padding-bottom: 9px;
    padding-right: 9px;
    overflow: visible;
    z-index: 20;
  }
  .left-col > .panel:last-child {
    padding-top: 9px;
    padding-right: 9px;
  }
  .main > .panel {
    padding-left: 9px;
  }

  .panel {
    background: var(--bg);
    padding: 18px;
    display: flex;
    flex-direction: column;
    gap: 12px;
    min-height: 0;
    min-width: 0;
    overflow: hidden;
  }

  .panel-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex-shrink: 0;
  }
  .panel-title {
    font-size: 16px;
    font-weight: 600;
    color: var(--text);
    display: inline-flex;
    align-items: center;
    gap: 7px;
    user-select: none;
  }
  .pill-count {
    font-family: 'Cascadia Code', Consolas, monospace;
    font-size: 14px;
    font-weight: 500;
    color: var(--muted);
  }
  .pill-count::before { content: "("; }
  .pill-count::after { content: ")"; }

  .field-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 6px;
  }
  .label {
    font-size: 14.5px;
    font-weight: 600;
    color: var(--muted);
    user-select: none;
  }
  .url-meta {
    display: flex;
    align-items: center;
    gap: 10px;
    font-family: 'Cascadia Code', Consolas, monospace;
    font-size: 13.5px;
    color: var(--dim);
  }
  .link-btn {
    background: none;
    border: none;
    color: var(--muted);
    font-family: inherit;
    font-size: 14px;
    cursor: pointer;
    padding: 3px 7px;
    border-radius: 4px;
  }
  .link-btn:hover { background: var(--control); color: var(--text); }

  .urls-wrap {
    flex: 1;
    min-height: 80px;
    display: flex;
    flex-direction: column;
  }
  textarea {
    flex: 1;
    width: 100%;
    resize: none;
    background: var(--input);
    color: var(--text);
    border: 1px solid transparent;
    border-radius: var(--radius);
    padding: 12px 13px;
    font-family: 'Cascadia Code', Consolas, monospace;
    font-size: 15px;
    line-height: 1.55;
    outline: none;
  }
  textarea::placeholder { color: var(--dim); }
  textarea:focus { border-color: var(--border-strong); }

  /* Controls grid */
  .controls-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
    flex-shrink: 0;
  }

  /* Flat Custom Dropdown */
  .dd {
    position: relative;
    user-select: none;
  }
  .dd-trigger {
    width: 100%;
    height: 42px;
    background: var(--control);
    border: 1px solid transparent;
    border-radius: var(--radius);
    color: var(--text);
    padding: 0 12px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 15.5px;
    font-weight: 500;
    cursor: pointer;
  }
  .dd-trigger:hover { background: var(--control-hover); }
  .dd.open .dd-trigger { border-color: var(--border-strong); }
  .dd-chevron {
    width: 16px;
    height: 16px;
    color: var(--muted);
    transition: transform 0.14s ease;
    flex-shrink: 0;
  }
  .dd.open .dd-chevron { transform: rotate(180deg); }
  .dd-menu {
    position: absolute;
    left: 0;
    right: 0;
    top: calc(100% + 4px);
    bottom: auto;
    background: #1d1d1d;
    border: 1px solid var(--border-strong);
    border-radius: var(--radius);
    padding: 4px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.55);
    z-index: 50;
    display: none;
    max-height: 290px;
    overflow-y: auto;
  }
  .dd.open .dd-menu { display: block; }
  .dd-item {
    padding: 8px 11px;
    border-radius: 4px;
    font-size: 15px;
    color: var(--text);
    cursor: pointer;
    display: flex;
    align-items: center;
    justify-content: space-between;
  }
  .dd-item:hover { background: #2a2a2a; }
  .dd-item.active { background: #2e2e2e; color: #e2e2e2; font-weight: 600; }

  /* Row for Timestamps toggle + Cookies picker */
  .extras-row {
    display: grid;
    grid-template-columns: auto 1fr;
    gap: 10px;
    align-items: stretch;
    flex-shrink: 0;
  }

  .toggle-card {
    height: 42px;
    background: var(--control);
    border: none;
    border-radius: var(--radius);
    padding: 0 13px;
    display: inline-flex;
    align-items: center;
    gap: 10px;
    cursor: pointer;
    user-select: none;
  }
  .toggle-card:hover { background: var(--control-hover); }
  .toggle-label { font-size: 15px; font-weight: 500; color: var(--text); }
  .switch {
    width: 30px;
    height: 16px;
    border-radius: 3px;
    background: #3a3a3a;
    position: relative;
    transition: background 0.14s;
    flex-shrink: 0;
  }
  .switch::after {
    content: "";
    position: absolute;
    top: 2px;
    left: 2px;
    width: 12px;
    height: 12px;
    border-radius: 2px;
    background: #e5e5e5;
    transition: transform 0.14s;
  }
  .toggle-card.on .switch { background: #c8c8c8; }
  .toggle-card.on .switch::after { transform: translateX(14px); background: #141414; }

  .cookie-pill {
    height: 42px;
    background: var(--control);
    border: 1px solid transparent;
    border-radius: var(--radius);
    padding: 0 13px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    cursor: pointer;
    user-select: none;
    min-width: 0;
  }
  .cookie-pill:hover { background: var(--control-hover); }
  .cookie-pill.attached { border-color: var(--border-strong); }
  .cookie-text {
    font-size: 15px;
    color: var(--muted);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .cookie-pill.attached .cookie-text { color: #d4d4d4; font-weight: 500; }
  .cookie-clear {
    background: none;
    border: none;
    color: var(--muted);
    font-size: 16px;
    line-height: 1;
    cursor: pointer;
    padding: 2px 4px;
    border-radius: 3px;
    display: none;
  }
  .cookie-pill.attached .cookie-clear { display: inline-block; }
  .cookie-clear:hover { color: var(--text); background: #333; }

  /* Solid Flat Action Buttons */
  .actions {
    display: flex;
    gap: 10px;
    flex-shrink: 0;
  }
  .btn-primary {
    flex: 1;
    height: 44px;
    border: none;
    border-radius: var(--radius);
    background: #238636;
    color: #f0f0f0;
    font-size: 16px;
    font-weight: 600;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 8px;
    user-select: none;
  }
  .btn-primary:hover:not(:disabled) { background: #2ea043; }
  .btn-primary:disabled { opacity: 0.45; cursor: not-allowed; }

  .btn-stop {
    flex: 1;
    height: 44px;
    border: none;
    border-radius: var(--radius);
    background: #3d1c1e;
    color: #f8a1a4;
    font-size: 16px;
    font-weight: 600;
    cursor: pointer;
    display: none;
    align-items: center;
    justify-content: center;
    gap: 8px;
    user-select: none;
  }
  .btn-stop.visible { display: inline-flex; }
  .btn-stop:hover { background: #4d2225; }

  .zip-btn {
    display: none;
    align-items: center;
    gap: 6px;
    background: var(--control);
    color: var(--text);
    border: none;
    border-radius: 5px;
    padding: 6px 11px;
    font-size: 14px;
    font-weight: 500;
    text-decoration: none;
    cursor: pointer;
  }
  .zip-btn.visible { display: inline-flex; }
  .zip-btn:hover { background: var(--control-hover); }

  .progress-wrap {
    display: none;
    flex-direction: column;
    gap: 6px;
    background: var(--input);
    border: none;
    border-radius: var(--radius);
    padding: 10px 12px;
    flex-shrink: 0;
  }
  .progress-wrap.visible { display: flex; }
  .progress-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    font-size: 14.5px;
  }
  .progress-msg {
    color: var(--text);
    font-weight: 500;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .progress-msg.done { color: var(--green); }
  .progress-msg.error { color: var(--red); }
  .progress-msg.stopped { color: var(--amber); }
  .progress-pct {
    font-family: 'Cascadia Code', Consolas, monospace;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
    font-weight: 600;
    flex-shrink: 0;
  }
  .bar-track {
    height: 4px;
    background: #262626;
    border-radius: 2px;
    overflow: hidden;
  }
  .bar-fill {
    height: 100%;
    width: 0%;
    background: var(--green);
    transition: width 0.2s ease;
  }
  .bar-fill.done { background: var(--green); }
  .bar-fill.error { background: var(--red); }

  .file-list {
    flex: 1;
    min-height: 0;
    min-width: 0;
    overflow-y: auto;
    overflow-x: hidden;
    background: var(--input);
    border: none;
    border-radius: var(--radius);
    padding: 6px;
    display: flex;
    flex-direction: column;
    gap: 2px;
  }
  .empty-state {
    flex: 1;
    display: flex;
    align-items: center;
    justify-content: center;
    color: var(--dim);
    font-size: 15px;
    user-select: none;
  }

  .file-row {
    padding: 10px 12px;
    border-radius: 5px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    min-width: 0;
  }
  .file-row:hover { background: #1d1d1d; }
  .file-info { min-width: 0; flex: 1; overflow: hidden; }
  .file-name {
    font-size: 15px;
    font-weight: 500;
    color: var(--text);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .file-size {
    font-family: 'Cascadia Code', Consolas, monospace;
    font-size: 13.5px;
    color: var(--dim);
    margin-top: 2px;
  }
  .file-actions { display: flex; align-items: center; gap: 6px; flex-shrink: 0; }
  .toolbar-btn {
    background: transparent;
    border: none;
    color: #a8a8a8;
    border-radius: 5px;
    padding: 5px 9px;
    font-size: 13.5px;
    font-weight: 500;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 6px;
    user-select: none;
  }
  .toolbar-btn:hover { background: var(--control); color: var(--text); }

  .icon-btn {
    background: var(--control);
    border: none;
    color: var(--text);
    border-radius: 5px;
    padding: 6px 12px;
    font-size: 14px;
    font-weight: 500;
    cursor: pointer;
    text-decoration: none;
    display: inline-flex;
    align-items: center;
    gap: 5px;
    user-select: none;
  }
  .icon-btn:hover { background: var(--control-hover); }

  .log-box {
    flex: 1;
    min-height: 0;
    overflow-y: auto;
    background: var(--input);
    border: none;
    border-radius: var(--radius);
    padding: 12px 14px;
    font-family: 'Cascadia Code', Consolas, monospace;
    font-size: 14px;
    line-height: 1.55;
    color: #b8b8b8;
    white-space: pre-wrap;
    word-break: break-word;
  }
  .log-box:empty::before {
    content: "No logs yet";
    color: var(--dim);
  }

  /* Inline Read-Only Preview Pane inside Outputs */
  .preview-pane {
    display: none;
    flex: 1;
    min-height: 0;
    min-width: 0;
    flex-direction: column;
    gap: 12px;
  }
  .preview-pane.open { display: flex; }
  .preview-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    min-width: 0;
    flex-shrink: 0;
  }
  .preview-left {
    display: flex;
    align-items: center;
    gap: 10px;
    min-width: 0;
    flex: 1;
  }
  .preview-info { min-width: 0; flex: 1; }
  .preview-title {
    font-size: 15px;
    font-weight: 600;
    color: var(--text);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .preview-meta {
    font-family: 'Cascadia Code', Consolas, monospace;
    font-size: 12.5px;
    color: var(--dim);
    margin-top: 1px;
  }
  .preview-actions { display: flex; align-items: center; gap: 6px; flex-shrink: 0; }
  textarea.preview-body {
    flex: 1;
    min-height: 0;
    width: 100%;
    resize: none;
    background: var(--input);
    border: none;
    border-radius: var(--radius);
    padding: 14px 16px;
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    font-size: 15.5px;
    line-height: 1.7;
    color: #cecece;
    outline: none;
  }
  textarea.preview-body:focus { border: none; }
  .hidden { display: none !important; }

  /* Flat dark scrollbars */
  ::-webkit-scrollbar { width: 8px; height: 8px; }
  ::-webkit-scrollbar-track { background: transparent; }
  ::-webkit-scrollbar-thumb { background: #303030; border-radius: 3px; }
  ::-webkit-scrollbar-thumb:hover { background: #424242; }

  @media (max-width: 820px) {
    html, body { overflow: auto; }
    .app { height: auto; min-height: 100dvh; }
    .main { grid-template-columns: 1fr; }
    .left-col { grid-template-rows: auto auto; }
    .left-col > .panel:first-child, .left-col > .panel:last-child, .main > .panel { padding: 14px 18px; }
    .urls-wrap { height: 140px; }
    .file-list { min-height: 200px; }
    .log-box { min-height: 150px; }
  }
</style>
</head>
<body>
<div class="app">
  <header class="header">
    <div class="brand">
      <div class="brand-icon">
        <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2.3" stroke-linecap="round">
          <line x1="4" y1="10" x2="4" y2="14"/>
          <line x1="8" y1="6" x2="8" y2="18"/>
          <line x1="12" y1="3" x2="12" y2="21"/>
          <line x1="16" y1="7" x2="16" y2="17"/>
          <line x1="20" y1="10" x2="20" y2="14"/>
        </svg>
      </div>
      <span>YouTube Video to Text</span>
    </div>
    <div id="hwBadge" class="hw-badge __HW_CLASS__">
      <span class="dot"></span>
      <span>__HW_LABEL__</span>
    </div>
  </header>

  <main class="main">
    <!-- Left Column: Controls & Logs -->
    <div class="left-col">
      <section class="panel">
      <div class="urls-wrap">
        <div class="field-head">
          <span class="panel-title">YouTube URLs</span>
          <div class="url-meta">
            <span id="urlCount">0 URLs</span>
            <button type="button" class="link-btn" id="clearUrlsBtn">Clear</button>
          </div>
        </div>
        <textarea id="urlsInput" placeholder="https://www.youtube.com/watch?v=...&#10;https://www.youtube.com/playlist?list=..."></textarea>
      </div>

      <div class="controls-grid">
        <div>
          <div class="field-head"><span class="label">Model</span></div>
          <div class="dd" id="modelDd" data-value="large-v3-turbo">
            <button type="button" class="dd-trigger">
              <span class="dd-text">large-v3-turbo</span>
              <svg class="dd-chevron" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polyline points="6 9 12 15 18 9"/></svg>
            </button>
            <div class="dd-menu">
              <div class="dd-item active" data-val="large-v3-turbo">large-v3-turbo</div>
              <div class="dd-item" data-val="large-v3">large-v3</div>
              <div class="dd-item" data-val="medium">medium</div>
              <div class="dd-item" data-val="small">small</div>
              <div class="dd-item" data-val="base">base</div>
              <div class="dd-item" data-val="tiny">tiny</div>
            </div>
          </div>
        </div>

        <div>
          <div class="field-head"><span class="label">Language</span></div>
          <div class="dd" id="langDd" data-value="">
            <button type="button" class="dd-trigger">
              <span class="dd-text">Auto</span>
              <svg class="dd-chevron" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polyline points="6 9 12 15 18 9"/></svg>
            </button>
            <div class="dd-menu">
              <div class="dd-item active" data-val="">Auto</div>
              <div class="dd-item" data-val="en">English (en)</div>
              <div class="dd-item" data-val="tr">Turkish (tr)</div>
              <div class="dd-item" data-val="de">German (de)</div>
              <div class="dd-item" data-val="fr">French (fr)</div>
              <div class="dd-item" data-val="es">Spanish (es)</div>
              <div class="dd-item" data-val="ru">Russian (ru)</div>
              <div class="dd-item" data-val="ar">Arabic (ar)</div>
            </div>
          </div>
        </div>
      </div>

      <div class="extras-row">
        <div class="toggle-card" id="tsToggle" role="switch" aria-checked="false" tabindex="0">
          <span class="toggle-label">Timestamps</span>
          <span class="switch"></span>
        </div>

        <div class="cookie-pill" id="cookiePill">
          <span class="cookie-text" id="cookieText">Cookies (optional)</span>
          <button type="button" class="cookie-clear" id="cookieClear" title="Remove">×</button>
          <input type="file" id="cookieInput" accept=".txt" hidden />
        </div>
      </div>

      <div class="actions">
        <button type="button" class="btn-primary" id="startBtn">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor"><polygon points="6 4 20 12 6 20 6 4"/></svg>
          <span>Start</span>
        </button>
        <button type="button" class="btn-stop" id="stopBtn">
          <svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor"><rect x="4" y="4" width="16" height="16" rx="2"/></svg>
          <span>Stop</span>
        </button>
      </div>
      </section>

      <section class="panel">
        <div class="panel-head">
          <div class="panel-title">Logs</div>
        </div>
        <div class="progress-wrap" id="progressWrap">
          <div class="progress-head">
            <span class="progress-msg" id="progressMsg"></span>
            <span class="progress-pct" id="progressPct">0%</span>
          </div>
          <div class="bar-track"><div class="bar-fill" id="barFill"></div></div>
        </div>
        <div class="log-box" id="logBox"></div>
      </section>
    </div>

    <!-- Right Column: Full-Height Outputs & Inline Reader -->
    <section class="panel">
      <div class="panel-head" id="outputsListHead">
        <div class="panel-title">
          <span>Outputs</span>
          <span class="pill-count" id="fileCount">0</span>
        </div>
        <div style="display:flex;align-items:center;gap:8px;">
          <button type="button" class="toolbar-btn" id="openFolderBtn">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"/></svg>
            <span>Open Folder</span>
          </button>
        </div>
      </div>

      <div class="file-list" id="fileList">
        <div class="empty-state">No transcripts yet</div>
      </div>

      <div class="preview-pane" id="previewPane">
        <div class="preview-head">
          <div class="preview-left">
            <button type="button" class="icon-btn" id="closePreviewBtn">← Back</button>
            <div class="preview-info">
              <div class="preview-title" id="previewTitle"></div>
              <div class="preview-meta" id="previewMeta"></div>
            </div>
          </div>
          <div class="preview-actions">
            <button type="button" class="icon-btn" id="copyBtn">Copy</button>
          </div>
        </div>
        <textarea class="preview-body" id="previewBody" readonly spellcheck="false"></textarea>
      </div>
    </section>
  </main>
</div>

<script>
(() => {
  const $ = (id) => document.getElementById(id);

  // --- Custom Dropdowns (click toggles open/close, Esc & outside click close) ---
  function setupDropdown(el) {
    const trigger = el.querySelector('.dd-trigger');
    const textEl = el.querySelector('.dd-text');
    const items = el.querySelectorAll('.dd-item');

    trigger.addEventListener('click', (e) => {
      e.stopPropagation();
      const wasOpen = el.classList.contains('open');
      document.querySelectorAll('.dd.open').forEach((d) => d.classList.remove('open'));
      if (!wasOpen) el.classList.add('open');
    });

    items.forEach((item) => {
      item.addEventListener('click', (e) => {
        e.stopPropagation();
        el.dataset.value = item.dataset.val;
        textEl.textContent = item.textContent;
        items.forEach((i) => i.classList.remove('active'));
        item.classList.add('active');
        el.classList.remove('open');
      });
    });
  }
  setupDropdown($('modelDd'));
  setupDropdown($('langDd'));

  document.addEventListener('click', () => {
    document.querySelectorAll('.dd.open').forEach((d) => d.classList.remove('open'));
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      document.querySelectorAll('.dd.open').forEach((d) => d.classList.remove('open'));
      closePreview();
    }
  });

  // --- Timestamps Toggle ---
  let tsEnabled = false;
  const tsToggle = $('tsToggle');
  function flipTs() {
    tsEnabled = !tsEnabled;
    tsToggle.classList.toggle('on', tsEnabled);
    tsToggle.setAttribute('aria-checked', String(tsEnabled));
  }
  tsToggle.addEventListener('click', flipTs);
  tsToggle.addEventListener('keydown', (e) => {
    if (e.key === ' ' || e.key === 'Enter') { e.preventDefault(); flipTs(); }
  });

  // --- Cookies File Pill ---
  let cookieFile = null;
  const cookiePill = $('cookiePill');
  const cookieInput = $('cookieInput');
  const cookieText = $('cookieText');
  const cookieClear = $('cookieClear');

  cookiePill.addEventListener('click', (e) => {
    if (e.target === cookieClear) return;
    cookieInput.click();
  });
  cookieInput.addEventListener('change', () => {
    if (cookieInput.files && cookieInput.files[0]) {
      cookieFile = cookieInput.files[0];
      cookieText.textContent = cookieFile.name;
      cookiePill.classList.add('attached');
    }
  });
  cookieClear.addEventListener('click', (e) => {
    e.stopPropagation();
    cookieFile = null;
    cookieInput.value = '';
    cookieText.textContent = 'Cookies (optional)';
    cookiePill.classList.remove('attached');
  });

  // --- URL Counter & Clear ---
  const urlsInput = $('urlsInput');
  const urlCount = $('urlCount');
  function updateUrlCount() {
    const n = urlsInput.value.split(/\r?\n/).map((s) => s.trim()).filter((s) => s && !s.startsWith('#')).length;
    urlCount.textContent = n === 1 ? '1 URL' : `${n} URLs`;
  }
  urlsInput.addEventListener('input', updateUrlCount);
  $('clearUrlsBtn').addEventListener('click', () => {
    urlsInput.value = '';
    updateUrlCount();
    urlsInput.focus();
  });

  // --- Inline Preview Reader (inside Outputs panel) ---
  let currentPreviewFile = null;
  let currentPreviewText = '';
  const previewPane = $('previewPane');
  const outputsListHead = $('outputsListHead');
  const fileListEl = $('fileList');

  function closePreview() {
    currentPreviewFile = null;
    previewPane.classList.remove('open');
    outputsListHead.classList.remove('hidden');
    fileListEl.classList.remove('hidden');
  }
  $('closePreviewBtn').addEventListener('click', closePreview);
  $('copyBtn').addEventListener('click', async () => {
    if (!currentPreviewText) return;
    try {
      await navigator.clipboard.writeText(currentPreviewText);
      $('copyBtn').textContent = 'Copied';
      setTimeout(() => { $('copyBtn').textContent = 'Copy'; }, 1400);
    } catch {}
  });

  async function openPreview(filename) {
    try {
      const res = await fetch(`api/preview/${encodeURIComponent(filename)}`, { credentials: 'same-origin' });
      if (!res.ok) return;
      const data = await res.json();
      currentPreviewFile = filename;
      currentPreviewText = data.content || '';
      $('previewTitle').textContent = data.name;
      $('previewTitle').title = data.name;
      $('previewMeta').textContent = `${data.words.toLocaleString()} words · ${data.lines.toLocaleString()} lines`;
      $('previewBody').value = currentPreviewText;
      $('previewBody').scrollTop = 0;
      $('copyBtn').textContent = 'Copy';
      outputsListHead.classList.add('hidden');
      fileListEl.classList.add('hidden');
      previewPane.classList.add('open');
    } catch {}
  }

  // --- Render State ---
  let lastFilesJson = '';
  let lastLogCount = 0;

  function renderState(st) {
    const startBtn = $('startBtn');
    const stopBtn = $('stopBtn');
    const running = !!st.running;
    startBtn.disabled = running;
    startBtn.classList.toggle('hidden', running);
    stopBtn.classList.toggle('visible', running);

    const pWrap = $('progressWrap');
    if (st.status && st.status !== 'idle') {
      pWrap.classList.add('visible');
      const msgEl = $('progressMsg');
      msgEl.textContent = st.message || '';
      msgEl.className = 'progress-msg ' + (st.status || '');
      const pct = Math.max(0, Math.min(100, Math.round(st.progress || 0)));
      $('progressPct').textContent = `${pct}%`;
      const fill = $('barFill');
      fill.style.width = `${pct}%`;
      fill.className = 'bar-fill ' + (st.status || '');
    } else {
      pWrap.classList.remove('visible');
    }

    if (st.logs && st.logs.length !== lastLogCount) {
      lastLogCount = st.logs.length;
      const logBox = $('logBox');
      logBox.textContent = st.logs.join('\n');
      logBox.scrollTop = logBox.scrollHeight;
    }

    const files = st.files || [];
    if (currentPreviewFile && !files.some((f) => f.name === currentPreviewFile)) {
      closePreview();
    }
    const filesJson = JSON.stringify(files);
    if (filesJson !== lastFilesJson) {
      lastFilesJson = filesJson;
      $('fileCount').textContent = String(files.length);
      const listEl = $('fileList');
      listEl.innerHTML = '';
      if (!files.length) {
        const empty = document.createElement('div');
        empty.className = 'empty-state';
        empty.textContent = 'No transcripts yet';
        listEl.appendChild(empty);
      } else {
        files.forEach((f) => {
          const row = document.createElement('div');
          row.className = 'file-row';

          const info = document.createElement('div');
          info.className = 'file-info';
          const nameEl = document.createElement('div');
          nameEl.className = 'file-name';
          nameEl.textContent = f.name;
          nameEl.title = f.name;
          const sizeEl = document.createElement('div');
          sizeEl.className = 'file-size';
          sizeEl.textContent = f.size;
          info.append(nameEl, sizeEl);

          const acts = document.createElement('div');
          acts.className = 'file-actions';

          const prevBtn = document.createElement('button');
          prevBtn.type = 'button';
          prevBtn.className = 'icon-btn';
          prevBtn.textContent = 'Preview';
          prevBtn.addEventListener('click', () => openPreview(f.name));

          acts.append(prevBtn);
          row.append(info, acts);
          listEl.appendChild(row);
        });
      }
    }
  }

  // --- Polling (only active while running) ---
  let pollTimer = null;
  function stopPolling() {
    if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
  }
  async function fetchState() {
    try {
      const res = await fetch('api/state', { cache: 'no-store', credentials: 'same-origin' });
      if (!res.ok) throw new Error('HTTP ' + res.status);
      const st = await res.json();
      renderState(st);
      if (!st.running) stopPolling();
    } catch {
      stopPolling();
      $('startBtn').disabled = false;
      $('startBtn').classList.remove('hidden');
      $('stopBtn').classList.remove('visible');
    }
  }
  function startPolling() {
    stopPolling();
    fetchState();
    pollTimer = setInterval(fetchState, 600);
  }

  // --- Start / Stop ---
  $('startBtn').addEventListener('click', async () => {
    const raw = urlsInput.value.trim();
    if (!raw) {
      renderState({
        running: false,
        status: 'error',
        message: 'Enter at least one YouTube URL.',
        progress: 0,
        logs: [],
        files: [],
      });
      urlsInput.focus();
      return;
    }
    const payload = {
      urls: raw,
      model: $('modelDd').dataset.value,
      language: $('langDd').dataset.value,
      timestamps: tsEnabled,
      cookies_text: cookieFile ? await cookieFile.text() : '',
    };

    $('startBtn').disabled = true;
    try {
      const res = await fetch('api/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
        credentials: 'same-origin',
      });
      if (!res.ok) {
        const txt = await res.text().catch(() => '');
        let detail = `Failed to start (HTTP ${res.status})`;
        try {
          const parsed = JSON.parse(txt);
          if (parsed && parsed.detail) detail = parsed.detail;
        } catch {
          if (txt && txt.length < 180) detail = `HTTP ${res.status}: ${txt}`;
        }
        renderState({ running: false, status: 'error', message: detail, progress: 0, logs: [], files: [] });
        return;
      }
      lastLogCount = 0;
      startPolling();
    } catch (err) {
      renderState({ running: false, status: 'error', message: `Server unreachable (${err && err.message ? err.message : 'network error'}).`, progress: 0, logs: [], files: [] });
    }
  });

  $('stopBtn').addEventListener('click', async () => {
    $('stopBtn').disabled = true;
    try { await fetch('api/stop', { method: 'POST', credentials: 'same-origin' }); } catch {}
    setTimeout(() => { $('stopBtn').disabled = false; }, 1000);
  });

  $('openFolderBtn').addEventListener('click', async () => {
    try { await fetch('api/open-folder', { method: 'POST', credentials: 'same-origin' }); } catch {}
  });

  // Keep Outputs synced with disk on load, tab focus, and light idle check
  fetchState();
  window.addEventListener('focus', () => { if (!pollTimer) fetchState(); });
  document.addEventListener('visibilitychange', () => { if (!document.hidden && !pollTimer) fetchState(); });
  setInterval(() => { if (!document.hidden && !pollTimer) fetchState(); }, 2000);
})();
</script>
</body>
</html>
"""

app = FastAPI()


@app.get("/", response_class=HTMLResponse)
def index():
    hw_class = "gpu" if GPU_NAME else "cpu"
    hw_label = GPU_NAME if GPU_NAME else "CPU"
    return HTML_APP.replace("__HW_CLASS__", hw_class).replace("__HW_LABEL__", hw_label)


@app.get("/api/state")
def api_state():
    files = list_output_files()
    with STATE_LOCK:
        snap = dict(JOB_STATE)
    snap["files"] = files
    return JSONResponse(snap)


@app.post("/api/open-folder")
def api_open_folder():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        os.startfile(str(OUTPUT_DIR))
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(OUTPUT_DIR)])
    else:
        subprocess.Popen(["xdg-open", str(OUTPUT_DIR)])
    return {"ok": True}


@app.post("/api/clear-outputs")
def api_clear_outputs():
    for p in OUTPUT_DIR.iterdir():
        if p.is_file():
            try:
                p.unlink()
            except OSError:
                pass
    set_state(files=[])
    return {"ok": True}


@app.get("/api/download-all")
def api_download_all():
    files = sorted(
        (p for p in OUTPUT_DIR.iterdir() if p.is_file() and p.suffix.lower() != ".zip"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not files:
        raise HTTPException(status_code=404, detail="No output files")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            zf.write(p, arcname=p.name)
    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="transcripts.zip"'},
    )


@app.post("/api/start")
async def api_start(request: Request):
    global WORKER_THREAD
    with STATE_LOCK:
        if JOB_STATE["running"]:
            raise HTTPException(status_code=409, detail="A job is already running.")

    try:
        body = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid request body: {exc}")

    urls = str(body.get("urls") or "")
    model = str(body.get("model") or "large-v3-turbo")
    language = str(body.get("language") or "")
    with_ts = bool(body.get("timestamps", False))
    cookies_text = str(body.get("cookies_text") or "")

    url_list = [ln.strip() for ln in urls.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if not url_list:
        raise HTTPException(status_code=400, detail="Enter at least one YouTube URL.")

    cookie_str: str | None = None
    if cookies_text.strip():
        COOKIE_PATH.write_text(cookies_text, encoding="utf-8")
        cookie_str = str(COOKIE_PATH)

    CANCEL_EVENT.clear()
    with STATE_LOCK:
        JOB_STATE.update(
            {
                "running": True,
                "status": "running",
                "message": "Starting...",
                "progress": 0.0,
                "current": 0,
                "total": 0,
                "logs": [],
                "files": list_output_files(),
            }
        )

    lang_code = language.strip() or None
    WORKER_THREAD = threading.Thread(
        target=run_worker,
        args=(url_list, model, lang_code, with_ts, cookie_str),
        daemon=True,
    )
    WORKER_THREAD.start()
    return {"ok": True}


@app.post("/api/stop")
def api_stop():
    CANCEL_EVENT.set()
    add_log("Stop requested...")
    set_state(message="Stopping...")
    return {"ok": True}


def _resolve_output_file(filename: str) -> Path:
    target = (OUTPUT_DIR / filename).resolve()
    if target.parent != OUTPUT_DIR.resolve() or not target.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    return target


@app.get("/api/preview/{filename}")
def api_preview(filename: str):
    path = _resolve_output_file(filename)
    content = path.read_text(encoding="utf-8", errors="replace")
    return {
        "name": path.name,
        "content": content,
        "lines": len(content.splitlines()),
        "words": len(content.split()),
    }


@app.get("/api/download/{filename}")
def api_download(filename: str):
    path = _resolve_output_file(filename)
    return FileResponse(path, filename=path.name)


def pick_free_port(preferred: int = 7860) -> int:
    for port in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return s.getsockname()[1]
            except OSError:
                continue
    raise RuntimeError("No free port available")


def main() -> None:
    parser = argparse.ArgumentParser(description="YouTube Video to Text local web UI")
    parser.add_argument("--port", type=int, default=7860, help="Preferred local port (default: 7860)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    args = parser.parse_args()

    port = pick_free_port(args.port)
    url = f"http://127.0.0.1:{port}"
    print(f"YouTube Video to Text running at {url}")
    print("Close this window or press Ctrl+C to stop.")

    if not args.no_browser:
        def _open_when_ready() -> None:
            time.sleep(0.7)
            webbrowser.open(url)
        threading.Thread(target=_open_when_ready, daemon=True).start()

    try:
        uvicorn.run(app, host="127.0.0.1", port=port, log_level="error", access_log=False)
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()

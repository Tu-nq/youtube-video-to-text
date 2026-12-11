#!/usr/bin/env python3
"""YouTube Audio Downloader & Local Faster-Whisper Transcriber.

Downloads audio from YouTube videos/playlists without using subtitles and
transcribes locally with faster-whisper. All models, temp files, and outputs
stay inside the project directory.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path
from typing import Iterable

PROJECT_DIR = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_DIR / "models"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "output"
TMP_AUDIO_DIR = PROJECT_DIR / "tmp_audio"

# Keep HuggingFace / CTranslate2 caches inside the project directory
os.environ.setdefault("HF_HOME", str(MODELS_DIR / "hf_cache"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def _register_venv_cuda_dlls() -> None:
    """Register nvidia-cublas-cu12 / nvidia-cudnn-cu12 DLL folders on Windows."""
    if sys.platform != "win32":
        return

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


_register_venv_cuda_dlls()

import ctranslate2  # noqa: E402
import imageio_ffmpeg  # noqa: E402
import yt_dlp  # noqa: E402
from faster_whisper import WhisperModel  # noqa: E402


def sanitize_filename(name: str, max_len: int = 120) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip().strip(".")
    cleaned = re.sub(r"\s+", " ", cleaned)
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip(" .")
    return cleaned or "video"


def format_timestamp_hms(seconds: float) -> str:
    total_seconds = max(0, int(seconds))
    hours, rem = divmod(total_seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def format_timestamp_srt(seconds: float) -> str:
    total_ms = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def collect_urls(cli_urls: list[str], url_file: Path | None) -> list[str]:
    urls: list[str] = []
    for u in cli_urls:
        u = u.strip()
        if u:
            urls.append(u)
    if url_file is not None:
        if not url_file.is_file():
            raise FileNotFoundError(f"URL file not found: {url_file}")
        for raw_line in url_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            urls.append(line)
    # Deduplicate while preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for u in urls:
        if u not in seen:
            seen.add(u)
            unique.append(u)
    return unique


def resolve_device_and_compute(device: str, compute_type: str | None) -> tuple[str, str]:
    if device == "auto":
        cuda_count = 0
        try:
            cuda_count = ctranslate2.get_cuda_device_count()
        except Exception:
            cuda_count = 0
        chosen_device = "cuda" if cuda_count > 0 else "cpu"
    else:
        chosen_device = device

    if compute_type:
        chosen_compute = compute_type
    elif chosen_device == "cuda":
        chosen_compute = "float16"
    else:
        chosen_compute = "int8"

    return chosen_device, chosen_compute


def expand_video_entries(urls: list[str], no_playlist: bool) -> list[dict]:
    """Expand playlists and collect video metadata without downloading yet."""
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": "in_playlist",
        "noplaylist": no_playlist,
        "ffmpeg_location": ffmpeg_exe,
    }
    entries: list[dict] = []
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        for url in urls:
            info = ydl.extract_info(url, download=False)
            if not info:
                continue
            if info.get("_type") == "playlist" and info.get("entries"):
                for item in info["entries"]:
                    if not item:
                        continue
                    video_url = item.get("url") or item.get("webpage_url")
                    if video_url and not video_url.startswith("http"):
                        video_url = f"https://www.youtube.com/watch?v={video_url}"
                    entries.append(
                        {
                            "url": video_url,
                            "id": item.get("id") or "unknown",
                            "title": item.get("title") or item.get("id") or "video",
                        }
                    )
            else:
                entries.append(
                    {
                        "url": info.get("webpage_url") or url,
                        "id": info.get("id") or "unknown",
                        "title": info.get("title") or info.get("id") or "video",
                    }
                )
    return entries


def download_audio(video_url: str, video_id: str, audio_dir: Path) -> tuple[Path, str, str]:
    """Download best audio stream and convert/extract via bundled ffmpeg."""
    audio_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    outtmpl = str(audio_dir / f"{sanitize_filename(video_id)}.%(ext)s")

    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": outtmpl,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "ffmpeg_location": ffmpeg_exe,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "128",
            }
        ],
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(video_url, download=True)
        vid = info.get("id") or video_id
        title = info.get("title") or vid

    expected = audio_dir / f"{sanitize_filename(video_id)}.mp3"
    if not expected.is_file():
        matches = sorted(audio_dir.glob(f"{sanitize_filename(video_id)}.*"))
        if not matches:
            raise FileNotFoundError(f"Downloaded audio file not found: {video_url}")
        expected = matches[0]
    return expected, vid, title


def write_outputs(
    segments: list[tuple[float, float, str]],
    output_dir: Path,
    base_name: str,
    formats: set[str],
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    if "txt" in formats:
        txt_path = output_dir / f"{base_name}.txt"
        plain_lines = [text for _, _, text in segments if text]
        txt_path.write_text("\n".join(plain_lines) + "\n", encoding="utf-8")
        written.append(txt_path)

    if "timestamps" in formats:
        ts_path = output_dir / f"{base_name}_timestamps.txt"
        ts_lines = [
            f"[{format_timestamp_hms(start)} -> {format_timestamp_hms(end)}] {text}"
            for start, end, text in segments
            if text
        ]
        ts_path.write_text("\n".join(ts_lines) + "\n", encoding="utf-8")
        written.append(ts_path)

    if "srt" in formats:
        srt_path = output_dir / f"{base_name}.srt"
        srt_blocks: list[str] = []
        idx = 1
        for start, end, text in segments:
            if not text:
                continue
            srt_blocks.append(
                f"{idx}\n{format_timestamp_srt(start)} --> {format_timestamp_srt(end)}\n{text}\n"
            )
            idx += 1
        srt_path.write_text("\n".join(srt_blocks), encoding="utf-8")
        written.append(srt_path)

    return written


def transcribe_audio(
    model: WhisperModel,
    audio_path: Path,
    language: str | None,
    beam_size: int,
    use_vad: bool,
    cancel_event=None,
    on_progress=None,
) -> tuple[list[tuple[float, float, str]], str, float]:
    segments_gen, info = model.transcribe(
        str(audio_path),
        language=language,
        beam_size=beam_size,
        vad_filter=use_vad,
    )
    duration = getattr(info, "duration", 0.0) or 0.0
    segments: list[tuple[float, float, str]] = []
    for seg in segments_gen:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Stopped by user.")
        text = seg.text.strip()
        if text:
            segments.append((seg.start, seg.end, text))
        if on_progress is not None and duration > 0:
            on_progress(min(1.0, seg.end / duration))
    return segments, info.language, info.language_probability


def parse_formats(raw_format: str, add_timestamps: bool, add_srt: bool) -> set[str]:
    if raw_format == "all":
        formats = {"txt", "timestamps", "srt"}
    else:
        formats = {raw_format}
    if add_timestamps:
        formats.add("timestamps")
    if add_srt:
        formats.add("srt")
    return formats


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download YouTube audio and transcribe locally with faster-whisper (no subtitles required)."
    )
    parser.add_argument(
        "urls",
        nargs="*",
        help="One or more YouTube video or playlist URLs.",
    )
    parser.add_argument(
        "-f",
        "--file",
        type=Path,
        help="Text file containing one YouTube URL per line (e.g., urls.txt).",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory to save transcripts (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--format",
        choices=["txt", "timestamps", "srt", "all"],
        default="txt",
        help="Output format (default: txt - plain text).",
    )
    parser.add_argument(
        "-t",
        "--timestamps",
        action="store_true",
        help="Also generate a timestamped transcript (_timestamps.txt) alongside plain text.",
    )
    parser.add_argument(
        "--srt",
        action="store_true",
        help="Also generate an .srt subtitle file.",
    )
    parser.add_argument(
        "-m",
        "--model",
        default="large-v3-turbo",
        help="Whisper model name (tiny, base, small, medium, large-v3-turbo, large-v3). Default: large-v3-turbo.",
    )
    parser.add_argument(
        "-l",
        "--language",
        default=None,
        help="Spoken language code (e.g., en, tr, de). Auto-detected if omitted.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Execution device (default: auto - uses CUDA if an NVIDIA GPU is available).",
    )
    parser.add_argument(
        "--compute-type",
        default=None,
        help="CTranslate2 compute type (e.g., float16, int8_float16, int8). Auto-selected by device.",
    )
    parser.add_argument(
        "--beam-size",
        type=int,
        default=5,
        help="Beam search size (default: 5).",
    )
    parser.add_argument(
        "--no-vad",
        action="store_true",
        help="Disable voice activity detection (VAD) silence filter.",
    )
    parser.add_argument(
        "--no-playlist",
        action="store_true",
        help="Process only a single video when given a playlist URL.",
    )
    parser.add_argument(
        "--keep-audio",
        action="store_true",
        help="Keep temporary downloaded audio files after transcription.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files (default: skip existing files).",
    )
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    urls = collect_urls(args.urls, args.file)
    if not urls:
        parser.print_help()
        print("\nError: Provide at least one URL or -f urls.txt.", file=sys.stderr)
        return 1

    formats = parse_formats(args.format, args.timestamps, args.srt)
    device, compute_type = resolve_device_and_compute(args.device, args.compute_type)

    print(f"[Info] Resolving URLs ({len(urls)} input(s))...")
    entries = expand_video_entries(urls, no_playlist=args.no_playlist)
    if not entries:
        print("Error: No valid videos found.", file=sys.stderr)
        return 1

    print(f"[Info] Found {len(entries)} video(s).")
    print(f"[Info] Loading model: {args.model} | device={device} | compute={compute_type}")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model = WhisperModel(
        args.model,
        device=device,
        compute_type=compute_type,
        download_root=str(MODELS_DIR),
    )

    succeeded = 0
    failed = 0

    for idx, entry in enumerate(entries, start=1):
        video_url = entry["url"]
        video_id = entry["id"]
        title = entry["title"]
        base_name = sanitize_filename(f"{title} [{video_id}]")

        expected_files = []
        if "txt" in formats:
            expected_files.append(args.output_dir / f"{base_name}.txt")
        if "timestamps" in formats:
            expected_files.append(args.output_dir / f"{base_name}_timestamps.txt")
        if "srt" in formats:
            expected_files.append(args.output_dir / f"{base_name}.srt")

        if not args.overwrite and expected_files and all(p.is_file() for p in expected_files):
            print(f"[{idx}/{len(entries)}] Skipped (already exists): {base_name}")
            succeeded += 1
            continue

        print(f"\n[{idx}/{len(entries)}] Downloading: {title} ({video_url})")
        audio_path: Path | None = None
        t0 = time.perf_counter()
        try:
            audio_path, actual_id, actual_title = download_audio(video_url, video_id, TMP_AUDIO_DIR)
            base_name = sanitize_filename(f"{actual_title} [{actual_id}]")
            print(f"[{idx}/{len(entries)}] Transcribing: {audio_path.name}")
            segments, detected_lang, lang_prob = transcribe_audio(
                model=model,
                audio_path=audio_path,
                language=args.language,
                beam_size=args.beam_size,
                use_vad=not args.no_vad,
            )
            written = write_outputs(segments, args.output_dir, base_name, formats)
            elapsed = time.perf_counter() - t0
            print(
                f"[{idx}/{len(entries)}] Done ({elapsed:.1f}s | lang={detected_lang} {lang_prob * 100:.0f}%):"
            )
            for path in written:
                print(f"    -> {path}")
            succeeded += 1
        except Exception as exc:
            print(f"[{idx}/{len(entries)}] ERROR ({video_url}): {exc}", file=sys.stderr)
            failed += 1
        finally:
            if audio_path and audio_path.is_file() and not args.keep_audio:
                try:
                    audio_path.unlink()
                except OSError:
                    pass

    print(f"\n[Summary] Succeeded: {succeeded} | Failed: {failed}")
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())

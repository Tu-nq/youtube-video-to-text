<div align="center">

<h1>YouTube Video to Text</h1>

<p>
  <strong>Transcribe YouTube videos &amp; playlists without relying on YouTube subtitles.</strong><br>
  Powered by <code>yt-dlp</code> and local <code>faster-whisper</code> — runs identically on Google Colab or locally.
</p>

<p>
  <a href="https://colab.research.google.com/github/Tu-nq/youtube-video-to-text/blob/main/colab_app.ipynb">
    <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab" />
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-238636.svg" alt="License: MIT" />
  </a>
</p>

<p>
  <a href="#-features">Features</a> &nbsp;·&nbsp;
  <a href="#-how-to-use">How to Use</a> &nbsp;·&nbsp;
  <a href="#-whisper-models">Models</a> &nbsp;·&nbsp;
  <a href="#-cookies-optional">Cookies</a>
</p>

<br>

<img src="assets/screenshot.png" alt="YouTube Video to Text UI" width="92%" />

</div>

<br>

## ✨ Features

- **No subtitles needed** — Transcribes directly from audio using local `faster-whisper`.
- **Smart URL & playlist handling** — Paste multiple links (one per line). Explicit playlist links (`/playlist?list=...`) expand all videos, while single-video links (`/watch?v=...&list=...`) transcribe only that video.
- **Identical Web UI on Colab & Local** — Clean dark interface with inline read-only transcript preview and live per-stage progress logs.
- **Plain text or timestamped output** — Generates `.txt` by default, or `_timestamps.txt` when **Timestamps** is enabled.
- **Persistent outputs** — Browse, read inline, and copy transcripts anytime. Open the local `output/` folder directly on Windows, or download `.txt` files directly on Colab.
- **Self-contained** — `.venv/`, `models/`, `tmp_audio/`, and `output/` stay inside the project folder. Temporary audio files are removed automatically after transcription.

<br>

## 🚀 How to Use

### ☁️ 1. Run on Google Colab (No Download)

---

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Tu-nq/youtube-video-to-text/blob/main/colab_app.ipynb)

1. Click **Open in Colab** above (or upload `colab_app.ipynb` to Google Colab).
2. *(Recommended)* Select a GPU runtime: **Runtime → Change runtime type → T4 GPU**.
3. Run the cell (**▶**). Dependencies install automatically on first run and the UI opens inline.

<br>

### 💻 2. Run Locally

---

Download or clone this repository, and make sure [Python 3.10 – 3.12](https://www.python.org/downloads/) is installed with **"Add Python to PATH"** checked.

#### Web UI (Windows)

Double-click **`run.bat`**. On first launch it automatically:
1. Creates an isolated `.venv` inside the project folder.
2. Installs core packages (~150 MB).
3. Detects NVIDIA GPUs and installs CUDA 12 runtime libraries (~800 MB) only if system CUDA 12 DLLs are missing; otherwise runs cleanly on CPU.
4. Opens the Web UI in your browser at `http://127.0.0.1:7860`.

Subsequent launches skip setup and open immediately.

#### Command Line (CLI)

Activate `.venv` (or call `.venv\Scripts\python.exe` directly):

```powershell
# Single video (plain text .txt)
python transcribe.py "https://www.youtube.com/watch?v=VIDEO_ID"

# Timestamped transcript only (_timestamps.txt)
python transcribe.py --format timestamps "https://www.youtube.com/watch?v=VIDEO_ID"

# Batch URLs from urls.txt
python transcribe.py -f urls.txt

# Force language and model
python transcribe.py -l en -m medium "https://www.youtube.com/watch?v=VIDEO_ID"
```

Run `python transcribe.py --help` to see all CLI options.

<br>

## 🧠 Whisper Models

Models are downloaded once on first use into `models/`:

| Model | Download Size | Speed | Accuracy |
| --- | --- | --- | --- |
| `tiny` | ~75 MB | Fastest | Basic |
| `base` | ~145 MB | Very fast | Fair |
| `small` | ~480 MB | Fast | Good |
| `medium` | ~1.5 GB | Moderate | Very good |
| `large-v3-turbo` *(default)* | ~1.6 GB | Fast (on GPU) | Excellent |
| `large-v3` | ~3.1 GB | Slower | Highest |

<br>

## 🍪 Cookies (Optional)

Most public videos work without cookies. Only attach a `cookies.txt` file (exported with a browser extension such as *Get cookies.txt LOCALLY*) if YouTube asks you to sign in (age-restricted videos or bot checks). Never commit or share your `cookies.txt`.

<br>

## 📄 License & Disclaimer

Licensed under the [MIT License](LICENSE).

> Intended for personal and educational use only. Only process content you own or have explicit permission to transcribe, in accordance with YouTube's Terms of Service and applicable copyright laws.

# Chiriku

Chiriku is Swahili for a finch, and for someone who talks a lot. This one listens, and writes it down.

Transcribe audio or video on your computer using Whisper. The desktop app opens a local browser page, streams partial text, exports plain text or subtitles, and can estimate speaker labels. Audio stays on your computer. The first use of each Whisper model downloads its weights; later runs can work offline.

## Download and run

Get the archive for your computer from [GitHub Releases](https://github.com/YM1587/Transcriber/releases). Extract **the entire archive** and keep its contents together.

| Computer | Download | Start |
| --- | --- | --- |
| Windows x64 | `Chiriku-Windows-x64.zip` | Double click `Chiriku.exe` inside the extracted folder. |
| Linux x64 | `Chiriku-Linux-x64.tar.gz` | Extract, then run `./Chiriku/Chiriku` in a terminal. |
| Mac with Intel chip | `Chiriku-macOS-Intel.tar.gz` | Extract, then double click `Start Chiriku.command`. |
| Mac with Apple Silicon | `Chiriku-macOS-Apple-Silicon.tar.gz` | Extract, then double click `Start Chiriku.command`. |

The app opens `http://127.0.0.1:7860` in your browser. Keep the app window or terminal open while you use it. If port 7860 is already in use, the app picks the next free port and shows the address in its window. If the browser does not open, visit that address manually. The archive includes Python libraries and FFmpeg, so neither needs a separate installation. The default model (Whisper large-v3-turbo) requires a download of roughly 1.6 GB and enough free disk space for its cache. Choosing **Swahili** as the language uses a separate Swahili model (another 1.6 GB, downloaded the first time), which got about a third as many words wrong as the default model in our test of 50 clips. It writes no punctuation. For recordings that mix Swahili with another language, leave the language on Auto-detect. Smaller models are offered for older computers. CPU transcription can take a while for long files. These archives are currently unsigned, so Windows SmartScreen or macOS Gatekeeper may ask you to approve opening them. On macOS, use **Open Anyway** in Privacy & Security after attempting to launch. On Linux, if execution permission is lost during extraction, run `chmod +x Chiriku/Chiriku`.

Uploaded recordings and finished transcripts are kept in a temporary folder and deleted when the app closes, so download any transcript you want to keep. If the app is forced to close, a later start deletes the leftovers once they are a week old.

## Developers

Python 3.10 or newer is required. Install the app in a virtual environment and start the web UI:

```bash
python -m venv .venv
# On Windows: .venv\Scripts\activate
# On macOS/Linux: source .venv/bin/activate
pip install .
transcriber-web
```

The web UI listens on `127.0.0.1:7860` by default. Set `GRADIO_SERVER_NAME=0.0.0.0` only when running in a trusted container or server environment. An NVIDIA graphics card is used automatically when the CUDA 12 libraries are installed; otherwise the app runs on the processor.

Optional CLI speaker diarization uses pyannote and a Hugging Face token. Accept the terms of [speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) with the same account first:

```bash
pip install '.[cli]'
python transcribe_diarize.py interview.m4a --hf-token YOUR_TOKEN --mode fast
```

The CLI uses the FFmpeg installed with the Python packages, so no separate installation is needed.

## Build desktop archives

PyInstaller builds must run on each target operating system and CPU architecture. GitHub Actions does this in `.github/workflows/build.yml`. You can run the workflow manually for test artifacts. Pushing a version tag such as `v1.0.1` creates a public GitHub Release with the four downloadable archives, after their startup checks pass. The repository must be public for everyone to download them.

For a local build:

```bash
pip install '.[build]'
python build.py
python tools/smoke_bundle.py
python tools/package_bundle.py Linux-x64  # replace with your OS/architecture label
```

The finished archive appears in `release/`. Do not distribute only the executable file; it needs the adjacent `_internal` directory.

## Docker

```bash
docker build -t free-transcriber .
docker run -p 7860:7860 -v whisper-models:/root/.cache/huggingface free-transcriber
```

## Configuration

| Variable | Default | Effect |
| --- | --- | --- |
| `TRANSCRIBER_DEVICE` | `auto` | `auto` uses a working NVIDIA card, else the processor. `cpu` or `cuda` forces one. |
| `TRANSCRIBER_MAX_CONCURRENT` | `1` | Maximum simultaneous transcriptions. |
| `TRANSCRIBER_MAX_MODELS` | `2` | Number of Whisper models held in memory. |
| `TRANSCRIBER_MAX_AUDIO_MINUTES` | `180` | Longest accepted audio file. |
| `TRANSCRIBER_FFMPEG_TIMEOUT` | `600` | Maximum FFmpeg run time in seconds. |
| `TRANSCRIBER_RESULT_CACHE` | `8` | Number of recent results cached in memory. |
| `TRANSCRIBER_LOG_LEVEL` | `INFO` | Logging level. |

The source code is available under the [MIT license](LICENSE). The Swahili model is a converted copy of [BuzzASR/swahili](https://huggingface.co/BuzzASR/swahili) by the BuzzASR authors, also under the MIT license.

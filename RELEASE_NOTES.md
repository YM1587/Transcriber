Free Transcriber runs on your own computer and opens a local browser interface.

Download the archive for your computer from **Assets** below:

| Computer | Download |
| --- | --- |
| Windows x64 | `FreeTranscriber-Windows-x64.zip` |
| Linux x64 | `FreeTranscriber-Linux-x64.tar.gz` |
| Intel Mac | `FreeTranscriber-macOS-Intel.tar.gz` |
| Apple Silicon Mac | `FreeTranscriber-macOS-Apple-Silicon.tar.gz` |

Extract the entire archive. On Windows, open `FreeTranscriber.exe`. On Mac, open `Start Free Transcriber.command`. On Linux, run `./FreeTranscriber/FreeTranscriber` from the folder where you extracted the archive. Keep the terminal open while transcribing. Your browser should open at http://127.0.0.1:7860, or at the next free port if that one is in use; the app window shows the address.

Python and FFmpeg are included. No NVIDIA GPU is needed. The first use of each speech model needs internet access to download its weights; subsequent runs can work offline. The default `small` model downloads roughly 500 MB. Your audio is processed on your computer.

These portable downloads are unsigned. Windows SmartScreen or macOS Gatekeeper may ask for approval. Linux builds target Ubuntu 22.04 or newer; Mac builds are tested on macOS 15. Windows builds target x64 PCs. Checksums are supplied beside each archive.

## What's new in 1.0.3

**Privacy**

- Uploaded recordings and transcripts are now deleted when the app closes. Earlier versions left copies in your system's temporary folder, inside a folder named `gradio` and in files named `transcript_...`. You can delete those yourself. If the app is forced to close, a later start deletes the leftovers once they are a week old.
- Usage analytics from the Gradio and pyannote libraries are now turned off.

**Download any transcript you want to keep before closing the app.**

**Speaker identification**

- A single speaker is much less likely to be split into several people.
- Subtitles and timestamped text keep their format when speaker labels are on.
- Setting the number of speakers to 1 now works, and very short segments get the nearest speaker's label.
- If speaker identification fails, the app tells you why.

Automatic speaker detection is still approximate, especially in real conversations. Enter the number of speakers if you know it.

**Transcription**

- Added a box for names and special terms, which helps with spelling.
- Subtitle times now follow the spoken words instead of including long pauses.
- Language is now a searchable list.
- More formats are accepted, including Opus, AAC, WMA, AMR, M4V, WMV and 3GP.

**Reliability**

- Opening the app a second time no longer crashes.
- Repeating a transcription works after temporary files have been cleaned up.
- Error messages are short and readable, and cleared Advanced fields use their defaults.
- `TRANSCRIBER_MAX_CONCURRENT` now takes effect.

**Command-line tool (run from source)**

- Speaker labels were updated for pyannote.audio 4, which is now required. Accept the terms of [speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) on Hugging Face first. This has not yet been tested with the real pyannote model.
- Transcripts are saved as they are produced, `--help` works without pyannote, and a separate FFmpeg installation is no longer needed.

Free Transcriber runs on your own computer and opens a local browser interface.

Download the archive for your computer from **Assets** below:

| Computer | Download |
| --- | --- |
| Windows x64 | `FreeTranscriber-Windows-x64.zip` |
| Linux x64 | `FreeTranscriber-Linux-x64.tar.gz` |
| Intel Mac | `FreeTranscriber-macOS-Intel.tar.gz` |
| Apple Silicon Mac | `FreeTranscriber-macOS-Apple-Silicon.tar.gz` |

Extract the entire archive. On Windows, open `FreeTranscriber.exe`. On Mac, open `Start Free Transcriber.command`. On Linux, run `./FreeTranscriber/FreeTranscriber` from the folder where you extracted the archive. Keep the terminal open while transcribing. Your browser should open at http://127.0.0.1:7860.

Python and FFmpeg are included. No NVIDIA GPU is needed. The first use of each speech model needs internet access to download its weights; subsequent runs can work offline. The default `small` model downloads roughly 500 MB. Your audio is processed on your computer.

These portable downloads are unsigned. Windows SmartScreen or macOS Gatekeeper may ask for approval. Linux builds target Ubuntu 22.04 or newer; Mac builds are tested on macOS 15. Windows builds target x64 PCs. Checksums are supplied beside each archive.

This release fixes desktop startup, bundles the audio decoder, defaults to CPU inference, and opens the local UI automatically.

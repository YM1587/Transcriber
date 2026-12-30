Chiriku (called Free Transcriber until version 1.0.3) runs on your own computer and opens a local browser interface.

Download the archive for your computer from **Assets** below:

| Computer | Download |
| --- | --- |
| Windows x64 | `Chiriku-Windows-x64.zip` |
| Linux x64 | `Chiriku-Linux-x64.tar.gz` |
| Intel Mac | `Chiriku-macOS-Intel.tar.gz` |
| Apple Silicon Mac | `Chiriku-macOS-Apple-Silicon.tar.gz` |

Extract the entire archive. On Windows, open `Chiriku.exe`. On Mac, open `Start Chiriku.command`. On Linux, run `./Chiriku/Chiriku` from the folder where you extracted the archive. Keep the terminal open while transcribing. Your browser should open at http://127.0.0.1:7860, or at the next free port if that one is in use; the app window shows the address.

Python and FFmpeg are included. No NVIDIA GPU is needed. The first use of each speech model needs internet access to download its weights; subsequent runs can work offline. The recommended model downloads roughly 1.6 GB, and the Swahili model another 1.6 GB the first time you choose Swahili. Smaller models are offered for older computers under **More options**. Your audio is processed on your computer.

These portable downloads are unsigned. Windows SmartScreen or macOS Gatekeeper may ask for approval. Linux builds target Ubuntu 22.04 or newer; Mac builds are tested on macOS 15. Windows builds target x64 PCs. Checksums are supplied beside each archive.

## What's new in 1.1.0

**A new name and a new look**

- Free Transcriber is now **Chiriku**, Swahili for a finch and for someone who talks a lot.
- The page is a simple three-step form. The bird sings and moves along a wire as the work progresses.
- Press the sun for a sunset and a night-time page, and the moon for sunrise.
- You can read the text while it is being written.

**More accurate**

- The recommended speech model is now Whisper large-v3-turbo. In our test of 50 English clips it got 6.5% of words wrong, against 9.4% for the previous default.
- Swahili has its own speech model, by [BuzzASR](https://huggingface.co/BuzzASR/swahili). On 50 clips of natural Swahili speech it got 12.8% of words wrong, against 34.2% for the recommended model. It writes no punctuation. For recordings that mix Swahili with another language, leave the language on Auto-detect.
- An NVIDIA graphics card is used automatically if its CUDA 12 libraries are installed.

**Clearer results**

- Speakers are named Speaker 1, Speaker 2 and so on.
- Language and timing details are shown above the transcript instead of inside it.
- The page tells you when a speech model is being downloaded.

**Fixed**

- Pressing Cancel early could leave the app stuck until it was restarted.

**Download any transcript you want to keep before closing the app.** Recordings and transcripts are deleted when it closes.

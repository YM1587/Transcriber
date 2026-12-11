"""Create one downloadable archive containing the whole PyInstaller directory."""

from pathlib import Path
import hashlib
from importlib.metadata import distributions
import shutil
import subprocess
import sys


if len(sys.argv) != 2:
    raise SystemExit("Usage: python tools/package_bundle.py <OS-architecture>")

bundle = Path("dist/FreeTranscriber")
if not bundle.is_dir():
    raise SystemExit(f"Missing bundle: {bundle}")

release = Path("release")
release.mkdir(exist_ok=True)
for name in ("README.md", "LICENSE"):
    shutil.copy2(name, bundle / name)

# Retain the license files installed by wheels, including native dependencies.
licenses = bundle / "licenses"
licenses.mkdir(exist_ok=True)
shutil.copy2("packaging/GPL-3.0.txt", licenses / "GPL-3.0.txt")
for distribution in distributions():
    for entry in distribution.files or []:
        if any(word in entry.name.lower() for word in ("license", "copying", "notice")):
            if ".dist-info" not in str(entry):
                continue
            source = Path(distribution.locate_file(entry))
            if source.is_file():
                destination = licenses / distribution.metadata["Name"] / str(entry)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)

import imageio_ffmpeg
ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
ffmpeg_license = subprocess.run([ffmpeg, "-L"], capture_output=True, text=True,
                                check=True).stdout
(licenses / "FFmpeg.txt").write_text(ffmpeg_license, encoding="utf-8")
(licenses / "FFmpeg-source.txt").write_text(
    "FFmpeg is distributed as a separate executable from imageio-ffmpeg 0.8.2.\n"
    "Binary origins, build scripts, and corresponding source downloads:\n"
    "https://github.com/imageio/imageio-ffmpeg/blob/v0.8.2/tools/ffmpeg-sources.json\n"
    "https://github.com/BtbN/FFmpeg-Builds/releases\n"
    "https://evermeet.cx/ffmpeg/\n"
    "https://www.osxexperts.net/\n"
    "https://ffmpeg.org/download.html\n", encoding="utf-8")

if sys.platform == "darwin":
    launcher = bundle / "Start Free Transcriber.command"
    launcher.write_text('#!/bin/bash\ncd "$(dirname "$0")"\nexec ./FreeTranscriber\n',
                        encoding="utf-8")
    launcher.chmod(0o755)

format_name = "zip" if sys.platform == "win32" else "gztar"
archive = shutil.make_archive(str(release / f"FreeTranscriber-{sys.argv[1]}"),
                              format_name, root_dir="dist", base_dir=bundle.name)
print(archive)
archive_path = Path(archive)
digest = hashlib.sha256()
with archive_path.open("rb") as stream:
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
archive_path.with_name(archive_path.name + ".sha256").write_text(
    f"{digest.hexdigest()}  {archive_path.name}\n", encoding="utf-8")

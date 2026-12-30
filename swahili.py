"""The Swahili speech model: where it comes from and how it is run.

It is BuzzASR/swahili (MIT licence), a version of Whisper large-v3 retrained for
Swahili by the BuzzASR authors, converted here for faster-whisper. It gets about
a third as many words wrong as the general model, but it only knows Swahili.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Iterable, Iterator, List

import httpx
from faster_whisper import BatchedInferencePipeline, WhisperModel
from huggingface_hub.constants import HF_HUB_CACHE

URL = ("https://github.com/YM1587/Transcriber/releases/download/"
       "swahili-model-1/")
FOLDER = Path(HF_HUB_CACHE) / "chiriku-swahili-1"
# File name -> (size in bytes, SHA-256). The large file comes last.
FILES = {
    "config.json": (11372,
        "9e270b0dce58968aee005b30dcc0048f4719c4e710de0664cfed15d1a42fa907"),
    "preprocessor_config.json": (357,
        "654cf18d3e163b948ceaf9766da56ce0b52de265d58673cf61c9376f126bd499"),
    "tokenizer.json": (2043107,
        "db010f5584cf80f6762da9631a7f2a9a1cb564fc0a7c8b1b3380662fbae83b04"),
    "vocabulary.json": (624109,
        "9308ee99245ca624b06d934c17a99cf262fec87c12fe1d10dc04dbd5f56c4dc5"),
    "model.bin": (1553390849,
        "b75ea6186e72965f2066794b7849cde1130654db639a0d8db68a79e1d75bbf34"),
}
TOTAL_BYTES = sum(size for size, _ in FILES.values())

# A new line of the transcript starts after a pause or a full stop, or when the
# line is getting too long to read as a subtitle.
LINE_PAUSE_S = 0.6
LINE_MAX_S = 7.0
LINE_MAX_LETTERS = 84


def is_downloaded() -> bool:
    return all((FOLDER / name).is_file() and (FOLDER / name).stat().st_size == size
               for name, (size, _) in FILES.items())


def download() -> Iterator[float]:
    """Fetch the missing files, yielding the finished share (0 to 1).

    An interrupted download continues where it stopped. A file only gets its
    final name once its checksum is right.
    """
    FOLDER.mkdir(parents=True, exist_ok=True)
    before = 0
    for name, (size, checksum) in FILES.items():
        path, part = FOLDER / name, FOLDER / f"{name}.part"
        if not (path.is_file() and path.stat().st_size == size):
            for done in _fetch(URL + name, part, size):
                yield (before + done) / TOTAL_BYTES
            if _sha256(part) != checksum:
                part.unlink()
                raise OSError(f"The download of {name} was damaged. Try again.")
            os.replace(part, path)
        before += size
        yield before / TOTAL_BYTES


def _fetch(url: str, part: Path, size: int) -> Iterator[int]:
    done = part.stat().st_size if part.is_file() else 0
    if done >= size:
        return
    headers = {"Range": f"bytes={done}-"} if done else {}
    with httpx.stream("GET", url, headers=headers, follow_redirects=True,
                      timeout=30) as answer:
        answer.raise_for_status()
        if answer.status_code != 206:  # the server sent the whole file
            done = 0
        with part.open("ab" if done else "wb") as out:
            for piece in answer.iter_bytes(1 << 20):
                out.write(piece)
                done += len(piece)
                yield done


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for piece in iter(lambda: file.read(1 << 20), b""):
            digest.update(piece)
    return digest.hexdigest()


class _Multilingual:
    """The engine takes the model's unusual vocabulary size to mean English only,
    and would then leave out the language when asking for a transcription."""

    is_multilingual = True

    def __init__(self, engine):
        self._engine = engine

    def __getattr__(self, name):
        return getattr(self._engine, name)


class SwahiliModel:
    """Offers WhisperModel's transcribe() for the Swahili model."""

    def __init__(self, model: WhisperModel):
        model.model = _Multilingual(model.model)
        # The model was not trained to write times. The usual way of working then
        # hears the end of a passage twice and makes up sentences; this one hears
        # every passage exactly once.
        self._pipeline = BatchedInferencePipeline(model)

    def transcribe(self, audio, *, beam_size, best_of, temperature, vad_filter,
                   vad_parameters, hotwords=None, **_):
        segments, info = self._pipeline.transcribe(
            audio, language="sw", beam_size=beam_size, best_of=best_of,
            temperature=temperature, vad_filter=vad_filter,
            vad_parameters=vad_parameters, hotwords=hotwords, batch_size=1,
            without_timestamps=True, word_timestamps=True)
        return split_into_lines(segments), info


def split_into_lines(segments: Iterable) -> Iterator[SimpleNamespace]:
    """Cut passages of up to 30 seconds into lines, using the word times."""
    for segment in segments:
        line: List = []
        for word in segment.words or []:
            if line and (
                word.start - line[-1].end >= LINE_PAUSE_S
                or line[-1].word.rstrip().endswith((".", "?", "!"))
                or word.end - line[0].start > LINE_MAX_S
                or sum(len(w.word) for w in line) + len(word.word) > LINE_MAX_LETTERS
            ):
                yield _line(line)
                line = []
            line.append(word)
        if line:
            yield _line(line)


def _line(words: List) -> SimpleNamespace:
    return SimpleNamespace(start=float(words[0].start), end=float(words[-1].end),
                           text="".join(w.word for w in words))

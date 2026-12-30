"""
app.py — Chiriku Web UI (optimized)
Run:  python app.py  then open  http://localhost:7860

Optimized vs. the original in:
  - Streaming partial results (segments yielded live, no list() blocking)
  - Single WAV extraction shared by Whisper + diarization (no double decode)
  - Thread-safe LRU models cache + per-model load lock
  - Concurrency limiter so CPU-bound runs don't thrash each other
  - In-process result cache keyed by file hash + params
  - Memory-efficient WAV read (soundfile, no librosa resample)
  - Diarization failure falls back to plain transcript (never lose work)
  - Structured JSON logging with time-to-first-segment / xRT / diarization time
  - ffmpeg timeout + quiet stderr
  - Cancel button + advanced VAD knobs in the UI

Speaker diarization uses librosa MFCCs + sklearn clustering — fully offline.
"""

from __future__ import annotations

import atexit
import base64
import hashlib
import json
import logging
import os
import shutil
import signal
import sys
import tempfile
import threading
import time
import subprocess
from collections import OrderedDict
from pathlib import Path
from typing import List, Optional, Tuple

# Gradio reports usage analytics unless told otherwise; it reads this at import.
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

SESSION_PREFIX = "free-transcriber-"
STALE_SESSION_S = 7 * 24 * 3600


def make_session_dir() -> str:
    """Create a private folder for this run's files, removed when the app exits.

    A crash or forced close skips that cleanup, so folders untouched for a week
    are removed here. The age limit protects other copies that are running.
    """
    root = tempfile.gettempdir()
    for name in os.listdir(root):
        path = os.path.join(root, name)
        try:
            if (name.startswith(SESSION_PREFIX)
                    and time.time() - os.path.getmtime(path) > STALE_SESSION_S):
                shutil.rmtree(path, ignore_errors=True)
        except OSError:
            pass
    path = tempfile.mkdtemp(prefix=SESSION_PREFIX)
    atexit.register(shutil.rmtree, path, ignore_errors=True)
    return path


SESSION_DIR = make_session_dir()
# Gradio keeps uploads and downloads here; it reads this at import.
os.environ.setdefault("GRADIO_TEMP_DIR", os.path.join(SESSION_DIR, "gradio"))

import numpy as np
import ctranslate2
import gradio as gr
import httpx
from faster_whisper import WhisperModel, download_model
import imageio_ffmpeg
import soundfile as sf

import swahili

ASSETS = Path(__file__).resolve().parent / "transcriber_assets"

# ─── Configuration ───────────────────────────────────────────────────────────

class Config:
    SR = 16000
    # How many transcriptions may run at once. faster-whisper on CPU saturates
    # all cores, so >1 usually thrashes. Bump only on big-iron multi-core boxes.
    MAX_CONCURRENT = int(os.environ.get("TRANSCRIBER_MAX_CONCURRENT", "1"))
    # Keep at most N Whisper models resident (LRU eviction by size).
    MAX_MODELS_IN_CACHE = int(os.environ.get("TRANSCRIBER_MAX_MODELS", "2"))
    # Hard guard against runaway memory: refuse files longer than this (minutes).
    MAX_AUDIO_MINUTES = int(os.environ.get("TRANSCRIBER_MAX_AUDIO_MINUTES", "180"))
    FFMPEG_TIMEOUT = int(os.environ.get("TRANSCRIBER_FFMPEG_TIMEOUT", "600"))
    # Result cache (re-runs of the same file/params return instantly).
    RESULT_CACHE_ENTRIES = int(os.environ.get("TRANSCRIBER_RESULT_CACHE", "8"))
    # Throttle UI updates during streaming so we don't flood the browser.
    STREAM_YIELD_INTERVAL_S = 0.25


SPEED_PRESETS = {
    "quality  (most accurate, slowest)": dict(beam_size=5, best_of=5),
    "fast     (recommended, ~2x quicker)": dict(beam_size=2, best_of=1),
    "turbo    (quickest, minor accuracy drop)": dict(beam_size=1, best_of=1),
}

# Speech models offered in the UI: name -> (label, download size).
MODELS = {
    "large-v3-turbo": ("Recommended", "1.6 GB"),
    "swahili": ("Swahili only", "1.6 GB"),
    "large-v3": ("Largest and slowest", "3 GB"),
    "small": ("Small, for older computers", "500 MB"),
    "base": ("Very small, for rough drafts", "150 MB"),
    "tiny": ("Smallest, least accurate", "80 MB"),
}
DEFAULT_MODEL = "large-v3-turbo"
CANTONESE_MODELS = ("large-v3-turbo", "large-v3")

# Language names offered in the UI -> codes accepted by Whisper.
LANGUAGES = [
    ("Auto-detect", ""),
    ("Afrikaans", "af"),
    ("Albanian", "sq"),
    ("Amharic", "am"),
    ("Arabic", "ar"),
    ("Armenian", "hy"),
    ("Assamese", "as"),
    ("Azerbaijani", "az"),
    ("Bashkir", "ba"),
    ("Basque", "eu"),
    ("Belarusian", "be"),
    ("Bengali", "bn"),
    ("Bosnian", "bs"),
    ("Breton", "br"),
    ("Bulgarian", "bg"),
    ("Burmese", "my"),
    ("Cantonese", "yue"),
    ("Catalan", "ca"),
    ("Chinese", "zh"),
    ("Croatian", "hr"),
    ("Czech", "cs"),
    ("Danish", "da"),
    ("Dutch", "nl"),
    ("English", "en"),
    ("Estonian", "et"),
    ("Faroese", "fo"),
    ("Finnish", "fi"),
    ("French", "fr"),
    ("Galician", "gl"),
    ("Georgian", "ka"),
    ("German", "de"),
    ("Greek", "el"),
    ("Gujarati", "gu"),
    ("Haitian Creole", "ht"),
    ("Hausa", "ha"),
    ("Hawaiian", "haw"),
    ("Hebrew", "he"),
    ("Hindi", "hi"),
    ("Hungarian", "hu"),
    ("Icelandic", "is"),
    ("Indonesian", "id"),
    ("Italian", "it"),
    ("Japanese", "ja"),
    ("Javanese", "jw"),
    ("Kannada", "kn"),
    ("Kazakh", "kk"),
    ("Khmer", "km"),
    ("Korean", "ko"),
    ("Lao", "lo"),
    ("Latin", "la"),
    ("Latvian", "lv"),
    ("Lingala", "ln"),
    ("Lithuanian", "lt"),
    ("Luxembourgish", "lb"),
    ("Macedonian", "mk"),
    ("Malagasy", "mg"),
    ("Malay", "ms"),
    ("Malayalam", "ml"),
    ("Maltese", "mt"),
    ("Maori", "mi"),
    ("Marathi", "mr"),
    ("Mongolian", "mn"),
    ("Nepali", "ne"),
    ("Norwegian", "no"),
    ("Norwegian Nynorsk", "nn"),
    ("Occitan", "oc"),
    ("Pashto", "ps"),
    ("Persian", "fa"),
    ("Polish", "pl"),
    ("Portuguese", "pt"),
    ("Punjabi", "pa"),
    ("Romanian", "ro"),
    ("Russian", "ru"),
    ("Sanskrit", "sa"),
    ("Serbian", "sr"),
    ("Shona", "sn"),
    ("Sindhi", "sd"),
    ("Sinhala", "si"),
    ("Slovak", "sk"),
    ("Slovenian", "sl"),
    ("Somali", "so"),
    ("Spanish", "es"),
    ("Sundanese", "su"),
    ("Swahili", "sw"),
    ("Swedish", "sv"),
    ("Tagalog", "tl"),
    ("Tajik", "tg"),
    ("Tamil", "ta"),
    ("Tatar", "tt"),
    ("Telugu", "te"),
    ("Thai", "th"),
    ("Tibetan", "bo"),
    ("Turkish", "tr"),
    ("Turkmen", "tk"),
    ("Ukrainian", "uk"),
    ("Urdu", "ur"),
    ("Uzbek", "uz"),
    ("Vietnamese", "vi"),
    ("Welsh", "cy"),
    ("Yiddish", "yi"),
    ("Yoruba", "yo"),
]

# Lowest silhouette score at which auto-detect reports more than one speaker.
# Single voices typically score 0.1-0.3, and two distinct voices 0.25 and up.
MIN_SPEAKER_SEPARATION = 0.25

DEFAULT_VAD_SILENCE_MS = 300
DEFAULT_VAD_PAD_MS = 200

# ─── Logging / observability ────────────────────────────────────────────────

logger = logging.getLogger("transcriber")
logging.basicConfig(
    level=os.environ.get("TRANSCRIBER_LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)


def log_event(event: str, **fields) -> None:
    """Emit one structured JSON line per request milestone."""
    rec = {"event": event, "ts": round(time.time(), 3), **fields}
    logger.info(json.dumps(rec, ensure_ascii=False))


# ─── Model loading ──────────────────────────────────────────────────────────

def is_downloaded(size: str) -> bool:
    """Whether a model is already on this computer."""
    if size == "swahili":
        return swahili.is_downloaded()
    try:
        download_model(size, local_files_only=True)
        return True
    except (OSError, ValueError):
        return False


def load_model(size: str) -> Tuple[WhisperModel, str]:
    """Load a model on the best working device; return it and the device name.

    TRANSCRIBER_DEVICE: "auto" (default) prefers an NVIDIA card, "cuda" insists
    on one, and "cpu" never uses it.
    """
    wanted = os.environ.get("TRANSCRIBER_DEVICE", "auto").lower()
    attempts = []
    if wanted == "cuda" or (wanted == "auto" and ctranslate2.get_cuda_device_count()):
        attempts += [("cuda", "int8_float16"), ("cuda", "int8")]
    if wanted != "cuda":
        attempts.append(("cpu", "int8"))

    for n, (device, compute_type) in enumerate(attempts, 1):
        try:
            # Without a worker per allowed job, one model serializes its callers.
            source = str(swahili.FOLDER) if size == "swahili" else size
            model = WhisperModel(source, device=device, compute_type=compute_type,
                                 num_workers=Config.MAX_CONCURRENT)
            if device == "cuda":
                # Missing CUDA libraries only show up on first use, so use it now.
                silence = np.zeros(Config.SR, dtype=np.float32)
                list(model.transcribe(silence, language="en", beam_size=1,
                                      max_new_tokens=1)[0])
            if size == "swahili":
                model = swahili.SwahiliModel(model)
            return model, device
        except (RuntimeError, ValueError) as e:
            if n == len(attempts):
                raise
            log_event("device_unavailable", device=device,
                      compute_type=compute_type, error=str(e))
    raise AssertionError("unreachable")


# ─── Model cache (thread-safe, LRU) ─────────────────────────────────────────

class ModelCache:
    """LRU cache of WhisperModel instances with per-size load locking.

    The previous code used a bare dict with no locking — under concurrent
    Gradio requests two callers could simultaneously load the same model size,
    wasting memory and CPU. This fixes that and bounds residency.
    """

    def __init__(self, max_entries: int):
        self._lock = threading.Lock()
        self._models: "OrderedDict[str, WhisperModel]" = OrderedDict()
        self._load_locks: dict[str, threading.Lock] = {}
        self._max = max_entries

    def get(self, size: str) -> WhisperModel:
        # Fast path: already resident.
        with self._lock:
            if size in self._models:
                self._models.move_to_end(size)
                return self._models[size]
            load_lock = self._load_locks.setdefault(size, threading.Lock())

        # Load outside the global lock so a different size can be served
        # concurrently; but serialize loads of the *same* size.
        with load_lock:
            with self._lock:
                if size in self._models:
                    self._models.move_to_end(size)
                    return self._models[size]
            t0 = time.time()
            log_event("model_load_start", size=size)
            model, device = load_model(size)
            log_event("model_load_end", size=size, device=device,
                      seconds=round(time.time() - t0, 2))
            with self._lock:
                self._models[size] = model
                self._models.move_to_end(size)
                while len(self._models) > self._max:
                    evicted, _ = self._models.popitem(last=False)
                    log_event("model_evicted", size=evicted)
            return model


_model_cache = ModelCache(Config.MAX_MODELS_IN_CACHE)


def get_model(size: str) -> WhisperModel:
    return _model_cache.get(size)


# ─── Result cache ───────────────────────────────────────────────────────────

class ResultCache:
    def __init__(self, max_entries: int):
        self._lock = threading.Lock()
        self._cache: "OrderedDict[tuple, tuple]" = OrderedDict()
        self._max = max_entries

    def get(self, key):
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            return None

    def put(self, key, value) -> None:
        with self._lock:
            self._cache[key] = value
            self._cache.move_to_end(key)
            while len(self._cache) > self._max:
                self._cache.popitem(last=False)


_result_cache = ResultCache(Config.RESULT_CACHE_ENTRIES)


def file_hash(path: str) -> Optional[str]:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()[:16]
    except OSError:
        return None


# ─── Audio I/O ──────────────────────────────────────────────────────────────

def probe_duration(path: str) -> float:
    """Read the duration of the decoded WAV without requiring ffprobe."""
    try:
        return float(sf.info(path).duration)
    except (OSError, RuntimeError, ValueError):
        return 0.0


def extract_wav(input_path: str, out_path: str) -> None:
    """Decode anything ffmpeg understands -> 16kHz mono s16 WAV.

    Always called once and shared by both Whisper and diarization, which
    removes the original bug where Whisper read the raw upload while
    diarization read a separately-decoded WAV (double decode + possible
    timestamp drift between the two paths).
    """
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
        "-i", input_path,
        "-ac", "1", "-ar", str(Config.SR),
        "-sample_fmt", "s16",
        out_path,
    ]
    t0 = time.time()
    try:
        result = subprocess.run(cmd, capture_output=True, timeout=Config.FFMPEG_TIMEOUT)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"ffmpeg timed out after {Config.FFMPEG_TIMEOUT}s")
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg error: {result.stderr.decode(errors='replace')[:2000]}"
        )
    log_event("ffmpeg_done", seconds=round(time.time() - t0, 2))


def read_wav_mono(wav_path: str) -> Tuple[np.ndarray, int]:
    """Read the 16kHz mono WAV as float32 WITHOUT librosa resampling.

    librosa.load() decodes + resamples + normalizes; since ffmpeg already
    produced 16kHz mono s16, that work is pure waste and also holds the whole
    signal in RAM twice. soundfile reads directly into a float32 view.
    """
    import soundfile as sf
    y, sr = sf.read(wav_path, dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1, dtype="float32")
    return np.ascontiguousarray(y), int(sr)


# ─── Formatting helpers ─────────────────────────────────────────────────────

def format_timestamp(seconds: float) -> str:
    millis = int(round(seconds * 1000))
    h, millis = divmod(millis, 3_600_000)
    m, millis = divmod(millis, 60_000)
    s, millis = divmod(millis, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{millis:03d}"


def render_plain(segs) -> str:
    return " ".join(s.text.strip() for s in segs if s.text.strip())


def _speaker_prefix(seg, diar_segs) -> str:
    return f"{assign_speaker(seg.start, seg.end, diar_segs)}: " if diar_segs else ""


def render_timestamped(segs, diar_segs=()) -> str:
    return "\n".join(
        f"[{s.start:.1f}s] {_speaker_prefix(s, diar_segs)}{s.text.strip()}"
        for s in segs if s.text.strip())


def render_srt(segs, diar_segs=()) -> str:
    lines: List[str] = []
    spoken = [s for s in segs if s.text.strip()]
    for i, s in enumerate(spoken, 1):
        lines += [str(i),
                  f"{format_timestamp(s.start)} --> {format_timestamp(s.end)}",
                  _speaker_prefix(s, diar_segs) + s.text.strip(), ""]
    return "\n".join(lines)


def write_transcript(text: str, ext: str) -> str:
    """Write a transcript to its own file for this session and return the path."""
    os.makedirs(SESSION_DIR, exist_ok=True)
    fd, path = tempfile.mkstemp(prefix=f"transcript_{int(time.time())}_",
                                suffix=f".{ext}", dir=SESSION_DIR)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
    return path


def render_with_speakers(segs, diar_segs) -> str:
    """Group consecutive segments by speaker, like the original UI output."""
    lines: List[str] = []
    current_speaker = None
    buffer: List[str] = []
    for seg in segs:
        text = seg.text.strip()
        if not text:
            continue
        speaker = assign_speaker(seg.start, seg.end, diar_segs)
        if speaker != current_speaker:
            if buffer:
                lines.append(f"\n{current_speaker}:\n{' '.join(buffer)}")
            current_speaker = speaker
            buffer = [text]
        else:
            buffer.append(text)
    if buffer:
        lines.append(f"\n{current_speaker}:\n{' '.join(buffer)}")
    return "\n".join(lines).strip()


def describe_duration(seconds: float) -> str:
    seconds = max(1, round(seconds))
    if seconds < 90:
        return f"{seconds} second{'s' if seconds != 1 else ''}"
    return f"{seconds / 60:.0f} minutes"


def describe_result(info, requested_language, diar_segs, seconds) -> str:
    """One plain sentence or two about a finished transcription."""
    language = {code: name for name, code in LANGUAGES}.get(info.language,
                                                            info.language)
    parts = [language]
    speakers = len({s[2] for s in diar_segs})
    if speakers:
        parts.append(f"{speakers} speaker{'s' if speakers != 1 else ''}")
    parts.append(f"{describe_duration(info.duration)} of audio")
    text = f"Done in {describe_duration(seconds)}: {', '.join(parts)}."
    if not requested_language and info.language_probability < 0.6:
        text += (f" {language} is a guess. If it is wrong, choose the language "
                 "and try again.")
    return text


# ─── Diarization ────────────────────────────────────────────────────────────

def diarize_mfcc(wav_path: str, whisper_segments, num_speakers: Optional[int] = None):
    """Speaker diarization using MFCC embeddings + agglomerative clustering.

    Improvements:
      - Reads WAV via soundfile (no librosa resample/normalize waste)
      - Skips tiny segments (<0.3s)
      - Excludes MFCC 0 to reduce energy/loudness bias
      - Dynamically finds optimal cluster count via Silhouette Coefficient
      - Gracefully falls back to 1 speaker if Silhouette Score is low (<0.25)
    """
    import librosa
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import silhouette_score

    SR = Config.SR
    N_MFCC = 20
    MIN_DURATION = 0.3

    y, _ = read_wav_mono(wav_path)

    embeddings: List[np.ndarray] = []
    valid_segs = []
    for seg in whisper_segments:
        duration = seg.end - seg.start
        if duration < MIN_DURATION:
            continue
        start_i = int(seg.start * SR)
        end_i = int(seg.end * SR)
        chunk = y[start_i:end_i]
        if len(chunk) < int(MIN_DURATION * SR):
            continue
        # Extract MFCCs
        mfcc = librosa.feature.mfcc(y=chunk, sr=SR, n_mfcc=N_MFCC)
        # Exclude MFCC 0 (index 0) because it correlates with volume/loudness.
        mfcc_feat = mfcc[1:]
        # Use only the mean of the MFCCs across the segment. Standard deviations
        # introduce intra-segment noise (like brief pauses) that confuses clustering.
        emb = np.mean(mfcc_feat, axis=1)
        embeddings.append(emb)
        valid_segs.append(seg)

    if not valid_segs:
        return []
    # 0 / None means auto-detect; 1 is a real answer, not a request to guess.
    n = int(num_speakers) if num_speakers and int(num_speakers) > 0 else None
    if n is not None and n > len(valid_segs):
        raise ValueError(f"{n} speakers requested, but only {len(valid_segs)} "
                         "usable speech segment(s) were found")
    if n == 1 or len(valid_segs) == 1:
        return [(seg.start, seg.end, "SPEAKER_00") for seg in valid_segs]

    X = StandardScaler().fit_transform(np.asarray(embeddings))

    if n is None:
        # Determine the number of speakers automatically using the Silhouette Coefficient
        max_k = min(5, len(X) - 1)
        if max_k < 2:
            n_clusters = 1
        else:
            best_score = -1
            best_k = 1
            for k in range(2, max_k + 1):
                clustering = AgglomerativeClustering(
                    n_clusters=k,
                    metric="euclidean",
                    linkage="ward",
                )
                cluster_labels = clustering.fit_predict(X)
                score = silhouette_score(X, cluster_labels)
                if score > best_score:
                    best_score = score
                    best_k = k
            
            # Clustering always finds some split, even within one voice, so only
            # believe a clear one.
            if best_score < MIN_SPEAKER_SEPARATION:
                n_clusters = 1
            else:
                n_clusters = best_k
    else:
        n_clusters = n

    if n_clusters <= 1:
        labels = np.zeros(len(X), dtype=int)
    else:
        clustering = AgglomerativeClustering(
            n_clusters=n_clusters,
            metric="euclidean",
            linkage="ward",
        )
        labels = clustering.fit_predict(X)

    return [(seg.start, seg.end, f"SPEAKER_{label:02d}")
            for seg, label in zip(valid_segs, labels)]


def name_speakers(diar_segs):
    """Replace SPEAKER_nn with Speaker 1, 2, ... in order of first appearance."""
    names: dict = {}
    for _, _, label in sorted(diar_segs, key=lambda s: s[0]):
        names.setdefault(label, f"Speaker {len(names) + 1}")
    return [(start, end, names[label]) for start, end, label in diar_segs]


def assign_speaker(seg_start: float, seg_end: float, diar_segs) -> str:
    """Speaker with the most overlap with the segment, else the nearest one."""
    if not diar_segs:
        return "SPEAKER_00"
    overlap: dict = {}
    for d_start, d_end, spk in diar_segs:
        o = min(seg_end, d_end) - max(seg_start, d_start)
        if o > 0:
            overlap[spk] = overlap.get(spk, 0.0) + o
    if overlap:
        return max(overlap, key=overlap.get)
    return min(diar_segs, key=lambda d: max(d[0] - seg_end, seg_start - d[1]))[2]


# ─── Core transcription (streaming generator) ───────────────────────────────

def _build_cache_key(fhash, model_size, speed_label, lang, fmt,
                     diar, n_spk, vad_sil, vad_pad, names):
    return (fhash, model_size, speed_label, lang, fmt, diar, n_spk, vad_sil,
            vad_pad, names)


def run_transcription(
    audio_file, model_size, speed_label, language,
    output_format, enable_diarization, num_speakers,
    vad_silence_ms, vad_pad_ms, names="",
):
    """Streaming generator of (status message, transcript, file path).

    The transcript grows as segments arrive; the path is only set at the end.
    """
    if audio_file is None:
        yield "Add a recording first.", "", None
        return

    lang = (language or "").strip().lower() or None
    if lang == "yue" and model_size not in CANTONESE_MODELS:
        yield ("Cantonese needs a larger model. Under Speech model, choose "
               f"{MODELS[DEFAULT_MODEL][0]}."), "", None
        return
    if lang == "sw" and model_size == DEFAULT_MODEL:
        model_size = "swahili"
    elif model_size == "swahili" and lang not in (None, "sw"):
        yield ("The Swahili model only knows Swahili. Under Speech model, choose "
               f"{MODELS[DEFAULT_MODEL][0]}."), "", None
        return
    if model_size == "swahili":
        lang = "sw"
    # A cleared number field arrives as None.
    if vad_silence_ms is None:
        vad_silence_ms = DEFAULT_VAD_SILENCE_MS
    if vad_pad_ms is None:
        vad_pad_ms = DEFAULT_VAD_PAD_MS
    names = " ".join((names or "").split()) or None
    preset = SPEED_PRESETS[speed_label]
    n_spk_req = int(num_speakers) if num_speakers and int(num_speakers) > 0 else None
    req_t0 = time.time()
    log_event("request_start", model=model_size, mode=speed_label,
              language=lang, format=output_format, diar=enable_diarization,
              n_speakers=n_spk_req)

    # ── Cache hit short-circuit ──
    fhash = file_hash(audio_file)
    key = _build_cache_key(fhash, model_size, speed_label, lang, output_format,
                           enable_diarization, n_spk_req, vad_silence_ms, vad_pad_ms,
                           names)
    cached = _result_cache.get(key) if fhash else None
    if cached is not None:
        log_event("cache_hit", key=str(key))
        status, text, path = cached
        if not os.path.exists(path):  # temp files get cleaned up under us
            path = write_transcript(text, os.path.splitext(path)[1].lstrip("."))
            _result_cache.put(key, (status, text, path))
        yield status, text, path
        return

    # The queue's concurrency_limit decides how many of these run at once. Do not
    # hold a lock here: a cancelled job may never get to release it.
    try:
        yield from _transcribe_stream(
            audio_file, model_size, preset, lang, output_format,
            enable_diarization, n_spk_req, vad_silence_ms, vad_pad_ms,
            names, req_t0, key,
        )
    except Exception as e:
        log_event("request_error", error=str(e))
        logger.exception("transcription failed")
        yield f"Error: {e}", "", None


def _transcribe_stream(
    audio_file, model_size, preset, lang, output_format,
    enable_diarization, n_spk_req, vad_silence_ms, vad_pad_ms,
    names, req_t0, cache_key,
):
    os.makedirs(SESSION_DIR, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=SESSION_DIR) as tmp:
        wav_path = os.path.join(tmp, "audio.wav")

        # 1) Single shared WAV extraction (fixes the double-decode bug).
        yield "Reading the recording…", "", None
        try:
            extract_wav(audio_file, wav_path)
        except Exception as e:
            yield f"This file could not be read as audio: {e}", "", None
            return

        duration = probe_duration(wav_path)
        if duration and duration > Config.MAX_AUDIO_MINUTES * 60:
            yield (f"File too long ({duration/60:.0f} min > "
                   f"{Config.MAX_AUDIO_MINUTES} min limit). Split it first."), "", None
            return

        # 2) Load model (cached) and start transcription.
        model_note = ""
        if model_size == "swahili" and not is_downloaded(model_size):
            message = "Downloading the Swahili speech model (1.6 GB, only once)…"
            yield message, "", None
            try:
                shown = -1
                for share in swahili.download():
                    if int(share * 100) > shown:
                        shown = int(share * 100)
                        yield f"{message} {shown}%", "", None
            except (OSError, httpx.HTTPError) as e:
                log_event("swahili_download_failed", error=str(e))
                model_size = DEFAULT_MODEL
                model_note = (" The Swahili model could not be downloaded, so the "
                              "general one was used. It makes more mistakes in Swahili.")
        if is_downloaded(model_size):
            yield "Getting the speech model ready…", "", None
        else:
            size = MODELS[model_size][1] if model_size in MODELS else "large"
            yield (f"Downloading the speech model ({size}). This happens once and "
                   "can take several minutes on a slow connection. Transcription "
                   "starts by itself when it finishes."), "", None
        model = get_model(model_size)

        yield "Listening…", "", None
        t_trans_start = time.time()
        segments, info = model.transcribe(
            wav_path,
            language=lang,
            beam_size=preset["beam_size"],
            best_of=preset["best_of"],
            temperature=0.0,
            vad_filter=True,
            vad_parameters=dict(
                min_silence_duration_ms=int(vad_silence_ms),
                speech_pad_ms=int(vad_pad_ms),
            ),
            word_timestamps=True,  # segment times follow the words, not pauses
            condition_on_previous_text=False,
            hotwords=names,
        )
        log_event("language_detected", language=info.language,
                  probability=round(float(info.language_probability), 3),
                  duration=round(float(info.duration), 2))

        # 3) STREAM segments — the single biggest latency/UX win.
        collected: List = []
        preview_lines: List[str] = []
        t_first = None
        last_yield = 0.0

        for seg in segments:
            if t_first is None:
                t_first = time.time() - t_trans_start
                log_event("first_segment", seconds=round(t_first, 2),
                          mode=model_size)
            text = seg.text.strip()
            collected.append(seg)
            if output_format == "Timestamped text":
                preview_lines.append(f"[{seg.start:.1f}s] {text}")
            else:
                preview_lines.append(text)

            now = time.time()
            throttle = now - last_yield >= Config.STREAM_YIELD_INTERVAL_S
            if throttle or len(collected) == 1:
                done = f" {min(99, 100 * seg.end / duration):.0f}%" if duration else ""
                yield f"Writing down what is said…{done}", "\n".join(preview_lines), None
                last_yield = now

        trans_seconds = time.time() - t_trans_start
        log_event("transcription_done",
                  seconds=round(trans_seconds, 2),
                  audio_seconds=round(float(info.duration), 2),
                  rtf=round(trans_seconds / float(info.duration), 3)
                      if info.duration else None,
                  segments=len(collected),
                  first_segment_s=round(t_first, 2) if t_first else None)

        if not collected:
            yield "No speech was found in this recording.", "", None
            return

        # 4) Optional diarization (failure -> fall back to plain, never lose work).
        diar_segs = []
        diar_error = None
        if enable_diarization:
            yield "Working out who is speaking…", "\n".join(preview_lines), None
            try:
                diar_segs = diarize_mfcc(wav_path, collected, n_spk_req)
                log_event("diarization_done",
                          speakers=len({s[2] for s in diar_segs}),
                          seconds=round(time.time() - t_trans_start - trans_seconds, 2))
                diar_segs = name_speakers(diar_segs)
                if not diar_segs:
                    diar_error = "every speech segment was too short to analyse"
            except Exception as e:
                diar_error = str(e)
                log_event("diarization_failed", error=diar_error)

        # 5) Final render in the chosen format.
        if output_format == "SRT subtitles":
            transcript_text = render_srt(collected, diar_segs)
        elif output_format == "Timestamped text":
            transcript_text = render_timestamped(collected, diar_segs)
        elif diar_segs:
            transcript_text = render_with_speakers(collected, diar_segs)
        else:
            transcript_text = render_plain(collected)

        ext = "srt" if output_format == "SRT subtitles" else "txt"
        stable_path = write_transcript(transcript_text, ext)

        status = describe_result(info, lang, diar_segs, time.time() - req_t0)
        if diar_error:
            status += (f" Speaker identification failed: {diar_error}. "
                       "Showing the transcript without speaker labels.")
        status += model_note

        # Cache for instant re-runs.
        if cache_key[0] is not None and not diar_error and not model_note:
            _result_cache.put(cache_key, (status, transcript_text, stable_path))

        log_event("request_done",
                  total_seconds=round(time.time() - req_t0, 2))
        yield status, transcript_text, stable_path


# ── UI ───────────────────────────────────────────────────────────────────────

def load_css() -> str:
    """Page styles with the font built in, so nothing is fetched online."""
    faces = ""
    for name, characters in (
        ("font-latin-ext", "U+0100-02BA, U+02BD-02C5, U+02C7-02CC, U+02CE-02D7, "
                           "U+1E00-1E9F, U+1EF2-1EFF, U+2C60-2C7F, U+A720-A7FF"),
        ("font-latin", "U+0000-00FF, U+0131, U+0152-0153, U+02BB-02BC, U+02C6, "
                       "U+02DA, U+02DC, U+2000-206F, U+20AC, U+2122"),
    ):
        data = base64.b64encode((ASSETS / f"{name}.woff2").read_bytes()).decode()
        faces += ("@font-face { font-family: 'Atkinson Hyperlegible Next'; "
                  "font-weight: 200 800; font-display: swap; "
                  f"src: url(data:font/woff2;base64,{data}) format('woff2'); "
                  f"unicode-range: {characters}; }}\n")
    return faces + read_asset("style.css")


def make_theme():
    """Point Gradio's own colours at the variables in style.css."""
    both = dict(
        body_background_fill="var(--sky-low)", body_text_color="var(--ink)",
        body_text_color_subdued="var(--soft)",
        background_fill_primary="var(--sheet)", background_fill_secondary="var(--field)",
        border_color_primary="var(--line)", border_color_accent="var(--pen)",
        color_accent_soft="var(--field)",
        block_background_fill="var(--sheet)", block_border_color="var(--line)",
        block_title_text_color="var(--ink)", block_label_text_color="var(--ink)",
        block_label_background_fill="var(--sheet)", block_info_text_color="var(--soft)",
        input_background_fill="var(--field)", input_border_color="var(--line)",
        input_border_color_focus="var(--pen)", input_placeholder_color="var(--soft)",
        checkbox_background_color="var(--sheet)", checkbox_border_color="var(--soft)",
        checkbox_background_color_selected="var(--pen)",
        checkbox_border_color_selected="var(--pen)",
        checkbox_label_background_fill="var(--field)",
        checkbox_label_background_fill_selected="var(--field)",
        checkbox_label_text_color="var(--ink)",
        checkbox_label_text_color_selected="var(--ink)",
        checkbox_label_border_color="var(--line)",
        checkbox_label_border_color_selected="var(--pen)",
        button_primary_background_fill="var(--pen)",
        button_primary_background_fill_hover="var(--pen-deep)",
        button_primary_text_color="var(--on-pen)",
        button_primary_border_color="var(--pen)",
        button_secondary_background_fill="var(--sheet)",
        button_secondary_background_fill_hover="var(--field)",
        button_secondary_text_color="var(--ink)",
        button_secondary_border_color="var(--line)",
        button_cancel_background_fill="var(--sheet)",
        button_cancel_background_fill_hover="var(--field)",
        button_cancel_text_color="var(--stop)",
        button_cancel_border_color="var(--line)",
    )
    return gr.themes.Base(
        font=["Atkinson Hyperlegible Next", "system-ui", "sans-serif"],
    ).set(
        **both, **{f"{name}_dark": value for name, value in both.items()},
        block_title_text_weight="650", block_radius="10px", input_radius="8px",
        block_border_width="1px", input_border_width="1px",
        checkbox_label_border_width="1px", button_border_width="1px",
    )


def read_asset(name: str) -> str:
    return (ASSETS / name).read_text(encoding="utf-8")


def step_title(number: int, text: str):
    gr.HTML(f"<h2><b>{number}</b>{text}</h2>", elem_classes="step")


# Gradio follows the computer's light or dark setting. This page is light unless
# the person presses the sun, and it remembers their choice.
LOAD_LOOK_JS = """() => {
    const dark = localStorage.getItem("transcriber-look") === "dark";
    for (const e of [document.documentElement, document.body]) e.classList.remove("dark");
    document.body.classList.toggle("dark", dark);
    // Lets the page's colours fade into each other instead of jumping.
    const colours = ["--sheet", "--ink", "--soft", "--line", "--field", "--pen",
                     "--pen-deep", "--on-pen", "--stop"];
    for (const name of colours) {
        try {
            CSS.registerProperty({name, syntax: "<color>", inherits: true, initialValue: "gray"});
        } catch { /* already done, or an older browser */ }
    }
    setTimeout(() => {
        document.body.style.transition = colours.map((name) => name + " .9s").join(", ");
    }, 300);
}"""
# The switch plays a sunset or a sunrise (see style.css); the page changes its own
# colours halfway, at dusk. Pressing it again meanwhile skips to the end.
SWITCH_LOOK_JS = """() => {
    if (window.finishSky) return window.finishSky();
    const body = document.body, dark = !body.classList.contains("dark");
    localStorage.setItem("transcriber-look", dark ? "dark" : "light");
    const change = () => body.classList.toggle("dark", dark);
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) return change();
    body.classList.add(dark ? "setting" : "rising");
    const timers = [setTimeout(change, dark ? 2600 : 3400), setTimeout(() => window.finishSky(), 6050)];
    window.finishSky = () => {
        timers.forEach(clearTimeout);
        change();
        body.classList.remove("setting", "rising");
        window.finishSky = null;
    };
}"""

# While it works, the bird sits on a wire and moves along it with the percentage.
MOVE_BIRD_JS = """(status) => {
    const wire = document.querySelector("#wire"), done = /(\\d+)%/.exec(status || "");
    if (done) wire.style.setProperty("--done", done[1] / 100);
    else if (!/^Working out/.test(status || "")) wire.style.setProperty("--done", 0);
}"""

with gr.Blocks(title="Chiriku", fill_width=True) as demo:
    gr.HTML(read_asset("scene.html"), elem_id="scene")
    gr.HTML(f"""<div class="row">{read_asset("bird.svg")}<div><h1>Chiriku</h1>
        <p>Turns recordings into text, privately on your computer.</p>
        </div></div>""", elem_id="masthead")
    look_btn = gr.Button("Change between day and night", elem_id="look", size="sm")

    with gr.Column(elem_id="card"):
        step_title(1, "Add your recording")
        audio_input = gr.File(
            show_label=False, elem_id="recording", height=130,
            file_types=[".mp3", ".wav", ".m4a", ".flac", ".ogg", ".oga",
                        ".opus", ".aac", ".wma", ".amr", ".aiff", ".aif",
                        ".mp4", ".m4v", ".mkv", ".mov", ".avi", ".webm",
                        ".wmv", ".flv", ".mpg", ".mpeg", ".3gp"],
        )
        step_title(2, "Choose the language")
        language = gr.Dropdown(
            LANGUAGES, value="", label="Language spoken", show_label=False,
            elem_id="language",
        )
        with gr.Accordion("More options: speakers, subtitles, names", open=False,
                          elem_id="more"):
            output_format = gr.Radio(
                [("Plain text", "Plain text"),
                 ("Text with times", "Timestamped text"),
                 ("Subtitles (.srt)", "SRT subtitles")],
                value="Plain text", label="Save as",
            )
            enable_diarization = gr.Checkbox(
                label="Label who is speaking", value=False
            )
            num_speakers = gr.Number(
                label="How many people speak?", visible=False,
                info="More reliable if you enter it. 0 works it out for you",
                value=0, minimum=0, maximum=20, precision=0,
            )
            names = gr.Textbox(
                label="Names and special terms",
                placeholder="e.g. Wanjiku, Nakuru, M-Pesa",
                info="Helps with spelling. Separate them with commas",
                max_lines=2,
            )
            model_size = gr.Dropdown(
                [(f"{label} ({size} download)", name)
                 for name, (label, size) in MODELS.items()],
                value=DEFAULT_MODEL, label="Speech model",
                info="Downloaded once, the first time you use it",
            )
            with gr.Accordion("Fine tuning", open=False):
                speed_choice = gr.Radio(
                    list(zip(("Most careful", "Balanced", "Fastest"),
                             SPEED_PRESETS)),
                    value=list(SPEED_PRESETS)[1],
                    label="Speed or accuracy",
                )
                vad_silence_ms = gr.Number(
                    label="Pause that starts a new segment (milliseconds)",
                    value=DEFAULT_VAD_SILENCE_MS,
                    minimum=50, maximum=2000, precision=0,
                    info="Lower gives more, shorter segments",
                )
                vad_pad_ms = gr.Number(
                    label="Audio kept around speech (milliseconds)",
                    value=DEFAULT_VAD_PAD_MS,
                    minimum=0, maximum=500, precision=0,
                    info="Raise it if the start or end of words is cut off",
                )
        step_title(3, "Get your text")
        run_btn = gr.Button("Transcribe", variant="primary", elem_id="go")
        cancel_btn = gr.Button("Cancel", variant="stop", visible=False,
                               elem_id="stop")

    with gr.Column(elem_id="result"):
        status_text = gr.Markdown("", elem_id="status")
        gr.HTML(f"""<svg class="line" viewBox="0 0 100 10" preserveAspectRatio="none"
            aria-hidden="true"><path d="M0 1Q50 13 100 1"/></svg>
            <div class="perch">{read_asset("bird.svg")}</div>""", elem_id="wire")
        output_text = gr.Textbox(
            label="Your transcript", lines=4, max_lines=24, interactive=False,
            elem_id="transcript", buttons=["copy"],
            placeholder="Your words will appear here.",
        )
        download_file = gr.DownloadButton(
            "Download transcript", interactive=False, elem_id="save",
        )

    gr.HTML("<p>Chiriku is Swahili for a finch, and for someone who talks a lot. "
            "This one listens, and writes it down.</p>", elem_id="meaning")

    inputs = [audio_input, model_size, speed_choice, language,
              output_format, enable_diarization, num_speakers,
              vad_silence_ms, vad_pad_ms, names]
    quick = dict(queue=False, api_visibility="private")

    demo.load(fn=None, js=LOAD_LOOK_JS)
    look_btn.click(fn=None, js=SWITCH_LOOK_JS)
    status_text.change(fn=None, inputs=status_text, js=MOVE_BIRD_JS)
    enable_diarization.change(
        lambda on: gr.update(visible=on), enable_diarization, num_speakers, **quick)

    # Cancel is only shown while there is something to cancel.
    run_btn.click(lambda: (gr.update(interactive=False), gr.update(visible=True)),
                  None, [download_file, cancel_btn], **quick)
    run_event = run_btn.click(
        fn=run_transcription,
        inputs=inputs,
        outputs=[status_text, output_text, download_file],
        show_progress="hidden",  # it would cover the text; the status line shows it
        concurrency_limit=Config.MAX_CONCURRENT,
    )
    run_event.then(
        lambda path: (gr.update(interactive=bool(path)), gr.update(visible=False)),
        download_file, [download_file, cancel_btn], **quick)
    cancel_btn.click(lambda: gr.update(visible=False), None, cancel_btn,
                     cancels=[run_event], **quick)


def main():
    # Exit normally on these, so the session folder is removed.
    for name in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), lambda *_: sys.exit(0))
    log_event("server_start",
              max_concurrent=Config.MAX_CONCURRENT,
              max_models=Config.MAX_MODELS_IN_CACHE)
    demo.launch(
        share=False, server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
        # Port: GRADIO_SERVER_PORT if set, else the first free one from 7860 up,
        # so opening the app twice works.
        theme=make_theme(), css=load_css(), footer_links=[],
        favicon_path=ASSETS / "icon.ico",
        inbrowser=getattr(sys, "frozen", False) and
                  os.environ.get("TRANSCRIBER_NO_BROWSER") != "1",
        # Prevent queue from silently dropping long jobs; allow one active +
        # a small queue. Tune to your hardware.
        max_threads=Config.MAX_CONCURRENT + 1,
    )


if __name__ == "__main__":
    main()

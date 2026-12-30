"""Fast tests: no model downloads, no network. Run: python -m pytest tests"""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import app
import swahili
import transcribe_diarize as cli

SR = 16000


def seg(start, end, text):
    return SimpleNamespace(start=start, end=end, text=text)


SEGMENTS = [seg(2 * i, 2 * i + 2, f"line {i}") for i in range(6)]


@pytest.fixture
def wav(tmp_path):
    """Six 2-second turns alternating between a low and a high buzzing voice."""
    t = np.arange(SR * 2) / SR
    rng = np.random.default_rng(0)

    def voice(f0):
        tone = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 12))
        return 0.1 * tone + rng.normal(0, 0.005, len(t))

    path = tmp_path / "talk.wav"
    sf.write(path, np.concatenate([voice(110 if i % 2 else 260) for i in range(6)]), SR)
    return str(path)


@pytest.fixture
def model(monkeypatch, tmp_path):
    """Replace Whisper with a stub; records the calls made to it."""
    calls = []

    class Stub:
        def transcribe(self, *args, **kwargs):
            calls.append(kwargs)
            return iter(SEGMENTS), SimpleNamespace(
                language="en", language_probability=1.0, duration=12.0)

    monkeypatch.setattr(app, "get_model", lambda size: Stub())
    monkeypatch.setattr(app, "is_downloaded", lambda size: True)
    monkeypatch.setattr(app, "_result_cache", app.ResultCache(8))
    monkeypatch.setattr(app.tempfile, "tempdir", str(tmp_path))
    return calls


def run(wav, fmt="Plain text", diar=False, speakers=0, silence=300, pad=200,
        lang="", size="tiny"):
    status, text, path = list(app.run_transcription(
        wav, size, list(app.SPEED_PRESETS)[1], lang, fmt, diar, speakers,
        silence, pad))[-1]
    return f"{status} {text}".strip(), path


def speakers_in(result):
    return {s[2] for s in result}


def test_srt_with_speakers_is_still_srt(wav, model):
    _, path = run(wav, "SRT subtitles", diar=True, speakers=2)
    blocks = Path(path).read_text(encoding="utf-8").strip().split("\n\n")
    assert path.endswith(".srt") and len(blocks) == 6
    number, times, text = blocks[1].split("\n")
    assert (number, times) == ("2", "00:00:02,000 --> 00:00:04,000")
    assert text == "Speaker 2: line 1"


def test_timestamps_kept_with_speakers(wav, model):
    text, _ = run(wav, "Timestamped text", diar=True, speakers=2)
    assert "[2.0s] Speaker 2: line 1" in text


def test_srt_numbers_have_no_gaps():
    srt = app.render_srt([seg(0, 1, "a"), seg(1, 2, " "), seg(2, 3, "b")])
    assert [b.split("\n")[0] for b in srt.strip().split("\n\n")] == ["1", "2"]


def test_speaker_count_is_respected(wav):
    assert len(speakers_in(app.diarize_mfcc(wav, SEGMENTS, 1))) == 1
    assert len(speakers_in(app.diarize_mfcc(wav, SEGMENTS, 2))) == 2
    assert len(speakers_in(app.diarize_mfcc(wav, SEGMENTS, None))) == 2


def test_failed_speaker_id_is_reported_and_not_cached(wav, model):
    text, _ = run(wav, diar=True, speakers=10)
    assert "Speaker identification failed: 10 speakers requested" in text
    assert "line 0 line 1" in text
    run(wav, diar=True, speakers=10)
    assert len(model) == 2


def test_cached_result_survives_temp_cleanup(wav, model):
    text, path = run(wav)
    os.remove(path)
    text2, path2 = run(wav)
    assert len(model) == 1 and text2 == text
    assert "line 0" in Path(path2).read_text(encoding="utf-8")


def test_cleared_vad_fields_use_defaults(wav, model):
    run(wav, silence=None, pad=None)
    assert model[0]["vad_parameters"] == {
        "min_silence_duration_ms": 300, "speech_pad_ms": 200}


def test_errors_do_not_show_a_traceback(wav, model, monkeypatch):
    def broken(size):
        raise RuntimeError("boom")
    monkeypatch.setattr(app, "get_model", broken)
    assert run(wav) == ("Error: boom", None)


def test_language_choices_match_whisper():
    from faster_whisper.tokenizer import _LANGUAGE_CODES
    codes = [code for _, code in app.LANGUAGES if code]
    assert sorted(codes) == sorted(_LANGUAGE_CODES)


def test_cantonese_needs_a_large_model(wav, model):
    assert "larger model" in run(wav, lang="yue")[0] and not model
    assert "line 0" in run(wav, lang="yue", size="large-v3-turbo")[0]


def test_transcribe_button_uses_concurrency_setting():
    fn = next(f for f in app.demo.fns.values() if f.fn is app.run_transcription)
    assert fn.concurrency_limit == app.Config.MAX_CONCURRENT


@pytest.mark.skipif("GRADIO_ANALYTICS_ENABLED" not in os.environ
                    or os.environ["GRADIO_ANALYTICS_ENABLED"] == "True",
                    reason="analytics explicitly enabled")
def test_analytics_off():
    assert not app.demo.analytics_enabled


def test_cli_diarize_reads_pyannote_4_output(wav, monkeypatch):
    pytest.importorskip("torch")
    audio_mod = pytest.importorskip("pyannote.audio")
    from pyannote.audio.pipelines.speaker_diarization import DiarizeOutput
    from pyannote.core import Annotation, Segment

    turns = Annotation()
    turns[Segment(0, 2)] = "SPEAKER_00"
    turns[Segment(2, 4)] = "SPEAKER_01"
    real = audio_mod.Pipeline.from_pretrained

    class FakePipeline:
        def to(self, device):
            return self

        def __call__(self, audio, num_speakers=None):
            assert audio["waveform"].shape == (1, SR * 12)
            assert audio["sample_rate"] == SR and num_speakers == 2
            return DiarizeOutput(turns, turns)

    def from_pretrained(*args, **kwargs):
        import inspect
        inspect.signature(real).bind(*args, **kwargs)  # reject unknown arguments
        return FakePipeline()

    monkeypatch.setattr(audio_mod.Pipeline, "from_pretrained", from_pretrained)
    assert cli.diarize(Path(wav), "token", 2) == [
        (0, 2, "SPEAKER_00"), (2, 4, "SPEAKER_01")]


def test_files_stay_in_the_session_folder(wav, model):
    _, path = run(wav)
    assert Path(path).parent == Path(app.SESSION_DIR)


def test_only_stale_session_folders_are_removed(tmp_path, monkeypatch):
    monkeypatch.setattr(app.tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(app.atexit, "register", lambda *a, **k: None)
    old, recent, other = (tmp_path / n for n in (
        "free-transcriber-old", "free-transcriber-recent", "something-else"))
    for folder in (old, recent, other):
        folder.mkdir()
    for folder in (old, other):
        os.utime(folder, (0, 0))
    created = Path(app.make_session_dir())
    assert created.is_dir() and recent.is_dir() and other.is_dir()
    assert not old.exists()


def test_short_segment_gets_nearest_speaker():
    turns = [(0, 2, "SPEAKER_00"), (5, 7, "SPEAKER_01")]
    assert app.assign_speaker(4.7, 4.9, turns) == "SPEAKER_01"
    assert app.assign_speaker(2.1, 2.3, turns) == "SPEAKER_00"
    assert app.assign_speaker(1, 6.5, turns) == "SPEAKER_01"


def test_cli_help_works_without_pyannote(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "pyannote.audio", None)
    monkeypatch.setattr(sys, "argv", ["transcribe_diarize.py", "--help"])
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert exit_info.value.code == 0 and "--hf-token" in capsys.readouterr().out


def test_cli_decodes_without_system_ffmpeg(wav, tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", "")
    out = cli.extract_audio_wav(Path(wav), str(tmp_path))
    assert cli.probe_duration(out) == pytest.approx(12, abs=0.1)


def test_cli_keeps_text_written_before_a_crash(wav, tmp_path, monkeypatch):
    def segments():
        yield from SEGMENTS[:3]
        raise RuntimeError("crash")

    stub = SimpleNamespace(transcribe=lambda *a, **k: (
        segments(), SimpleNamespace(language="en", language_probability=1.0,
                                    duration=12.0)))
    monkeypatch.setattr(cli, "get_whisper", lambda size: stub)
    monkeypatch.setattr(cli, "diarize", lambda *a: [
        (0, 4, "SPEAKER_00"), (4, 12, "SPEAKER_01")])
    out = tmp_path / "out.txt"
    args = SimpleNamespace(mode="fast", model="tiny", language=None, speakers=None)
    with pytest.raises(RuntimeError):
        cli.transcribe_with_speakers(Path(wav), args, "token", out)
    assert out.read_text(encoding="utf-8") == (
        "SPEAKER_00:\nline 0 line 1\n\nSPEAKER_01:\nline 2")


def test_weak_separation_counts_as_one_speaker(wav, monkeypatch):
    import sklearn.metrics
    for score, expected in ((0.16, 1), (0.4, 2)):
        monkeypatch.setattr(sklearn.metrics, "silhouette_score",
                            lambda X, labels, score=score: score)
        assert len(speakers_in(app.diarize_mfcc(wav, SEGMENTS, None))) == expected


def test_segment_times_follow_words(wav, model):
    run(wav)
    assert model[0]["word_timestamps"] is True


def test_names_are_passed_to_whisper_and_cached_separately(wav, model):
    def go(names):
        list(app.run_transcription(
            wav, "tiny", list(app.SPEED_PRESETS)[1], "", "Plain text", False, 0,
            300, 200, names))
    go(" Mbeumo,\n De Ligt ")
    go("")
    assert [call["hotwords"] for call in model] == ["Mbeumo, De Ligt", None]


def test_icon_files_exist():
    assert (app.ASSETS / "icon.ico").is_file()
    assert app.read_asset("bird.svg").startswith("<svg")


def test_page_styles_load_without_internet():
    css = app.load_css()
    assert css.count("data:font/woff2;base64,") == 2 and "http" not in css
    app.make_theme()


def test_falls_back_to_processor_when_the_graphics_card_fails(monkeypatch):
    tried = []

    class Whisper:
        def __init__(self, size, device, compute_type, num_workers):
            tried.append((device, compute_type))
            self.device = device

        def transcribe(self, *args, **kwargs):
            raise RuntimeError("Library libcublas.so.12 is not found")

    monkeypatch.setattr(app, "WhisperModel", Whisper)
    monkeypatch.setattr(app.ctranslate2, "get_cuda_device_count", lambda: 1)
    monkeypatch.delenv("TRANSCRIBER_DEVICE", raising=False)
    model, device = app.load_model("tiny")
    assert device == model.device == "cpu"
    assert tried == [("cuda", "int8_float16"), ("cuda", "int8"), ("cpu", "int8")]

    monkeypatch.setenv("TRANSCRIBER_DEVICE", "cuda")
    with pytest.raises(RuntimeError, match="libcublas"):
        app.load_model("tiny")

    tried.clear()
    monkeypatch.setenv("TRANSCRIBER_DEVICE", "cpu")
    assert app.load_model("tiny")[1] == "cpu" and tried == [("cpu", "int8")]


def test_download_message_only_when_needed(wav, model, monkeypatch):
    def messages():
        monkeypatch.setattr(app, "_result_cache", app.ResultCache(8))
        return [status for status, _, _ in app.run_transcription(
            wav, "small", list(app.SPEED_PRESETS)[1], "", "Plain text", False, 0,
            300, 200)]
    assert not any("Downloading" in text for text in messages())
    monkeypatch.setattr(app, "is_downloaded", lambda size: False)
    assert "Downloading the speech model (500 MB)" in messages()[1]


def test_is_downloaded_is_false_for_a_missing_model(tmp_path, monkeypatch):
    def missing(size, local_files_only):
        raise FileNotFoundError(size)  # huggingface_hub's error is an OSError too
    monkeypatch.setattr(app, "download_model", missing)
    assert app.is_downloaded("small") is False


def test_abandoned_job_does_not_block_the_next_one(wav, model):
    import threading
    abandoned = app.run_transcription(
        wav, "tiny", list(app.SPEED_PRESETS)[1], "", "Plain text", False, 0,
        300, 200)
    next(abandoned)  # as after Cancel: started, never finished or closed
    results = []
    worker = threading.Thread(target=lambda: results.append(run(wav)), daemon=True)
    worker.start()
    worker.join(10)
    assert results and "line 5" in results[0][0]


def test_transcript_holds_only_what_was_said(wav, model):
    status, text, path = list(app.run_transcription(
        wav, "tiny", list(app.SPEED_PRESETS)[1], "", "Plain text", True, 2,
        300, 200))[-1]
    assert status.startswith("Done in 1 second: English, 2 speakers, 12 seconds")
    assert "English" not in text and text == Path(path).read_text(encoding="utf-8")


def test_uncertain_language_is_pointed_out():
    info = SimpleNamespace(language="sw", language_probability=0.4, duration=300)
    assert "Swahili is a guess" in app.describe_result(info, None, [], 5)
    assert "guess" not in app.describe_result(info, "sw", [], 5)
    assert "5 minutes of audio" in app.describe_result(info, "sw", [], 5)


def test_speakers_are_numbered_by_first_appearance():
    turns = [(4, 6, "SPEAKER_00"), (0, 2, "SPEAKER_03"), (2, 4, "SPEAKER_00")]
    assert [t[2] for t in app.name_speakers(turns)] == [
        "Speaker 2", "Speaker 1", "Speaker 2"]


def test_progress_is_reported_while_text_arrives(wav, model):
    updates = list(app.run_transcription(
        wav, "tiny", list(app.SPEED_PRESETS)[1], "", "Plain text", True, 2, 300, 200))
    messages = [status for status, _, _ in updates]
    assert messages[0] == "Reading the recording…"
    assert "Writing down what is said… 17%" in messages
    assert messages[-2] == "Working out who is speaking…"
    assert "line 5" in updates[-2][1]


def word(start, end, text):
    return SimpleNamespace(start=start, end=end, word=text)


def test_swahili_uses_its_own_model(wav, model, monkeypatch):
    used = []
    stub = app.get_model("x")
    monkeypatch.setattr(app, "get_model", lambda size: used.append(size) or stub)
    run(wav, lang="sw", size=app.DEFAULT_MODEL)
    run(wav, lang="sw", size="small")
    run(wav, "Timestamped text", lang="", size="swahili")
    run(wav, lang="en", size=app.DEFAULT_MODEL)
    assert used == ["swahili", "small", "swahili", app.DEFAULT_MODEL]
    assert "only knows Swahili" in run(wav, lang="en", size="swahili")[0]


def test_swahili_falls_back_when_the_download_fails(wav, model, monkeypatch):
    def broken():
        yield 0.25
        raise OSError("no internet")

    monkeypatch.setattr(app, "is_downloaded", lambda size: size != "swahili")
    monkeypatch.setattr(swahili, "download", broken)
    updates = list(app.run_transcription(
        wav, app.DEFAULT_MODEL, list(app.SPEED_PRESETS)[1], "sw", "Plain text",
        False, 0, 300, 200))
    assert any(status.endswith("25%") for status, _, _ in updates)
    assert "general one was used" in updates[-1][0] and "line 5" in updates[-1][1]


def test_swahili_download_resumes_and_checks_files(tmp_path, monkeypatch):
    import hashlib
    from http.server import BaseHTTPRequestHandler, HTTPServer
    import threading

    data, asked = bytes(range(256)) * 9000, []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            start = int(self.headers.get("Range", "bytes=0-")[6:-1])
            asked.append(start)
            self.send_response(206 if start else 200)
            self.send_header("Content-Length", str(len(data) - start))
            self.end_headers()
            self.wfile.write(data[start:])

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        monkeypatch.setattr(swahili, "URL", f"http://127.0.0.1:{server.server_port}/")
        monkeypatch.setattr(swahili, "FOLDER", tmp_path)
        good = hashlib.sha256(data).hexdigest()
        monkeypatch.setattr(swahili, "FILES", {"model.bin": (len(data), good)})
        monkeypatch.setattr(swahili, "TOTAL_BYTES", len(data))
        (tmp_path / "model.bin.part").write_bytes(data[:1000])
        assert not swahili.is_downloaded()
        assert list(swahili.download())[-1] == 1
        assert asked == [1000] and swahili.is_downloaded()
        assert (tmp_path / "model.bin").read_bytes() == data

        monkeypatch.setattr(swahili, "FILES", {"other.bin": (len(data), "0" * 64)})
        with pytest.raises(OSError, match="damaged"):
            list(swahili.download())
        assert not list(tmp_path.glob("other*"))
    finally:
        server.shutdown()


def test_swahili_passages_are_cut_into_lines():
    words = [word(0, .5, " Habari"), word(.5, 1, " yako."), word(1.1, 1.5, " Nzuri"),
             word(3, 3.4, " sana")]
    lines = list(swahili.split_into_lines([SimpleNamespace(words=words),
                                           SimpleNamespace(words=None)]))
    assert [(l.start, l.end, l.text) for l in lines] == [
        (0, 1, " Habari yako."), (1.1, 1.5, " Nzuri"), (3, 3.4, " sana")]
    long = [word(i, i + 1, " neno") for i in range(20)]
    assert all(l.end - l.start <= 7 for l in swahili.split_into_lines(
        [SimpleNamespace(words=long)]))

"""Check that a frozen desktop app starts and serves its local web UI."""

import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen


binary = Path("dist/FreeTranscriber/FreeTranscriber")
if sys.platform == "win32":
    binary = binary.with_suffix(".exe")
if not binary.is_file():
    raise SystemExit(f"Missing executable: {binary}")

# An existing process on this port must not make a broken bundle appear healthy.
with socket.socket() as probe:
    probe.bind(("127.0.0.1", 7860))

env = os.environ.copy()
env["GRADIO_SERVER_NAME"] = "127.0.0.1"
env["TRANSCRIBER_NO_BROWSER"] = "1"
env["GRADIO_ANALYTICS_ENABLED"] = "False"
log_path = Path("build/smoke-bundle.log")
log_path.parent.mkdir(exist_ok=True)
log_file = log_path.open("w", encoding="utf-8")
process = subprocess.Popen([str(binary.resolve())], env=env,
                           stdout=log_file, stderr=subprocess.STDOUT)
try:
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Executable exited with code {process.returncode}")
        try:
            with urlopen("http://127.0.0.1:7860/", timeout=2) as response:
                if response.status == 200 and b"Free Transcriber" in response.read():
                    print("Desktop bundle served its local UI successfully")
                    break
        except (URLError, TimeoutError):
            pass
        time.sleep(1)
    else:
        raise RuntimeError("Desktop bundle did not start within 90 seconds")
finally:
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
    log_file.close()
    print(log_path.read_text(encoding="utf-8", errors="replace"))

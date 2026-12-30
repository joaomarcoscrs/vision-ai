"""The one public video this demo needs. It is downloaded, checked and never committed."""

import hashlib
import subprocess
import urllib.request
from pathlib import Path

import imageio_ffmpeg
import numpy as np

LOCAL = Path(__file__).parent / "local"
URL = "https://upload.wikimedia.org/wikipedia/commons/7/77/Nagaoka_Festival_Fireworks_2015_36_inches_shell_Fireworks_3_Barrage.webm"
SHA256 = "996a57bf244e5b70a2cc223bc776d9a1aa65d49483f6a1050c4e232ce22a047b"
CLIP = LOCAL / "nagaoka-2015-three-giant-shells.webm"
WIDTH, HEIGHT, FPS, RATE = 1280, 720, 25, 44100
FIRST_FRAME_S = 0.003  # the video track starts 3 ms after the sound track


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch():
    LOCAL.mkdir(exist_ok=True)
    if CLIP.exists() and digest(CLIP) == SHA256:
        return
    print("Downloading", URL)
    request = urllib.request.Request(URL, headers={"User-Agent": "giant-firework-demo/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise SystemExit("The video changed since this demo was written. Check it before using it.")
    CLIP.write_bytes(data)


def seconds(frame):
    return FIRST_FRAME_S + np.asarray(frame) / FPS


def frames(first, last):
    """RGB frames first..last-1, counted from zero."""
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(CLIP), "-map", "0:v", "-fps_mode", "passthrough"]
    command += ["-vf", f"select=between(n\\,{first}\\,{last - 1})", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(command, check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, HEIGHT, WIDTH, 3)


def audio():
    """The sound track, mono, -1 to 1."""
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-v",
        "error",
        "-i",
        str(CLIP),
        "-ac",
        "1",
        "-ar",
        str(RATE),
        "-f",
        "s16le",
        "-",
    ]
    return np.frombuffer(subprocess.run(command, check=True, capture_output=True).stdout, np.int16) / 32768

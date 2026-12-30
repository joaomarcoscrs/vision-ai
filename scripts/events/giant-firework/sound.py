"""When each bang reaches the camera."""

import numpy as np

import sources
import track


def onset(sound, start, stop):
    """First moment the level rises well above the quiet before it."""
    hop = sources.RATE // 1000
    piece = sound[int(start * sources.RATE) : int(stop * sources.RATE)]
    level = np.sqrt((piece[: len(piece) // hop * hop].reshape(-1, hop) ** 2).mean(1))
    quiet = level[:200]
    threshold = max(quiet.mean() + 8 * quiet.std(), 0.12 * level.max())
    return start + np.argmax(level > threshold) * hop / sources.RATE


def bangs():
    """Seconds of the launch and burst bangs of the three shots."""
    sound = sources.audio()
    return np.array([[onset(sound, sources.seconds(f) + 2.5, sources.seconds(f) + 3.8) for f in shot] for shot in track.SHOTS])

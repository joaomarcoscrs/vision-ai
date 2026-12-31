"""When things happen in the video, shared by the 3D render and the edit."""

import numpy as np

FPS = 30
A, B, C, D, E, END = 4.1, 9.4, 10.9, 20.8, 25.0, 26.8  # freeze, dive, inside his view, strike, ball in the net, end
STILL = 240.0  # the source frame we freeze and walk around, just before he strikes the ball
START = 50.0  # just after he gets past the first defender
OVAL = (540.0, 495.0)  # middle of his view on screen
PER_DEGREE = 1080 / 214.0  # his view spans 107 degrees to each side
STRIP = 470  # height of the lower picture while we look through his eyes
SWEEP, SWEPT = 1.6, 2.7  # what the models found turns into the scene
REWIND, PLAY, STOP = C + 0.95, C + 2.1, D - 1.5

ease = lambda x: float(np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1)))
mix = lambda a, b, x: a + (b - a) * x


def moment(t):
    """Which source frame the scene shows at video time t."""
    if t < A:
        return mix(118.0, STILL, t / A)
    if t < PLAY:
        return mix(STILL, START, ease((t - REWIND) / 0.95))
    if t < D:
        return mix(START, STILL, min((t - PLAY) / (STOP - PLAY), 1))
    return min(mix(233.0, 316.0, (t - D) / (E - D)), 316.0)


def source(k):
    """The first output frame with the same picture as frame k, so still moments are rendered once."""
    while (k - 1) / FPS >= C and moment((k - 1) / FPS) == moment(k / FPS) and ((k - 1) / FPS < D) == (k / FPS < D):
        k -= 1
    return k

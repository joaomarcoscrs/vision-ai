"""The camera model and the painted pitch. Metres, origin at the middle of the goal line.

x runs from the goal into the pitch, y towards the far touchline, z up.
"""

import numpy as np

CX, CY = 540.0, 674.0  # middle of the 1080 x 1348 picture
GOAL = np.array([[0, 0, 1.22], [0, -3.66, 1.22], [0, 3.66, 1.22]])  # middle, near post, far post


def rotation(pan, tilt, roll):
    """Rows are the camera's right, down and forward axes in pitch coordinates."""
    cp, sp, ct, st = np.cos(pan), np.sin(pan), np.cos(tilt), np.sin(tilt)
    forward, right = np.array([sp * ct, cp * ct, -st]), np.array([cp, -sp, 0.0])
    down = np.cross(forward, right)
    cr, sr = np.cos(roll), np.sin(roll)
    return np.stack([cr * right + sr * down, -sr * right + cr * down, forward])


def project(points, centre, view):
    """Pixels of pitch points. `view` holds pan, tilt, roll and the focal length in pixels."""
    p = (np.atleast_2d(points) - centre) @ rotation(*view[:3]).T
    return np.stack([view[3] * p[:, 0] / p[:, 2] + CX, view[3] * p[:, 1] / p[:, 2] + CY], 1)


def ground(pixels, centre, view, z=0.0):
    """Where the line of sight through each pixel meets the height z."""
    u = np.atleast_2d(np.asarray(pixels, float))
    d = np.stack([(u[:, 0] - CX) / view[3], (u[:, 1] - CY) / view[3], np.ones(len(u))], 1) @ rotation(*view[:3])
    return centre + ((z - centre[2]) / d[:, 2])[:, None] * d

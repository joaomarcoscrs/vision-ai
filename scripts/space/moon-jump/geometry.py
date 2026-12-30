"""Find the TV camera in the photo camera's frame.

Everything lives in the photo camera's axes in metres, with x right, y down and z forward. A point seen
in both pictures lies on a known ray from the photo camera, so its only unknown is its distance. The TV
camera adds six unknowns for its pose and two for its lens.
"""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

FOCAL = 2754.0  # photo focal length in pixels, from calibrate.py
CENTRE = np.array([1168.1, 1192.2])
TV_CENTRE = np.array([176.0, 120.0])

# Matched by hand as name: (photo pixel, TV pixel), then the uncertainty in TV pixels.
POLE = {
    "top": ((761, 637), (253, 39.5)),
    "flag ring": ((787, 914), (249.8, 82)),
    "gold to grey": ((812, 1232), (247.2, 137)),
    "grey to gold": ((824, 1348), (245, 161.5)),
    "base": ((834, 1459), (244.3, 181)),
}
POLE_SD = (1, 1.5, 1, 1.5, 1.5)
OTHER = {
    "flag corner": ((1092, 648), (213, 57)),
    "rock": ((1030, 1440), (212, 173)),
    "right boot": ((1368, 1290), (129, 156)),
    "left boot": ((1590, 1273), (98, 154)),
}
OTHER_SD = (2, 4, 3, 3)
PACK = ((1450, 628), (98, 21.5), 2.5)  # top of Young's backpack at the top of the jump
DUKE_CAMERA, DUKE_FEET, DUKE_HEAD = (273, 113), (280, 155.0), (280, 96.5)  # Duke in the TV frame
TV_IN_PHOTO = np.array((631, 1081.0))  # the gold TV camera on the rover, photo pixel
UP = np.array([0, -1.0, 0])

# Published sizes in metres, each with the slack it deserves.
ROVER_DISTANCE = (14.4, 0.6)  # 81.8 cm wheels in the photo
POLE_LENGTH = (1.95, 0.07)  # assembled pole minus the part driven into the soil
FLAG_HOIST = (0.74, 0.04)  # 2.5 ft flag, slightly wrinkled
SUIT = (1.88, 0.07)  # boots to backpack top
PACK_HEIGHT, PACK_PX = 0.6604, 46  # main box without the oxygen pack on top, 26 in, and its height in the TV frame
# Duke is in every solve, whichever rulers are used. LOOSE takes his size out, as a check.
DUKE_HEIGHT, DUKE_EYES = (1.90, 0.06), (1.35, 0.12)  # suited height, and the photo camera above his feet
LOOSE = 1000.0
RULERS = ("rover", "flag", "pole", "suit", "backpack")

SCALE = np.r_[100, 0.1, 0.1, 0.1, 0.1, 1, 1, 3, 1, 1, 1, 1, 1, 1, 1, 0.2, 0.2, 0.2, 0.1]


def ray(pixel):
    return np.r_[(np.array(pixel, float) - CENTRE) / FOCAL, 1.0]


def unpack(v):
    return dict(
        f=v[0], aspect=v[1], r=v[2:5], C=v[5:8], top=v[8], base=v[9], other=v[10:14], pack=v[14], feet=v[15:18], height=v[18]
    )


def tv_pixels(points, s):
    q = Rotation.from_rotvec(s["r"]).apply(np.atleast_2d(points) - s["C"])
    return np.c_[s["f"] / s["aspect"] * q[:, 0] / q[:, 2], s["f"] * q[:, 1] / q[:, 2]] + TV_CENTRE


def pole_points(s):
    """The five marks on the straight line between the pole's top and base."""
    top, base = ray(POLE["top"][0]) * s["top"], ray(POLE["base"][0]) * s["base"]
    out = []
    for pixel, _ in POLE.values():
        along = np.linalg.lstsq(np.c_[ray(pixel), top - base], top, rcond=None)[0][1]
        out.append(top + along * (base - top))
    return np.array(out)


def other_points(s):
    return np.array([ray(p) * d for (p, _), d in zip(OTHER.values(), s["other"])])


def pixels_per_metre(v):
    """Vertical scale of the TV picture at the backpack."""
    s = unpack(v)
    x = ray(PACK[0]) * s["pack"]
    a, b = tv_pixels([x + [0, 0.1, 0], x + [0, 0.7, 0]], s)
    return (b[1] - a[1]) / 0.6


def tv_camera_in_photo(s):
    return s["C"][:2] / s["C"][2] * FOCAL + CENTRE


def residuals(v, rulers, see_rover, pole=POLE, other=OTHER, duke=True):
    s = unpack(v)
    marks, spots = pole_points(s), other_points(s)
    r = [
        (tv_pixels(marks, s) - [t for _, t in pole.values()]) / np.array(POLE_SD)[:, None],
        (tv_pixels(spots, s) - [t for _, t in other.values()]) / np.array(OTHER_SD)[:, None],
    ]
    pack = ray(PACK[0]) * s["pack"]
    r.append((tv_pixels(pack, s) - PACK[1]) / PACK[2])
    # Duke holds the photo camera, so the TV frame shows where the origin is.
    feet = s["feet"]
    r.append((tv_pixels(np.zeros(3), s) - DUKE_CAMERA) / 4)
    r.append((tv_pixels(feet, s) - DUKE_FEET) / 2)
    r.append((tv_pixels(feet + UP * s["height"], s) - DUKE_HEAD) / 2)
    boots = spots[2:].mean(0)
    r.append(
        [
            feet[0] / 0.15,
            (feet[2] + 0.25) / 0.2,
            (feet[1] - DUKE_EYES[0]) / (DUKE_EYES[1] if duke else LOOSE),
            (s["height"] - DUKE_HEIGHT[0]) / (DUKE_HEIGHT[1] if duke else LOOSE),
            (s["pack"] - boots[2] - 0.25) / 0.12,
            (s["other"][2] - s["other"][3]) / 0.25,
            (s["aspect"] - 1.03) / 0.06,
        ]
    )
    if see_rover:
        r.append((tv_camera_in_photo(s) - TV_IN_PHOTO) / 6)
    if "rover" in rulers:
        r.append([(s["C"][2] - ROVER_DISTANCE[0]) / ROVER_DISTANCE[1]])
    if "suit" in rulers:
        r.append([(boots[1] - pack[1] - SUIT[0]) / SUIT[1]])
    if "pole" in rulers:
        r.append([(np.linalg.norm(marks[0] - marks[-1]) - POLE_LENGTH[0]) / POLE_LENGTH[1]])
    if "flag" in rulers:
        r.append([(np.linalg.norm(marks[0] - marks[1]) - FLAG_HOIST[0]) / FLAG_HOIST[1]])
    if "backpack" in rulers:
        r.append([(pixels_per_metre(v) - PACK_PX / PACK_HEIGHT) / 2])
    return np.concatenate([np.ravel(x) for x in r])


def start(yaw, position, distance, focal):
    d = distance
    turn = Rotation.from_euler("y", yaw, degrees=True).inv().as_rotvec()
    return np.r_[focal, 1.0, turn, position, 0.93 * d, d, 0.85 * d, d, 1.09 * d, 1.09 * d, 1.12 * d, 0, 1.35, -0.25, 1.9]


def solve(rulers=RULERS, see_rover=True, duke=True):
    """Best of nine starts. Returns the solution and the 1-sigma of its scale."""
    best = None
    for focal in (380, 460, 540):
        for d in (6.8, 7.4, 8):
            v = start(168, (-2.7, -0.5, 1.9 * d), d, focal)
            o = least_squares(residuals, v, x_scale=SCALE, args=(rulers, see_rover, POLE, OTHER, duke))
            if best is None or o.cost < best.cost:
                best = o
    steps = np.eye(len(best.x)) * 1e-4
    slope = np.array([pixels_per_metre(best.x + e) - pixels_per_metre(best.x - e) for e in steps]) / 2e-4
    covariance = np.linalg.pinv(best.jac.T @ best.jac)
    return best, float(np.sqrt(slope @ covariance @ slope))

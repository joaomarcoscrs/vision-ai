"""The real ground under the firework, from OpenStreetMap, in the axes of the camera.

python ground.py downloads it again. Map data © OpenStreetMap contributors, ODbL 1.0.
"""

import json
import math
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import cv2
import numpy as np

SAVED = Path(__file__).parent / "data" / "ground.npz"
SERVER = "https://overpass-api.de/api/interpreter"
LATITUDE, LONGITUDE = 37.44443, 138.8333  # middle of Chosei Bridge
REACH = 2600  # metres around the bridge
# The video does not say where it was filmed. This spot and heading put the first span of the bridge where the
# footage shows it. Good to about 50 m, and only used to draw the ground: no measurement depends on it.
FILMED_FROM, HEADING = np.array([433, 100]), math.radians(213.5)
RIVER_BED = -7.5  # metres, seen from the camera
MAIN = ("motorway", "trunk", "primary", "secondary", "tertiary")
SIZE, HALF = 8192, 3000  # texture pixels, and metres from its middle to its edge
MIDDLE = np.array([0, 1000])


def fetch():
    around = f"(around:{REACH},{LATITUDE},{LONGITUDE})"
    kinds = ('way["highway"]', 'way["building"]', 'way["natural"="water"]', 'relation["natural"="water"]')
    query = f"[out:json];({''.join(kind + around + ';' for kind in kinds)});out geom;"
    data = urllib.parse.urlencode({"data": query}).encode()
    request = urllib.request.Request(SERVER, data, {"User-Agent": "vision-ai example"})
    save(json.load(urllib.request.urlopen(request, timeout=120))["elements"])


def metres(line):
    east = [(p["lon"] - LONGITUDE) * 111320 * math.cos(math.radians(LATITUDE)) for p in line]
    return np.c_[east, [(p["lat"] - LATITUDE) * 111320 for p in line]]


def rings(lines):
    """Join the pieces of a river bank end to end."""
    lines, closed = [list(map(tuple, p)) for p in lines], []
    while lines:
        ring = lines.pop()
        while ring[0] != ring[-1]:
            nearest = next((p for p in lines if ring[-1] in (p[0], p[-1])), None)
            if nearest is None:
                break
            lines.remove(nearest)
            ring += (nearest if nearest[0] == ring[-1] else nearest[::-1])[1:]
        closed.append(np.array(ring))
    return closed


def save(elements):
    shapes = []
    for e in elements:
        tags = e.get("tags", {})
        if e["type"] == "relation":
            shapes += [(0, p) for p in rings(metres(m["geometry"]) for m in e["members"] if "geometry" in m)]
            continue
        p = metres(e["geometry"])
        if tags.get("natural") == "water":
            kind = 0
        elif "building" in tags:
            kind = 100 + int(float(tags.get("building:levels", 2)))  # floors, two when the map does not say
        elif tags.get("bridge") and len(p) == 2 and np.hypot(*p.mean(0)) < 50:
            kind = 3
        else:
            kind = 1 if tags.get("highway") in MAIN else 2
        shapes.append((kind, p))
    kept = []
    for kind, p in shapes:
        if np.hypot(*p.T).min() > REACH and kind:
            continue
        p = np.clip(p, -4000, 4000).round(1)
        kept.append((kind, p[np.r_[True, (np.diff(p, axis=0) != 0).any(1)]]))
    kept = [(kind, p) for kind, p in kept if len(p) > 1]
    points = np.concatenate([p for _, p in kept]).astype("f4")
    np.savez_compressed(SAVED, points=points, sizes=[len(p) for _, p in kept], kinds=np.array([k for k, _ in kept], "u1"))


def to_camera(p):
    """East and north of the bridge to right and ahead of the camera."""
    s, c = math.sin(HEADING), math.cos(HEADING)
    return (np.asarray(p, float) - FILMED_FROM) @ np.array([[c, s], [-s, c]])


def load():
    """A list of (kind, points): 0 water, 1 main road, 2 street, 3 Chosei Bridge, 100 + floors for a building."""
    d = np.load(SAVED)
    return list(zip(d["kinds"].tolist(), np.split(to_camera(d["points"]), np.cumsum(d["sizes"])[:-1])))


def pixels(p):
    """Texture pixels of points on the ground."""
    return (np.asarray(p) - MIDDLE + HALF) * SIZE / HALF / 2


def texture():
    """Where the water and the roads are, as two images."""
    fine = lambda p: np.round(pixels(p) * 16).astype("i4").reshape(-1, 1, 2)
    water, roads = np.zeros((SIZE, SIZE), "u1"), np.zeros((SIZE, SIZE), "u1")
    ways = load()
    cv2.fillPoly(water, [fine(p) for kind, p in ways if kind == 0], 255, cv2.LINE_AA, 4)  # islands are rings inside rings
    for kind, width, level in ((2, 4, 60), (1, 9, 150)):
        for k, p in ways:
            if k == kind:
                cv2.polylines(roads, [fine(p)], False, level, max(1, round(width * SIZE / HALF / 2)), cv2.LINE_AA, 4)
        for k, p in ways:  # a street lamp every 45 m or so, for the look of it
            if k == kind and kind < 3:
                far = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
                spots = np.arange(20, far[-1], 45)
                for q in pixels(np.c_[np.interp(spots, far, p[:, 0]), np.interp(spots, far, p[:, 1])]):
                    cv2.circle(
                        roads, np.round(q * 16).astype(int).tolist(), round(width * 11), min(255, level * 3), -1, cv2.LINE_AA, 4
                    )
    return water, roads


if __name__ == "__main__":
    save(json.loads(Path(sys.argv[1]).read_text())["elements"]) if sys.argv[1:] else fetch()
    print(len(load()), "map features")

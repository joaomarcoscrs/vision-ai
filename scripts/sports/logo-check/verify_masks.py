"""Check all saved mask frames and render examples without the source footage."""

import numpy as np
from PIL import Image

from broadcast import W, H
from paths import DATA
from tracks import load_masks, overlay


def main():
    rows = load_masks(DATA / "tracks.json.gz")
    assert sum(p is not None for p, b in rows) == 413
    assert sum(b is not None for p, b in rows) == 114
    assert rows[104][0][0] == 5 and rows[167][0][0] == 15
    assert all(p is None for p, b in rows[522:])
    for player, ball in rows:
        for entry in (player, ball):
            if entry:
                vertices = np.vstack(entry[-1])
                assert (vertices >= 0).all() and (vertices < [864, 1080]).all()
    source = Image.new("RGB", (W, H), "#393938")
    for i in [22, 104, 167, 175, 184, 196, 230, 347, 520, 524]:
        im = np.asarray(overlay(source, rows, i))
        red, green, blue = im.transpose(2, 0, 1)
        cyan = (red < 145) & (green > 190) & (blue > 200)
        gold = (red > 185) & (green > 145) & (blue < 110)
        if i in [22, 104, 167, 347]:
            assert cyan[120:].sum() > 500, i
        if i in [104, 167, 175, 184, 196]:
            assert gold.sum() > 200, i
        if i in [230, 524]:
            assert np.array_equal(im, np.asarray(source))
    print("Mask archive and overlays OK")


if __name__ == "__main__":
    main()

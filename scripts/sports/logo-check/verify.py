"""Check the numeric result, a negative control, and decoded demo artifacts."""

import argparse
import base64
import json
from pathlib import Path
import imageio_ffmpeg
import numpy as np
from PIL import Image
from geometry import V, f, feet, floor, mask, outlines, overlap, reproject, result
from paths import OUT


def verify(path, still):
    report = json.loads((path / "result.json").read_text())
    assert report["call"] == "INSIDE"
    assert report["right_hits"] == 157 and report["left_hits"] == 0
    assert report["paint_samples"] == 434
    assert report["player_box"] == [130, 107, 278, 414] and report["ball_box"] == [
        233,
        108,
        275,
        142,
    ]
    assert result()["right_hits"] == report["right_hits"]
    assert V.shape == (18439, 3) and f.shape == (36874, 3)
    assert np.isfinite(V).all() and f.min() >= 0 and f.max() < len(V)
    for foot in feet:
        assert abs(V[foot, 2].min()) < 1e-6
    assert np.allclose(reproject(floor(mask)), mask, atol=1e-5)
    assert overlap(mask, outlines[1] + [2, 0]) == 0
    with Image.open(path / "var-still.png") as im:
        assert im.size == (1600, 1080)
        im.verify()
    if still:
        print("Geometry and static render OK")
        return
    video = path / "var-floor.mp4"
    html = (path / "var-review.html").read_text(encoding="utf-8")
    assert base64.b64encode(video.read_bytes()).decode() in html
    frames = imageio_ffmpeg.read_frames(str(video))
    meta = next(frames)
    assert meta["size"] == (1080, 1350) and meta["fps"] == 30
    samples = {}
    count = 0
    for i, buf in enumerate(frames):
        if i in (25, 150, 290):
            im = np.frombuffer(buf, dtype=np.uint8).reshape(1350, 1080, 3)
            r, g, b = im[305:1019, 60:1020].transpose(2, 0, 1)
            samples[i] = int(((r < 125) & (g > 205) & (b < 200)).sum())
        count += 1
    assert count == 330 and samples[150] < 500 and samples[290] > 20000, (
        count,
        samples,
    )
    print("Geometry, PNG, HTML and 330 decoded frames OK", samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?", default=OUT)
    parser.add_argument("--still", action="store_true")
    options = parser.parse_args()
    verify(options.path, options.still)

"""Exercise the editor without broadcast footage using a moving calibration target."""

import os
import subprocess
import sys

import cv2
import imageio_ffmpeg as ffmpeg
import numpy as np

from broadcast import FPS, FRAMES, H, W, pose_camera, view
from edit import ADDED, FLOOR_FRAMES, HOLD, MATCH, POSE, WIPE
import trimesh
from geometry import floor, mask, outlines
from paths import OUT, ROOT

TEST_DIR = OUT / "timing-test"


def fixture(target):
    writer = ffmpeg.write_frames(
        str(target), (408, 510), fps=FPS, macro_block_size=1, codec="libx264", quality=9
    )
    writer.send(None)
    try:
        for i in range(60):
            image = np.full((510, 408, 3), (23, 30, 48), np.uint8)
            for x in range(4, 408, 40):
                cv2.line(image, (x, 0), (x, 510), (45, 56, 69), 1)
            for y in range(10, 510, 40):
                cv2.line(image, (0, y), (408, y), (45, 56, 69), 1)
            cv2.putText(
                image,
                "TIMING TEST",
                (23, 45),
                cv2.FONT_HERSHEY_DUPLEX,
                0.72,
                (254, 254, 254),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                image,
                f"{i:02}",
                (328, 47),
                cv2.FONT_HERSHEY_DUPLEX,
                0.86,
                (254, 254, 254),
                1,
                cv2.LINE_AA,
            )
            cv2.circle(image, (44 + i * 7, 125), 17, (255, 172, 44), -1, cv2.LINE_AA)
            writer.send(image.tobytes())
    finally:
        writer.close()


def samples(path, numbers):
    frames = ffmpeg.read_frames(
        str(path), output_params=["-vf", f"scale={W}:{H}:flags=lanczos"]
    )
    info = next(frames)
    assert info["fps"] == FPS
    out = {}
    for i, raw in enumerate(frames):
        if i in numbers:
            out[i] = np.frombuffer(raw, dtype=np.uint8).reshape(H, W, 3)
    return out, i + 1


def main():
    TEST_DIR.mkdir(exist_ok=True, parents=True)
    # Validate camera agreement for every registered paint sample before the tilt.
    project, _ = view(0, source=True)
    assert np.allclose(project(floor(mask)), mask * W / 408, atol=0.001)
    # Both views start with the same floor transform, including both foot contours.
    mat, scale, offset = pose_camera()
    project, _ = view(0, from_pose=True)
    points = np.vstack([floor(mask)[:, :2], *outlines])
    assert np.allclose(
        project(points), points @ mat[:2, :2].T * scale + offset[:2], atol=0.001
    )
    source = TEST_DIR / "timing-test.mp4"
    fixture(source)
    command = [sys.executable, str(ROOT / "run.py"), "--video", str(source)]
    for args in [[], ["--at", "-1"], ["--at", "nan"]]:
        err = subprocess.run(command + args, capture_output=True, text=True)
        assert err.returncode == 2 and "--at" in err.stderr
    subprocess.run(
        command + ["--at", "1.0"],
        env=dict(os.environ, LOGO_CHECK_OUTPUT=str(TEST_DIR)),
        check=True,
    )
    src, ns = samples(source, [0, 29, 30, 31, 59])
    subprocess.run(
        [sys.executable, str(ROOT / "run.py"), "--pose"],
        env=dict(os.environ, LOGO_CHECK_OUTPUT=str(TEST_DIR)),
        check=True,
    )
    scene = trimesh.load_scene(TEST_DIR / "shot-pose.glb", process=False)
    assert len(scene.geometry["SAM 3D Body"].vertices) == 18439
    assert (
        scene.geometry["Registered floor"].visual.material.baseColorTexture is not None
    )
    assert scene.geometry["Ball estimate"].bounds[0, 1] > 1
    still = cv2.imread(str(TEST_DIR / "shot-pose.png"))[:, :, ::-1]
    first = 31 + HOLD + WIPE
    last = first + POSE - 1
    call = last + 1 + round(6 * FPS * (FLOOR_FRAMES - 1) / (FRAMES - 1))
    end = 30 + ADDED
    transitions = [
        range(first - WIPE - 1, first + 1),
        range(last, last + MATCH + 2),
        range(end - WIPE, end + 1),
    ]
    dst, nd = samples(
        TEST_DIR / "logo-check-edit.mp4",
        [
            0,
            29,
            30,
            31,
            61,
            first,
            last,
            *(i for transition in transitions for i in transition),
            call,
            30 + ADDED,
            31 + ADDED,
            59 + ADDED,
        ],
    )
    assert ns == 60 and nd == ns + ADDED, (ns, nd)
    for a, b in [
        (0, 0),
        (29, 29),
        (30, 30),
        (30, 31),
        (30, 30 + ADDED),
        (31, 31 + ADDED),
        (59, 59 + ADDED),
    ]:
        assert cv2.absdiff(src[a], dst[b]).mean() < 6, (a, b)
    assert cv2.absdiff(src[30], dst[61]).mean() > 2
    for index in [first, last]:
        assert cv2.absdiff(still, dst[index]).mean() < 5
    for transition in transitions:
        plate = [
            cv2.resize(dst[i], (216, 270), interpolation=cv2.INTER_AREA)
            for i in transition
        ]
        assert cv2.absdiff(plate[0], plate[-1]).mean() > 10
        # Catch a single-frame switch anywhere within the editorial transition.
        peak = max(cv2.absdiff(a, b).mean() for a, b in zip(plate, plate[1:]))
        assert peak < 30, (transition, peak)
    assert cv2.absdiff(still, dst[last + MATCH + 1]).mean() > 10
    r, g, b = dst[call][300:960].transpose(2, 0, 1)
    assert ((r < 125) & (g > 205) & (b < 200)).sum() > 26000
    print(
        f"Edit OK. Decoded {nd} frames. Freeze, transitions, pose, overlap and resume verified."
    )


if __name__ == "__main__":
    main()

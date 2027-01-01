# No-Look Goal

Could Messi see the goal? The Champions League account posted this one as "Doesn't look at the goal once", and the camera does not show the goal until he shoots. This experiment recovers the play in 3D from that one camera and measures where the goal sat in his field of view.

**Quick start** · From this directory, run `uv run --frozen python run.py` to recompute the numbers offline, or `uv run --frozen --extra blender python run.py --video` to render **outputs/no-look-goal.mp4**.

![What the models found turning into the 3D scene, his field of view from behind, and the play through his eyes](preview.jpg)

The goal is Barcelona's first against Manchester United on 16 April 2019, in the replay the [Champions League account posted](https://x.com/ChampionsLeague/status/2137956832199229467) on 29 December 2026.

## Reproduce it

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and Git, then run

```sh
git clone https://github.com/joaomarcoscrs/vision-ai.git
cd vision-ai/scripts/sports/no-look-goal
uv run --frozen python run.py
uv run --frozen python verify.py
```

The default run uses the model outputs saved in [data](data/). It takes seconds on CPU and writes **outputs/result.json**. You need no API key, model weights or GPU.

| Command | What it does |
| --- | --- |
| `run.py --video` | Renders the play in 3D and writes a 1080 × 1350 MP4, 27 seconds at 30 fps. Needs `--extra blender`, which installs Blender for Python (about 1 GB, and on a Mac only for Apple silicon). Took about eight minutes on an Apple silicon laptop |
| `run.py --pixels CLIP` | Runs every model again on your own copy of the clip, with the same cut and size (1080 × 1348, 351 frames), and replaces the files in `data/`. Needs `--extra blender` and an Apple silicon Mac, and downloads about 3 GB of weights |
| `verify.py` | Checks the numbers, three invented heads with known answers, the camera, the 3D body and the MP4 if it exists |

The footage belongs to UEFA and is not included. The video has none of it, only the 3D scene.

## What it found

| Measurement | Result |
| --- | --- |
| Direction of the goal just after he gets past the first defender | about 25° to the right of where his head points |
| The same just before he strikes the ball | about 70° to the right |
| The same two with a second head model | 21° and 66° |
| How far the two models differ in a typical frame | 2.4°, and under 8° in nine of ten |
| The whole goal, post to post, over the run | between 19° and 85° to his right |
| How far people can see to each side | [about 107°](https://journals.sagepub.com/doi/10.1177/2041669520913052) |

So the goal was in his field of view the whole way, and it was never straight ahead of him. Each angle is smoothed over a few frames.

## How it works

1. [models.py](models.py) finds the people and the ball in each frame with Roboflow's RF-DETR Seg Medium.
2. [follow.py](follow.py) recovers the camera. It stays in one place while it turns and zooms, so painted lines of known size and the still background fix where it stood and where it points in every frame. The lines land within 0.6 pixels. The penalty spot, which we kept out of the fit, lands within 30 cm.
3. SAM 3D Body turns each player into a 3D body, using the zoom we recovered. Their feet rest on the grass, which gives the distance. The bodies are drawn as plain mannequins.
4. [measure.py](measure.py) takes the direction of his head from his eyes and ears in 3D and compares it with the direction of the goal, seen from above. 6DRepNet, a different model that only looks at the face, repeats the measurement.
5. [scene.py](scene.py), [render.py](render.py) and [film.py](film.py) rebuild the play in Blender. The video opens on the model output itself, drawn where it was found in the TV picture. Later, one camera sits at his eyes, turned like his head, with a lens as wide as human sight.

## Limits

- This is where his head pointed. The clip is not sharp enough to measure his eyes, so it cannot say what he looked at.
- Seeing something 70° to the side is not seeing it well. The blur in the video suggests that and is not a measurement.
- Field of view is about angles. In our scene a teammate covers a small part of the goal for two or three frames.
- The first dribble is left out. A defender covers him there and the head estimate jumps. His head seems to swing across the goal at that point, so we cannot confirm that he never faced it.
- The numbers stop six frames before he strikes the ball, where the two models start to disagree.
- The tilt of his head, up or down, is less certain. The two models differ by about 15 to 20°, partly because they define level differently. It moves the picture up or down and does not change the angles above.
- Only players the camera saw are in the scene. The goalkeeper and others were out of the picture.
- The ball is assumed to roll. The clip is a slow-motion replay, so we give no speeds.
- Grass, stands and lights are decoration.

## Credits

Match footage by UEFA, not included. [RF-DETR](https://github.com/roboflow/rf-detr) by Roboflow, Apache 2.0. [SAM 3D Body](https://github.com/facebookresearch/sam-3d-body) by Meta under the [SAM License](licenses/SAM.txt), in the [MLX version](https://huggingface.co/mlx-community/sam-3d-body-dinov3-bf16). The bodies in [data/bodies.npz](data/bodies.npz) come from it, thinned out. [6DRepNet](https://github.com/thohemp/6DRepNet) by Thorsten Hempel and others, MIT, in the [LiteRT version](https://huggingface.co/litert-community/6DRepNet-HeadPose-LiteRT). Field of view from Strasburger, [Seven Myths on Crowding and Peripheral Vision](https://journals.sagepub.com/doi/10.1177/2041669520913052), 2020. Lato and IBM Plex Mono use the Open Font License, included in [licenses](licenses/).

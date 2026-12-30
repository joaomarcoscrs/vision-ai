# Moon Jump

How strong is gravity in John Young's jump salute? This experiment answers from the pictures alone. It turns one Apollo 16 photo into a 3D scene, estimates where the TV camera stood, tracks the fall in the TV clip and replays the jump in 3D.

**Quick start** · From this directory, run `uv run --frozen python run.py` to recompute the numbers offline, or `uv run --frozen --extra blender python run.py --video` to download the sources and render **outputs/moon-jump.mp4**.

![The backpack tracked on the TV clip, and the jump replayed in 3D beside a ruler](preview.jpg)

## Reproduce it

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and Git, then run

```sh
git clone https://github.com/joaomarcoscrs/vision-ai.git
cd vision-ai/scripts/space/moon-jump
uv run --frozen python run.py
uv run --frozen python verify.py
```

The default run uses the matched points in [geometry.py](geometry.py) and the backpack track saved in [data](data/). It takes seconds on CPU and writes **outputs/result.json**. You need no API key, model weights or GPU.

| Command | What it does |
| --- | --- |
| `run.py --pixels` | Downloads the photo and the TV clip (32 MB), then calibrates and tracks them again |
| `run.py --video` | Renders the jump in 3D and writes a silent 1080 × 1350 MP4, 36 seconds at 30 fps. Needs `--extra blender`, which installs Blender for Python (about 1 GB). Took 80 seconds on an Apple silicon laptop |
| `run.py --still 20 25` | Writes single frames at those seconds. Add `--reuse` to keep the 3D frames already rendered |
| `uv run --script models.py` | Runs the two neural networks again and replaces their saved outputs. Large download |
| `verify.py` | Checks the numbers, the camera estimate, synthetic cameras and falls, the source files and the MP4 if it exists |

## What it found

| Measurement | Result |
| --- | --- |
| Gravity, five rulers together | 1.72 m/s² (the Moon's is 1.62, Earth's is 9.81) |
| Gravity, one ruler at a time | 1.57 to 1.83 m/s², from the flag pole to the flag |
| Gravity, five rulers without Duke's size | 1.70 m/s² |
| First jump | 43 cm high. 1.41 s in the air from the fit, 1.40 s counting frames |
| The same take-off speed on Earth, simulated | 8 cm and 0.25 s |
| TV camera, estimated without using the rover | 0.7° from where the photo shows it, and 2 m short of its distance |

Gravity in this clip was measured before. [Mick West](https://github.com/MickWest/Moon-Gravity-Jumping) got 1.78 m/s² by scaling the backpack. The new part here is recovering the scene and both cameras, so several objects can act as rulers at the astronaut's distance.

## How it works

1. [calibrate.py](calibrate.py) finds the crosses that Apollo's camera printed on the film, 10 mm apart. They give the focal length in pixels.
2. [models.py](models.py) estimates depth from the single photo with Depth Anything 3 and segments the astronauts with RF-DETR, Roboflow's open model.
3. [geometry.py](geometry.py) solves the TV camera's position, rotation and lens from points visible in both pictures. Published sizes set the scale. These are the rover wheels, the flag, its pole, the suit and the backpack.
4. [track.py](track.py) follows the backpack through the clip and fits a parabola to each jump. Pixels per second squared divided by pixels per metre is gravity.
5. [measure.py](measure.py) repeats the solve with one ruler at a time, then without Duke's size. It also hides the rover, solves again and checks where the TV camera lands. None of these solves uses the depth map, only matched points and sizes.
6. [scene.py](scene.py), [blender.py](blender.py) and [render.py](render.py) build and render the scene in Blender. [edit.py](edit.py) adds the labels and the comparison with the real footage.

The gravity number comes from classical tracking and geometry. The networks supply the scene's shape, the astronaut masks and the height of the boots. The depth map is fitted to the solved cameras afterwards, for the render.

## What is not measured

- The points matched between the two pictures, the object outlines and the hill crest were picked by hand.
- Young's back is closed from his silhouette. His backpack is a box of published size painted with the TV picture. Duke is a rounded card. Ground hidden behind objects is filled with borrowed texture.
- Young moves as a rigid body, so his legs do not bend. Shadows stay where the photo had them.
- The orange Earth jump is a simulation.

## Limits

- The rulers disagree by about 15%, far more than the tracking error. The range matters more than the second decimal.
- Every solve also uses Duke, who held the photo camera. It assumes he stood 1.90 m tall in his suit, with the camera 1.35 m above his feet. Without his size, four of the rulers move by 0.02 m/s² or less. The rover alone gives 2.0 ± 0.4, too loose to use.
- The rover distance is one of the five rulers, so the final camera position is not independent of it. The estimate made without the rover is.
- That estimate misses the distance by 2 m of 14, or by 4 m without Duke's size. Two cameras nearly facing each other fix direction well and distance poorly.
- The clip is assumed to run at 29.97 frames per second.

## Credits

Photo [AS16-113-18339](https://apollojournals.org/alsj/a16/images16.html) by Charlie Duke and the TV footage are from NASA, through the [Apollo Lunar Surface Journal](https://apollojournals.org/alsj/a16/a16.alsepoff.html). The clip was prepared by Ken Glover. This demo is not endorsed by NASA. Flag and pole sizes come from [Platoff, 2011](https://escholarship.org/uc/item/5h31r40r), the wheel size from [Michelotti et al.](https://www.qeios.com/read/IA8MXE.2) and the camera grid from [NASA](https://apollojournals.org/alsj/alsj-reseau.html). [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) and [RF-DETR](https://github.com/roboflow/rf-detr) are Apache 2.0. Lato and IBM Plex Mono use the Open Font License, included in [licenses](licenses/).

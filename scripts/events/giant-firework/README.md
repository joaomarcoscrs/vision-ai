# Giant Firework

How big is this firework, and how high did it open? One ordinary video with sound is enough to answer. This experiment follows hundreds of sparks, recovers the flight of each one in 3D and measures the whole burst in metres.

**Quick start** · From this directory, run `uv run --frozen python run.py` to recompute the numbers offline, or `uv run --frozen --extra blender python run.py --video` to download the video and render **outputs/giant-firework.mp4**.

![The sparks followed in the footage, the same burst seen from the side and from the inside](preview.jpg)

The firework is a 90 cm shell of about 300 kg, fired at the Nagaoka Festival in Japan in 2015.

## Reproduce it

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and Git, then run

```sh
git clone https://github.com/joaomarcoscrs/vision-ai.git
cd vision-ai/scripts/events/giant-firework
uv run --frozen python run.py
uv run --frozen python verify.py
```

The default run uses the spark paths and bang times saved in [data](data/). It takes under a minute on CPU and writes **outputs/result.json**. You need no API key, model weights or GPU.

| Command | What it does |
| --- | --- |
| `run.py --pixels` | Downloads the video (15 MB), then follows the sparks and finds the bangs again |
| `run.py --video` | Renders the firework in 3D and writes a 1080 × 1350 MP4 with sound, 31 seconds at 30 fps. Needs `--extra blender`, which installs Blender for Python (about 1 GB). Took under four minutes on an Apple silicon laptop |
| `run.py --still 10 20` | Writes single frames at those seconds. Also needs `--extra blender`. Add `--reuse` to keep the 3D frames already rendered |
| `ground.py` | Downloads the map again |
| `verify.py` | Checks the numbers, three made-up fireworks with known answers, the source file and the MP4 if it exists |

## What it found

| Measurement | Result |
| --- | --- |
| Width when the sparks start to fade, 5.7 s after the burst | about 640 m, likely 600 to 680 m |
| The same width without the sound or the shells, from the sparks alone | about 750 m, a rougher check |
| Height of the burst above the launch, first shell | about 440 m, likely 410 to 470 m |
| The two shells that follow | about 510 and 480 m |
| The first height without the sound, from gravity and the shell's size and weight | 446 m |
| Distance from the camera to the burst | 1.2 km. The bang arrives 3.4 s after the flash |
| Height that 99% of the sparks are still above when they start to fade | about 95 m |

The festival [says](https://x.com/NgFes08020803/status/1554429467246080001) its giant shell opens into a flower 650 m wide, which agrees with the measurement. For the height it gives 600 m there and [650 m](https://nagaokamatsuri.com/topics/3424/) on its site. In this video all three open well below that.

## How it works

1. [track.py](track.py) finds bright points in every frame and links them into 595 paths. It also follows the three shells as they climb.
2. [sound.py](sound.py) finds the launch bang and the burst bang of each shell. Light arrives at once and sound does not, so each delay is a distance.
3. [camera.py](camera.py) solves the lens, the tilt, the distances and the heights together. The shells must climb as 300 kg balls, 90 cm wide, do under gravity and air drag, and the six bangs must arrive on time. The published height and width are not used.
4. [burst.py](burst.py) turns each flat path into a flight. All sparks leave one point, slow down and fall. A spark flying towards the camera draws a different curve from one flying away, so the curve tells the direction. The unknowns are two angles, a speed and a drag for each spark, plus what they all share. We keep the 579 of 595 flights with a typical miss under 3 pixels. The median miss is 0.9.
5. [measure.py](measure.py) repeats the solve with other cameras that fit the shells and the bangs almost as well, for the range. It also solves the sparks with no sound and no shells, where gravity is the only ruler. That fit depends on where it starts, so it tries five guesses and keeps the best.
6. [film.py](film.py), [scene.py](scene.py), [sparks.py](sparks.py) and [edit.py](edit.py) render the result. Blender draws the ground and the light on it. The sparks are drawn on top, each with the brightness it has in the footage.

There is no neural network here. It is detection, tracking and physics. We tried a learned point tracker, BootsTAPIR, and it jumped between neighbouring sparks that look the same.

## What is not measured

- The spot where the video was filmed is not published. We placed it on the map from the direction and size of the bridge in the picture, good to about 50 m. Only the drawing uses it.
- The bridge and the Eiffel Tower are simplified models, and the street lamps are decoration. Roads, river and buildings come from OpenStreetMap.
- The film shows the 579 sparks that were followed. The real shell had more.
- The first 0.4 s of each flight is extrapolated. The sparks are too close together to follow there.
- The sound is from the footage. In the 3D part it is cut to match the pictures.

## Limits

- Whether one spark is in front or behind is an estimate. With made-up fireworks the side is right for more than nine in ten sparks. A typical spark lands about 10 m from its true place when the camera is known, and 15 to 30 m when it is a little off. In the real video only 35% of the sparks come out on the near side, where half would be expected, so some are on the wrong one.
- The width leaves out the outermost 1% of sparks at each end.
- On their own the sparks fix the scale only loosely. Five starting guesses give 610 to 890 m, and the best fit is 17% wider than the main result.
- The camera is assumed not to move, and the air to be 28 °C. Five degrees change the speed of sound by 1%.
- The heights are above the launch site, which we take to be about 8 m below the camera.

## Credits

Video [Nagaoka Festival Fireworks 2015, 36 inches shell Fireworks 3 Barrage](https://commons.wikimedia.org/wiki/File:Nagaoka_Festival_Fireworks_2015_36_inches_shell_Fireworks_3_Barrage.webm) by 113icecream Japanese Fireworks, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/), from [YouTube](https://www.youtube.com/watch?v=5YNTmNUXfzc). We cropped it, drew on it and cut its sound. The preview image is adapted from it under the same licence. Map data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), ODbL 1.0, which also covers [data/ground.npz](data/ground.npz). Lato and IBM Plex Mono use the Open Font License, included in [licenses](licenses/).

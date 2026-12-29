# Vision AI

Computer vision experiments you can run locally.

## [Logo Check](scripts/sports/logo-check/)

Did Austin Reaves get a foot on the logo? Project a 3D body estimate onto the floor, compare the right foot with the painted S and render a basketball replay graphic. The [Python walkthrough](scripts/sports/logo-check/) includes a local Roboflow Workflow and a CPU-only example with saved predictions.

With [uv](https://docs.astral.sh/uv/getting-started/installation/) installed, run this from the repository root.

```sh
cd scripts/sports/logo-check
uv run --frozen python run.py --replay
```

Play **outputs/logo-check-replay.mp4**. For the interactive view or a cut into your own copy of the play, see [the other commands](scripts/sports/logo-check/#edit-a-local-clip).

[![Static SAM 3D Body reconstruction and estimated overlap](scripts/sports/logo-check/preview.png)](scripts/sports/logo-check/)

## [Moon Jump](scripts/space/moon-jump/)

How strong is gravity in this 1972 jump? Turn one Apollo 16 photo into a 3D scene, estimate where the TV camera stood, track John Young's fall and replay the jump in 3D. The [Python walkthrough](scripts/space/moon-jump/) recomputes the result offline from saved data.

```sh
cd scripts/space/moon-jump
uv run --frozen python run.py
```

To render the MP4 as well, run `uv run --frozen --extra blender python run.py --video`. See [the other commands](scripts/space/moon-jump/#reproduce-it).

[![The backpack tracked on the TV clip, and the jump replayed beside a ruler](scripts/space/moon-jump/preview.jpg)](scripts/space/moon-jump/)

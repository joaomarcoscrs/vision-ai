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

## [Giant Firework](scripts/events/giant-firework/)

How big is this firework? Follow 579 sparks in one ordinary video, estimate the flight of each in 3D and use gravity and the delay of the bang as rulers. It opened about 440 m up and grew to about 640 m wide. The [Python walkthrough](scripts/events/giant-firework/) recomputes the result offline from saved data.

```sh
cd scripts/events/giant-firework
uv run --frozen python run.py
```

To render the MP4 as well, run `uv run --frozen --extra blender python run.py --video`. See [the other commands](scripts/events/giant-firework/#reproduce-it).

[![The sparks followed in the footage, the same burst seen from the side and from the inside](scripts/events/giant-firework/preview.jpg)](scripts/events/giant-firework/)

## [No-Look Goal](scripts/sports/no-look-goal/)

Could Messi see the goal? Recover a whole play in 3D from one broadcast camera, find where his head points in every frame and look at the goal from his eyes. It stayed in his field of view and slid from about 25° to about 70° to his right. The [Python walkthrough](scripts/sports/no-look-goal/) recomputes the result offline from saved data.

```sh
cd scripts/sports/no-look-goal
uv run --frozen python run.py
```

To render the MP4 as well, run `uv run --frozen --extra blender python run.py --video`. See [the other commands](scripts/sports/no-look-goal/#reproduce-it).

[![What the models found turning into the 3D scene, his field of view from behind, and the play through his eyes](scripts/sports/no-look-goal/preview.jpg)](scripts/sports/no-look-goal/)

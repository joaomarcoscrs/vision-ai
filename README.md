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

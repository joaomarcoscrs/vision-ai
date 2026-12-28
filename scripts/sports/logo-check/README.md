# Logo Check

Did Austin Reaves have a foot on the logo when he took off? This experiment uses one camera view to estimate where his feet project onto the court.

**Quick start** · From this directory, run `uv run --frozen python run.py --replay` to render **outputs/logo-check-replay.mp4**. Try `uv run --frozen python run.py --help` for all modes.

![The pose at takeoff and the projected footprints on the court](preview.png)

## Reproduce the demo

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and Git. Run these commands in a terminal on macOS, Linux or Windows.

```sh
git clone https://github.com/joaomarcoscrs/vision-ai.git
cd vision-ai/scripts/sports/logo-check
uv run --frozen python run.py
uv run --frozen python verify.py
```

Open **outputs/var-review.html** in a browser. Select **Play review** for the 11-second sequence, **Overhead** for both feet or **The call** for the close-up. The full-body reconstruction stays still while the camera moves over the floor diagram.

The default run uses the recorded RF-DETR boxes, SAM 3D Body mesh and registered court mask in [data](data/). It recomputes the geometry, decision and graphics on CPU. The first run downloads Python dependencies, including an FFmpeg executable. You need no API key, model weights, GPU, original footage or system fonts. Use `uv run --frozen python run.py --still` for just the PNG and JSON.

| File under outputs | What to expect |
| --- | --- |
| var-review.html | Self-contained viewer with embedded media |
| var-floor.mp4 | Silent 1080 × 1350 H.264 diagram, 330 frames at 30 fps |
| var-still.png | Static 1600 × 1080 side-by-side review |
| result.json | Player and ball boxes, estimated pitch and overlap counts |

The reference run finds **157 of 434 registered S pixel centers** inside the projected right foot and zero inside the left. Each sample is a pixel in the source image. The ratio does not measure the fraction of the foot on the paint. `verify.py` checks the camera round trip, a displaced foot with zero hits, the measured counts, the PNG, the embedded movie and all 330 decoded frames. Codecs and rasterization can differ across platforms, so the test compares content rather than file hashes.

## Inspect the 3D pose

Run `uv run --frozen python run.py --pose` to render [this still](pose-preview.jpg) and export the scene. Open **outputs/shot-pose.png** for the broadcast graphic or import **outputs/shot-pose.glb** into Blender. The GLB contains a body, an estimated ball and a textured court as separate objects. The overlay labels, lighting and basketball seams appear only in the PNG.

[pose.py](pose.py) shades the 18,439 vertices of the saved SAM 3D Body prediction on CPU. The right foot and court use the same coordinates as the overhead check. The cyan outline is expanded for visibility. The ball is an illustration along the ray through the RF-DETR box center, set slightly behind the estimated hands. Neither the outline nor the ball affects the call.

## Play the full edit with moving masks

For the same untrimmed [NBA clip](https://x.com/NBA/status/2137578785071681787), save your copy as **local/play.mp4** and run

```sh
uv run --frozen python run.py --video local/play.mp4 --at 5.566667 --masks
```

Open **outputs/logo-check-masks.mp4**. The source used here is 864 × 1080 and yields 578 frames at 30 fps. The saved polygons in [data/tracks.json.gz](data/tracks.json.gz) are indexed by source frame, so trimming the clip or changing the crop breaks alignment. The editor checks the frame count, aspect ratio and freeze time. Confirm the content matches before sharing. The repository excludes the footage.

- **Cyan** follows Reaves, switches to the passer for the dribble, then returns to Reaves. The graphic clears before a late foreground occlusion.
- **Gold** marks the ball. On two isolated misses in flight only the aiming ring is interpolated. Longer gaps are left unmarked.
- **Selection** uses manually chosen time windows and approximate player centers for this play. RF-DETR Seg Medium predicts the contours. The script does not recognize faces or read jerseys.

Run `uv run --frozen python verify_masks.py` to check the saved predictions and render overlays on a blank background. To recompute the polygons locally, first install the workflow environment below. Then run

```sh
uv run --no-project --python .venv-wf python segment.py local/play.mp4 local/new.json.gz
uv run --frozen python run.py --video local/play.mp4 --at 5.566667 --masks local/new.json.gz
```

[segment.py](segment.py) uses Roboflow Inference Models with ONNX Runtime on CPU. It runs a full pass at 30 fps and retries two small crops during the pan. The first model load downloads weights. Changes to the decoder, model export or hardware can alter predictions. The video editor draws saved polygons in Python and keeps the single-frame SAM 3D Body analysis separate.

## Edit a local clip

The standalone `--replay` command renders a 7.5-second full-screen diagram. To cut into the play itself, place your matching 4:5 copy in the ignored `local/` directory. Find the **last planted frame before takeoff**, when the ball is near the face and the right foot is on the letter. Use its timestamp in seconds in place of the example value below.

```sh
uv run --frozen python run.py --video local/play.mp4 --at 5.566667
```

Open **outputs/logo-check-edit.mp4**. The example timestamp selects frame 167 at 30 fps, counting from zero. The editor inserts 11.6 seconds and resumes playback at the next frame.

| Time after freeze | View |
| --- | --- |
| 0–1.1 s | Saved RF-DETR boxes and projected outlines on the selected frame |
| 1.1–3.2 s | Diagonal wipe to the static SAM 3D Body pose and marked right foot |
| 3.2–10.9 s | The floor starts at the same scale and angle as the pose, then moves overhead to show the estimated overlap in green |
| 10.9–11.6 s | Reverse wipe back to the original frame |

Output is silent H.264, 1080 × 1350 at 30 fps. Your input stays untouched.

**Alignment matters.** This uses the saved predictions for one shot. The timestamp is relative to your copy and the camera framing must match the original 4:5 view. The script checks the aspect ratio. Inspect the boxes at the freeze to confirm the timing and crop. A new angle requires new predictions and registration.

To test the transition without the game clip, run `uv run --frozen python verify_edit.py`. It builds a moving test pattern under `outputs/timing-test/`, checks camera alignment, then decodes the edited MP4 to verify the pause, annotations, static pose, highlight and return. It checks that both views project the same points onto the floor and measures consecutive frame differences across all three transitions. The test also reloads the exported GLB and checks its components.

## Run through Roboflow Workflows

The optional [workflow.json](workflow.json) runs with the Python engine from [Roboflow Inference](https://github.com/roboflow/inference/tree/main/workflows). This is a local graph with a Python plugin. It needs the adapter and plugin in this folder. Importing the JSON alone in the hosted editor will not install them.

```mermaid
flowchart LR
    A[Image] --> B[Object Detection v3]
    B --> C[Shot Review · local Python block]
    C --> D[Bounding Box v1]
    D --> E[Label v2]
    C --> F[Call + overlap count]
    C --> G[HTML + MP4 + PNG]
```

The engine has more dependencies than the renderer. After the quick start, create a separate environment for the graph.

```sh
uv venv --python 3.12 .venv-wf
uv pip install --python .venv-wf -r requirements-workflow.txt
uv run --no-project --python .venv-wf python workflow.py
uv run --frozen python verify.py outputs/workflow
```

The graph replays saved predictions by default. Look for the same files under **outputs/workflow/** plus **targets.png**, where the native box and label blocks annotate a static landmark diagram. This mode exercises the workflow without running either model. Add `--still` for a faster check.

### Run the models again

The optional live path requires your own matching **408 × 510 pre-jump JPEG** from the [NBA source](https://x.com/NBA/status/2137578785071681787) at about five seconds. The original JPEG SHA-256 is `9a661c10bf8d1a7d9d6e54278ddb3f15169bae6a3cea41057501144b21bb48c2`. The repository includes no broadcast frames or checkpoints. A different crop, player or moment requires a new registration and camera fit. A different JPEG decoder may shift the results.

- **Detection only** — Run `uv run --no-project --python .venv-wf python workflow.py --frame /path/to/plant.jpg`. The local provider runs RF-DETR Base with Roboflow Inference Models and ONNX Runtime on CPU. It keeps person and sports ball predictions above a 0.15 threshold. The review selects the person with the largest confidence × box height and the highest-scoring ball. Reusing the saved pose requires the same player box.
- **Detection and body reconstruction** — On Apple Silicon with Metal, run the following commands. The first live run downloads model weights, including a roughly 2.8 GB [MLX checkpoint](https://huggingface.co/mlx-community/sam-3d-body-dinov3-bf16). The image stays local.

```sh
uv venv --python 3.12 .venv-body
uv pip install --python .venv-body -r requirements-body.txt
uv run --no-project --python .venv-wf python workflow.py --frame /path/to/plant.jpg --body
```

[logo_blocks.py](logo_blocks.py) registers the shot review block. [workflow.py](workflow.py) connects it to [body.py](body.py) and the renderer in separate Python environments. The block passes the player box to [Meta SAM 3D Body](https://github.com/facebookresearch/sam-3d-body) through mlx-vlm. It needs anatomical landmarks and a camera estimate. The SAM 3D Objects block in Inference takes masks and returns object meshes and Gaussian splats, a different output contract.

## What the green region means

1. [register.py](register.py) aligns three patches of visible paint from an earlier view to the shot. It estimates translation, scale and rotation, then isolates the S in a hand-selected region. To reproduce the stored mask from the original decoded 408 × 510 RGB24 rows, run `uv run --frozen python register.py court.rgb plant.rgb`. Compare outputs/paint.json with data/paint.json. The neighboring lettering in context.png is only for orientation.
2. [geometry.py](geometry.py) uses the image diagonal as the focal length, assumes zero roll and solves for a pitch that puts the lowest point of each estimated foot at the same height. The fitted pitch is about 8.75°. Each paint pixel center defines a ray that intersects this plane.
3. The code projects low triangles of the foot mesh within 0.075 model units of the plane, then traces their outer contour. **INSIDE** means at least one registered S sample falls inside the projected right foot. The green area shows the estimated intersection on an illustrated hardwood floor. The close-up and labels are composed for this specific play.
4. For a sensitivity check, run `uv run --frozen python sensitivity.py`. It varies pitch by up to 4°, registration by up to two pixels per axis, the anchor foot and the height threshold. It uses convex hulls as an approximation. These perturbations do not cover all sources of error.

A single camera cannot establish sole contact. The mesh estimates the body without measuring the shoes. This is a visualization of one play, not an officiating system.

## Credits

The [NBA post](https://x.com/NBA/status/2137578785071681787) provided the reference. The demo uses [RF-DETR](https://github.com/roboflow/rf-detr), [Roboflow Inference](https://github.com/roboflow/inference) and Meta SAM 3D Body. See [licenses](licenses/) for the upstream SAM and Apache texts and the Open Font Licenses for Anton, IBM Plex Mono and Lato.

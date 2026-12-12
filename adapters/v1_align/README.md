# Align v1 offline diagnostic

Run from a Bash shell on `wujie-pro5000` with the original scene, observation
and runtime mounts present. The tested host environment has Python 3.11,
NumPy, SciPy, OpenCV, and system `liblz4.so.1`. The native runtime uses the
vendor's Python 3.12, Isaac Sim and PhysX libraries. The CUDA extension is
built for SM 120 with the local CUDA 12.8 toolkit.

```bash
cd /mnt/data/clw/project/real2sim_eval
source env.sh
cd adapters/v1_align
bash build.sh
"$PY" -Bu host.py --smoke P001 P027
bash launch.sh
taskset -c 24-29 "$PY" -Bu gravity.py --gpu 1
bash verify_collisions.sh
```

* The smoke test checks three frames per camera on an original and a
  corrected validation case. It initializes the vendor runtime cache in
  `/dev/shm/arx2-real2sim-cache/3113604f7d890a48` when needed. It writes no
  evaluation frames.
* `launch.sh` runs three disjoint workers on GPU 1 with CPUs 24–41. Override
  the host interpreter or GPU with `ALIGN_PY` and `ALIGN_GPU`. For a single
  stream group run `"$PY" -Bu host.py --gpu 1 P001`. Per-camera receipts are
  published only after all frames are written. A completed cache is reused
  after metadata checks. Use a fresh `EVAL_CACHE` for changed inputs or code
  and retain that setting for downstream scoring.
* The gravity and geometry checks use the same runtime cache and write to
  `results/physics/v1/align` relative to the repository root. For a smaller
  test, pass `--out /tmp/align_phys_sample P001 P027` to `gravity.py` and
  `--out /tmp/align_phys_sample` to `verify_collisions.sh`.
* Leave Python assertions enabled. The adapter checks frozen inputs and
  fails on mismatched receipts or unsupported geometry.

## Source selection and clocks

`host.py` reads `POLICY_ROLLOUT_CURRENT.json` and its merged validation
receipts. It uses the release's offline `selected_case(..., formal=False)`
route and preserves the original review decisions. No approval, release
file, solver parameter or recorded action is changed. The output is an
offline diagnostic of the supplied recorded-action runs. It makes no
claim of formal acceptance or policy performance.

Fourteen cases use their original traces. P027, P029, P034, P038, P041 and
P047 use the confirmed layout runs. The adapter verifies the paired audit,
unchanged clocks, frozen parameters, recorded-action hashes and solver
initialization. The original visual status was pending for 18 cases and
rejected for 2. The merged layout status was
`original_layout_evidence_insufficient` for 14 and
`corrected_solver_t0_verified` for 6.

The native display interpolates the stored state at each camera's own
recorded RGB exposure, with the native endpoint hold outside the joint
state/action interval. We compare every prepared exposure with the raw
clock within 2 µs. A signed simulated time minus exposure offset is saved
in milliseconds per frame. Of 67,245 exposures, 42 had a nonzero endpoint
offset including roundoff, at most 32 ms. Counts are 22,410 base, 22,411
left wrist and 22,424 right wrist.

## Color, optical depth and instance IDs

`guest.py` reuses the published `align_v1_guest.native_display` and all
camera, pose and lighting code. `read_z.cu` includes the pinned native
renderer in a separate extension. One opaque visibility pass produces the
native RGB and the nearest visible triangle per pixel. RGB uses the
native filter. Depth and IDs use the nearest pixel in the same inverse
lens map to avoid blending foreground and background. Depth is positive
optical Z in metres, zero for a missing ray. Align's renderer requires
opaque meshes.

The first, middle and final RGB of each stream are compared pixel for pixel
against the original three-camera CUDA code. The smoke test also compares
Z against the unmodified `basis()` result with an independent host-side
lens remap. P001 and P027 passed all 18 RGB and depth sample checks.
The full run passed all 180 RGB checks. The shared cache reader validates
the compressed SHA-256 at iterator exhaustion.

| Rendering name in per-stream `meta.json` | Treatment |
| --- | --- |
| `base_0`, `base_1`, `base_2`, `base_3` | Four independent free pieces. These object names are distinct from camera keys. |
| `piece_left`, `piece_right` | Two free pieces manipulated by the demonstration. |
| `board` | Wooden board and all attached `peg_*` shafts as a single instance. |
| `cup`, `red_block`, `blue_block`, `disc`, `digit*` | Each distinct native name is retained where present. |
| ID 0 | Robot, gripper, gel pads, table, mat, wall and empty rays. Physical surfaces still contribute depth. |

There are 14–18 named objects per scene. Only the six freely moving pieces
enter per-object gravity statistics. Their physics and rendering names
match exactly. IDs are local to the episode and are never matched by
their numeric value across recordings.

## Physics proxies and checks

`gravity.py` revalidates the cached provenance, calibration, recorded actions,
initial scene recipe, solver poses, render inventory, and mask/depth frame
counts. `gravity_kit.py` loads each frozen `initial_world.usda` in memory
with the original batch members and reads only the selected validation
environments. It checks the authored GPU dynamics, gravity, 960 Hz step
rate and the six dynamic actors. No commands are sent. The initial robot
targets remain fixed and no robot contact with the measured pieces was
reported during the run. Constrained shafts, fixtures and unselected
batch members keep their original solver behavior.

Each `objects.csv` row contains the deepest negative signed separation
from the first native contact report, clamped at zero (metres), and the
translation norm and shortest rotation angle from the initial pose to
step 1,200 (1.25 s). Stability requires both translation below 0.01 m and
rotation below 5 degrees. The penetration score uses `exp(-p / 0.001 m)`.
These are native-engine proxies. The report samples the first solver step
and can differ from geometric overlap before integration.

`evidence.json` retains per-pair signed separations, poses in xyz + xyzw
order, hashes, timings and stream receipts. `first_command_s` uses the
original command wall clock relative to the prepared origin. The first
command precedes 1.25 s in 9 of 20 recordings. The separate
`recorded_*` columns interpolate the stored replay at 1.25 s with linear
position and spherical rotation interpolation. They do not supply the
gravity scores.

`verify_collisions.py` performs a supplementary FCL test before integration.
It uses the shared vendor `physics_postsolve` collider conversion, measured
initial solver poses, time-zero shaft poses from the trace, and the
authored fixed shapes. Axis-aligned bounding boxes prune non-overlapping
pairs across all enabled colliders in the selected environment. The script
rejects any surviving nonconvex board pair instead of substituting a convex
board. At this release no such pair survived. FCL controls check 5 mm box
and sphere overlaps. `initial_fcl.json` records candidate counts and positive
pairs. `initial_fcl.csv` compares the native and FCL maxima per object.
Both methods found overlap only between a base piece and its corresponding
shaft, involving 30 of 120 pieces. The largest difference in penetration
depth was 0.356 mm.

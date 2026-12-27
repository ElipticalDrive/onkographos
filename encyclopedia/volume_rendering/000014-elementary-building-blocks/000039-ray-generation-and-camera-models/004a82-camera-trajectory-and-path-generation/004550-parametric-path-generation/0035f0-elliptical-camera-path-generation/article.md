# Elliptical Camera Path Generation

Also called: Elliptical Path Generation, Ellipse camera path generation, Elliptical Render Path Generation, elliptical camera trajectory

## Overview
Generates a smooth elliptical camera trajectory centered on the focal point of a set of input poses, with optional asymmetric height variation and constant-speed resampling [S1, S2, S3, S5, S6, unofficial]. It differs from [Orbit Camera Path Generation](7811-orbit-camera-path-generation.md) by allowing asymmetric scaling in the horizontal plane and explicit height oscillation, and from [Spiral Camera Path Generation](1635-spiral-camera-path-generation.md) by maintaining a closed elliptical loop rather than a helical expansion [S1, S2, S3, S5, S6, unofficial].

## How it works
**Inputs:**
- `poses`: Array of shape `(n, 3, 4)` containing input camera poses (column-major 3x4 matrices) [S2, S4, S5, unofficial].
- `n_frames`: Number of output frames (default 120) [S2, S4, S6, unofficial].
- `z_variation`: Amplitude of height variation (default 0.0) [S1, S2, S4, S6, unofficial].
- `z_phase`: Phase shift for height variation in radians (default 0.0) [S1, S2, S4, S6, unofficial].
- `height`: Base height offset (default 0.0) [S2, S4, unofficial].
- `const_speed`: Boolean for constant velocity resampling (default True) [S1, S2, S4, S6, unofficial].

**Outputs:**
- `render_poses`: Array of shape `(n_frames, 3, 4)` containing the generated camera poses [S2, S4, S5, S6, unofficial].

**Data Structures:**
- `center`: 3D vector representing the focal point [S1, S2, S3, S4, S6, unofficial].
- `offset`: 3D vector defining the ellipse center in the horizontal plane, typically `[center[0], center[1], 0]` [S1, S4, S6, unofficial].
- `sc`: 3D vector of scaling factors derived from the 90th percentile of distances from `offset` [S1, S2, S3, S4, S5, S6, unofficial].
- `low`, `high`: 3D vectors defining the bounding box of the ellipse in the horizontal plane [S1, S2, S3, S4, S5, S6, unofficial].
- `z_low`, `z_high`: 3D vectors defining the vertical bounds via 10th and 90th percentiles [S1, S2, S3, S4, S5, S6, unofficial].
- `up`: 3D vector defining the camera up direction [S1, S2, S3, S4, S5, S6, unofficial].

**Steps:**
1. Compute `center` using `focus_point_fn(poses)` [S1, S2, S3, S4, S6, unofficial].
2. Set `offset` to `[center[0], center[1], 0]` [S1, S4, S6, unofficial].
3. Compute `sc` as the 90th percentile of `np.abs(poses[:, :3, 3] - offset)` along axis 0 [S1, S2, S3, S4, S5, S6, unofficial].
4. Set `low = -sc + offset` and `high = sc + offset` [S1, S2, S3, S4, S5, S6, unofficial].
5. Compute `z_low` and `z_high` as the 10th and 90th percentiles of `poses[:, :3, 3]` respectively [S1, S2, S3, S4, S5, S6, unofficial].
6. Define `get_positions(theta)` to interpolate positions [S1, S2, S3, S4, S5, S6, unofficial]:
   - `x = low[0] + (high[0] - low[0]) * (np.cos(theta) * 0.5 + 0.5)` [S1, S2, unofficial]
   - `y = low[1] + (high[1] - low[1]) * (np.sin(theta) * 0.5 + 0.5)` [S1, S2, unofficial]
   - `z = z_variation * (z_low[2] + (z_high[2] - z_low[2]) * (np.cos(theta + 2 * np.pi * z_phase) * 0.5 + 0.5)) + height` [S1, S2, unofficial]
   - Return `[x, y, z]` [S1, S2, unofficial].
7. Generate `theta` using `np.linspace(0, 2 * np.pi, n_frames + 1, endpoint=True)` [S1, S2, S4, S6, unofficial].
8. Compute `positions` by applying `get_positions(theta)` to each theta value [S1, S2, S3, S4, S5, S6, unofficial].
9. Remove the last duplicate position: `positions = positions[:-1]` [S1, S2, S3, S4, S5, S6, unofficial].
10. If `const_speed` is True, resample `theta` to maintain constant velocity [S1, S2, S4, S6, unofficial]:
    - Calculate `lengths = np.linalg.norm(positions[1:] - positions[:-1], axis=-1)` [S1, unofficial]
    - Resample `theta` using `stepfun.sample(None, theta, np.log(lengths), n_frames + 1)` [S1, unofficial]
    - Recompute `positions` using the resampled `theta` [S1, S2, S4, S6, unofficial].
11. Determine the `up` vector [S1, S2, S3, S4, S5, S6, unofficial]:
    - Compute `avg_up = poses[:, :3, 1].mean(0)` [S6, unofficial]
    - Normalize `avg_up`
    - Find `ind_up = np.argmax(np.abs(avg_up))` [S6, unofficial]
    - Set `up = np.eye(3)[ind_up] * np.sign(avg_up[ind_up])` [S1, S2, S3, S4, S5, S6, unofficial].
12. For each `p` in `positions`, compute `viewmatrix(p - center, up, p)` and stack the results into `render_poses` [S1, S2, S3, S4, S5, S6, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def focus_point_fn(poses):
    # The sources do not define focus_point_fn; typically computes the mean or PCA center of camera positions [G].
    return np.mean(poses[:, :3, 3], axis=0)

def viewmatrix(forward, up, origin):
    # Standard look-at matrix construction [G].
    z = forward / np.linalg.norm(forward)
    x = np.cross(up, z)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    mat = np.eye(4)
    mat[:3, :3] = np.stack([x, y, -z], axis=-1)
    mat[:3, 3] = origin
    return mat

def stepfun_sample(x, t, y, n):
    # Performs constant-speed resampling via inverse CDF interpolation [G].
    cumulative_y = np.cumsum(y)
    cumulative_y = cumulative_y / cumulative_y[-1]
    t_interp = np.linspace(0, 1, n)
    return np.interp(t_interp, cumulative_y, t)

def elliptical_camera_path_generation(poses, n_frames=120, z_variation=0.0, z_phase=0.0, height=0.0, const_speed=True):
    center = focus_point_fn(poses)
    offset = np.array([center[0], center[1], 0.0])
    sc = np.percentile(np.abs(poses[:, :3, 3] - offset), 90, axis=0)
    low = -sc + offset
    high = sc + offset
    z_low = np.percentile(poses[:, :3, 3], 10, axis=0)
    z_high = np.percentile(poses[:, :3, 3], 90, axis=0)

    def get_positions(theta):
        x = low[0] + (high[0] - low[0]) * (np.cos(theta) * 0.5 + 0.5)
        y = low[1] + (high[1] - low[1]) * (np.sin(theta) * 0.5 + 0.5)
        z = z_variation * (z_low[2] + (z_high[2] - z_low[2]) * (np.cos(theta + 2 * np.pi * z_phase) * 0.5 + 0.5)) + height
        return np.array([x, y, z])

    theta = np.linspace(0, 2 * np.pi, n_frames + 1, endpoint=True)
    positions = np.array([get_positions(t) for t in theta])
    positions = positions[:-1]

    if const_speed:
        lengths = np.linalg.norm(positions[1:] - positions[:-1], axis=-1)
        theta = stepfun_sample(None, theta, np.log(lengths), n_frames + 1)
        positions = np.array([get_positions(t) for t in theta])
        positions = positions[:-1]

    avg_up = poses[:, :3, 1].mean(0)
    avg_up = avg_up / np.linalg.norm(avg_up)
    ind_up = np.argmax(np.abs(avg_up))
    up = np.eye(3)[ind_up] * np.sign(avg_up[ind_up])

    render_poses = np.stack([viewmatrix(p - center, up, p) for p in positions])
    return render_poses
```

**Edge cases and pitfalls:**
- The path generation produces `n_frames + 1` points due to `linspace` including the endpoint, requiring explicit removal of the last duplicate position to avoid a static final frame [S6, unofficial].
- If the average up vector is nearly aligned with a coordinate axis, the dominant axis selection may cause abrupt up-vector flips [S6, unofficial].
- Some variants use `offset = [center[0], height, center[2]]` and interpolate y-height instead of z-height [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Smooth interpolation, customizable height variation, constant-speed option [S1, S2, S3, S5, S6, unofficial].
- **Limitations:** May produce abrupt up-vector flips if the average up vector is nearly aligned with a coordinate axis [S6, unofficial].
- **When to use:** Not given in the sources.
- **When not to use:** Not given in the sources.

## Background
Originated in the context of neural radiance fields (NeRF) and novel view synthesis, specifically in the Google Research MultiNeRF project [S1, unofficial]. It has been adopted and adapted in various other 3D reconstruction and rendering frameworks [S2, S3, S4, S5, S6, unofficial].

## Sources
[S1] google-research/multinerf, https://github.com/google-research/multinerf, fetched 2026-10-26 (unofficial)
[S2] nv-tlabs/Difix3D, https://github.com/nv-tlabs/Difix3D, fetched 2026-10-26 (unofficial)
[S3] meshroomHub/mrGSplat, https://github.com/meshroomHub/mrGSplat, fetched 2026-10-27 (unofficial)
[S4] rongduo/DOFGS_implementation, https://github.com/rongduo/DOFGS_implementation, fetched 2026-10-27 (unofficial)
[S5] ziplab/VolSplat, https://github.com/ziplab/VolSplat, fetched 2026-10-27 (unofficial)
[S6] pulangk97/VoLoDSplat, https://github.com/pulangk97/VoLoDSplat, fetched 2026-10-27 (unofficial)

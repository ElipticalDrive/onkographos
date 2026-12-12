# Elliptical Camera Path Generation

Also called: Elliptical Path Generation, Ellipse camera path generation, Elliptical Render Path Generation, elliptical camera trajectory

## Overview
Generates an elliptical camera render path based on input poses, interpolating positions and orientations from a set of training views [S1, S5, unofficial]. It differs from [Orbit Camera Path Generation](7811-orbit-camera-path-generation.md) by allowing asymmetric scaling in the horizontal plane and optional vertical oscillation, and from [Spiral Camera Path Generation](1635-spiral-camera-path-generation.md) by maintaining a bounded trajectory rather than a continuously expanding helix [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
- `poses`: Input camera poses array of shape $(N, 3, 4)$, where each pose is a flattened $3 \times 4$ view matrix $[\mathbf{R} | \mathbf{t}]$ [S2, S4, unofficial].
- `n_frames`: Number of output poses (default 120) [S2, S6, unofficial].
- `z_variation`: Amplitude of vertical oscillation (default 0.0) [S1, S2, S6, unofficial].
- `z_phase`: Phase shift for vertical oscillation in radians (default 0.0) [S1, S2, S6, unofficial].
- `height`: Base vertical offset for the path (default 0.0) [S2, unofficial].
- `const_speed`: Boolean flag for constant-speed resampling (default True) [S4, S6, unofficial].
- **Output:** `render_poses`: Array of output camera poses, shape $(n\_frames, 3, 4)$ [S2, S4, unofficial].

**Data Structures:**
- `center`: 3D vector representing the scene focal point [S1, S2, unofficial].
- `offset`: 3D vector defining the ellipse center in the horizontal plane [S1, S2, unofficial].
- `sc`: 3D vector of scaling factors (semi-axes lengths) [S1, S2, unofficial].
- `low`, `high`: 3D vectors defining the bounding box of the ellipse in the horizontal plane [S1, S2, unofficial].
- `z_low`, `z_high`: Scalars defining the vertical bounds [S1, S2, unofficial].
- `up`: 3D vector defining the camera up direction [S1, S2, unofficial].

**Numbered Steps and Formulas:**
1. **Compute Focal Point:** Calculate the center of the scene using a focus function (e.g., mean of camera positions) [S1, S2, S5, unofficial].
   $$ \mathbf{center} = \text{focus\_point\_fn}(\text{poses}) $$
2. **Define Offset:** Set the horizontal center of the ellipse. The offset fixes the Z-coordinate to 0 relative to the focal point [S1, S6, unofficial].
   $$ \text{offset} = [\text{center}_0, \text{center}_1, 0] $$
3. **Compute Scaling Factors:** Calculate the semi-axes lengths by taking the 90th percentile of the absolute distances of input camera positions from the offset [S1, S2, S5, unofficial].
   $$ \text{sc} = \text{percentile}(|\text{poses}_{[:, :3, 3]} - \text{offset}|, 90, \text{axis}=0) $$
4. **Define Bounds:** Compute the low and high bounds for the ellipse axes [S1, S2, unofficial].
   $$ \text{low} = -\text{sc} + \text{offset} $$
   $$ \text{high} = \text{sc} + \text{offset} $$
5. **Compute Vertical Bounds (Optional):** If `z_variation` > 0, compute the vertical bounds using the 10th and 90th percentiles of the input poses' vertical coordinates (Z) [S1, S2, unofficial].
   $$ z_{\text{low}} = \text{percentile}(\text{poses}_{[:, :3, 3, 2]}, 10) $$
   $$ z_{\text{high}} = \text{percentile}(\text{poses}_{[:, :3, 3, 2]}, 90) $$
6. **Generate Angles:** Create $n\_frames+1$ evenly spaced angles $\theta$ from $0$ to $2\pi$ [S2, S6, unofficial].
   $$ \theta = \text{linspace}(0, 2\pi, n\_frames + 1, \text{endpoint}=\text{True}) $$
7. **Compute Positions:** Interpolate positions using trigonometric functions [S1, S2, S6, unofficial].
   $$ x(\theta) = \text{low}_0 + (\text{high}_0 - \text{low}_0) \cdot (\cos(\theta) \cdot 0.5 + 0.5) $$
   $$ y(\theta) = \text{low}_1 + (\text{high}_1 - \text{low}_1) \cdot (\sin(\theta) \cdot 0.5 + 0.5) $$
   $$ z(\theta) = \text{z\_variation} \cdot (z_{\text{low}} + (z_{\text{high}} - z_{\text{low}}) \cdot (\cos(\theta + 2\pi \cdot \text{z\_phase}) \cdot 0.5 + 0.5)) + \text{height} $$
8. **Remove Duplicate:** Discard the last position to close the loop without redundancy [S6, unofficial].
   $$ \text{positions} = \text{positions}[0:-1] $$
9. **Constant Speed Resampling (Optional):** If `const_speed` is true, resample $\theta$ to ensure uniform arc length [S1, S6, unofficial].
   $$ \text{lengths} = \|\text{positions}[1:] - \text{positions}[:-1]\|_2 $$
   Recompute $\theta$ and positions using cumulative arc length distribution [G].
10. **Determine Up Vector:** Average the input pose up vectors (second column of rotation matrix), normalize, find the dominant axis, and align the up vector to that axis [S1, S2, S6, unofficial].
    $$ \text{avg\_up} = \text{mean}(\text{poses}_{[:, :3, 1]}) $$
    $$ \text{ind\_up} = \text{argmax}(|\text{avg\_up}|) $$
    $$ \text{up} = \mathbf{e}_{\text{ind\_up}} \cdot \text{sign}(\text{avg\_up}_{\text{ind\_up}}) $$
11. **Construct Poses:** For each position $\mathbf{p}$, compute the view matrix pointing towards the center [S1, S2, S6, unofficial].
    $$ \mathbf{P}_i = \text{viewmatrix}(\mathbf{p} - \mathbf{center}, \text{up}, \mathbf{p}) $$
    *Note: Some implementations use $\text{viewmatrix}(\mathbf{center} - \mathbf{p}, \text{up}, \mathbf{p})$ depending on coordinate system conventions [S2, unofficial].*
12. **Return:** Stack the view matrices [S1, S2, S6, unofficial].

**Parameters:**
- `n_frames`: Number of frames in the output path. Default: 120 [S2, S6, unofficial].
- `z_variation`: Amplitude of height variation along the path. Default: 0.0 [S1, S2, S6, unofficial].
- `z_phase`: Phase shift for the height variation cosine term. Default: 0.0 [S1, S2, S6, unofficial].
- `height`: Base height for the path. Default: 0.0 [S2, unofficial].
- `const_speed`: Boolean flag to enable constant-speed resampling. Default: True [S4, S6, unofficial].

**Edge Cases and Pitfalls:**
- The path generation produces $n\_frames+1$ points due to `linspace` including the endpoint, requiring explicit removal of the last duplicate position to avoid a static final frame [S6, unofficial].
- If the average up vector is nearly aligned with a coordinate axis, the dominant axis selection may cause abrupt up-vector flips. The code uses `np.argmax` on absolute values to robustly pick the primary axis [S6, unofficial].
- Coordinate plane assumptions vary: some implementations assume an X-Y plane ellipse with Z variation, while others use X-Z with Y variation [S1, S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def generate_elliptical_path(poses, n_frames=120, z_variation=0.0, z_phase=0.0, height=0.0, const_speed=True):
    """
    Generate an elliptical camera path from input poses.
    
    Args:
        poses: (N, 3, 4) array of input camera poses.
        n_frames: Number of output poses.
        z_variation: Amplitude of vertical oscillation.
        z_phase: Phase shift for vertical oscillation.
        height: Base vertical offset.
        const_speed: Whether to resample for constant speed.
        
    Returns:
        render_poses: (n_frames, 3, 4) array of output camera poses.
    """
    # 1. Compute focal point (center)
    centers = poses[:, :3, 3]
    center = np.mean(centers, axis=0)
    
    # 2. Define offset (X-Y plane ellipse, Z fixed at 0 relative to center)
    offset = np.array([center[0], center[1], 0.0])
    
    # 3. Compute scaling factors (90th percentile of distances from offset)
    dists = np.abs(centers - offset)
    sc = np.percentile(dists, 90, axis=0)
    
    # 4. Define bounds
    low = -sc + offset
    high = sc + offset
    
    # 5. Compute vertical bounds if variation is enabled
    if z_variation > 0:
        z_coords = centers[:, 2]
        z_low = np.percentile(z_coords, 10)
        z_high = np.percentile(z_coords, 90)
    else:
        z_low = center[2]
        z_high = center[2]
        
    # 6. Generate angles
    theta = np.linspace(0, 2 * np.pi, n_frames + 1, endpoint=True)
    
    # 7. Compute positions
    x = low[0] + (high[0] - low[0]) * (np.cos(theta) * 0.5 + 0.5)
    y = low[1] + (high[1] - low[1]) * (np.sin(theta) * 0.5 + 0.5)
    z = z_variation * (z_low + (z_high - z_low) * (np.cos(theta + 2 * np.pi * z_phase) * 0.5 + 0.5)) + height
    positions = np.stack([x, y, z], axis=-1)
    
    # 8. Remove duplicate last point
    positions = positions[:-1]
    
    # 9. Constant speed resampling
    if const_speed and n_frames > 1:
        lengths = np.linalg.norm(positions[1:] - positions[:-1], axis=-1)
        cum_lengths = np.concatenate([[0], np.cumsum(lengths)])
        total_length = cum_lengths[-1]
        target_lengths = np.linspace(0, total_length, n_frames + 1)
        theta = np.interp(target_lengths, cum_lengths, theta)
        # Recompute positions with resampled theta
        x = low[0] + (high[0] - low[0]) * (np.cos(theta) * 0.5 + 0.5)
        y = low[1] + (high[1] - low[1]) * (np.sin(theta) * 0.5 + 0.5)
        z = z_variation * (z_low + (z_high - z_low) * (np.cos(theta + 2 * np.pi * z_phase) * 0.5 + 0.5)) + height
        positions = np.stack([x, y, z], axis=-1)
        positions = positions[:-1]
        
    # 10. Determine up vector
    avg_up = np.mean(poses[:, :3, 1], axis=0)
    avg_up = avg_up / np.linalg.norm(avg_up)
    ind_up = np.argmax(np.abs(avg_up))
    up = np.eye(3)[ind_up] * np.sign(avg_up[ind_up])
    
    # 11. Construct poses
    render_poses = []
    for p in positions:
        forward = p - center
        forward = forward / np.linalg.norm(forward)
        right = np.cross(forward, up)
        right = right / np.linalg.norm(right)
        up_vec = np.cross(right, forward)
        R = np.stack([right, up_vec, forward], axis=-1)
        t = -R.T @ p
        pose = np.hstack([R, t.reshape(3, 1)])
        render_poses.append(pose)
        
    return np.stack(render_poses)
```

**Subtopics:**
- [Spiral Camera Path Generation](1635-spiral-camera-path-generation.md): Generates a helical path with varying radius and height, suitable for scenes with significant depth variation. Choose when the camera must traverse from near to far fields continuously.
- [Orbit Camera Path Generation](7811-orbit-camera-path-generation.md): Generates a circular path around a fixed center, suitable for symmetric scenes. Choose when the input poses form a tight, uniform ring and no vertical oscillation is needed.

## Operating characteristics
Not given in the sources.

## Background
Originated in the context of NeRF and volume rendering path generation, specifically in the [MultiNeRF](https://github.com/google-research/multinerf) project [S1, unofficial]. Not given in the sources regarding adoption in other frameworks.

## Sources
[S1] google-research/multinerf, https://github.com/google-research/multinerf, fetched 2026-10-26 (unofficial)
[S2] nv-tlabs/Difix3D, https://github.com/nv-tlabs/Difix3D, fetched 2026-10-26 (unofficial)
[S3] meshroomHub/mrGSplat, https://github.com/meshroomHub/mrGSplat, fetched 2026-10-27 (unofficial)
[S4] rongduo/DOFGS_implementation, https://github.com/rongduo/DOFGS_implementation, fetched 2026-10-27 (unofficial)
[S5] ziplab/VolSplat, https://github.com/ziplab/VolSplat, fetched 2026-10-27 (unofficial)
[S6] pulangk97/VoLoDSplat, https://github.com/pulangk97/VoLoDSplat, fetched 2026-10-27 (unofficial)

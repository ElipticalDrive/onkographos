# Spiral Camera Path Generation

Also called: Camera Path Generation for Evaluation, Forward-Facing Spiral Camera Path, Forward-facing spiral path generation, Novel View Synthesis Path, Render Path Spiral, Spiral Path Generation, load_tankstemple_data spiral generation

## Overview
Spiral Camera Path Generation creates a sequence of camera poses along a spiral trajectory for novel view synthesis, specifically designed for forward-facing scenes [S1, S2, S4, S6, S9, unofficial]. It solves the problem of generating smooth, continuous evaluation paths that cover the scene volume while maintaining a consistent look-at direction toward a computed focal point [S2, S4, unofficial]. Unlike [Elliptical Camera Path Generation](7627-elliptical-camera-path-generation.md) which may vary height arbitrarily, or [Orbit Camera Path Generation](7811-orbit-camera-path-generation.md) which assumes a fixed height, the spiral path introduces a vertical oscillation component, allowing the camera to sample different elevations as it orbits the scene [S1, S5, S9, unofficial].

## How it works
The method maps a scalar parameter $\theta$ to a 4x4 transformation matrix $\mathbf{P}$, building on the shared principles of [Parametric Path Generation](11476-parametric-path-generation.md) [G]. It computes scene statistics to define bounds, parameterizes the spiral position and orientation, and constructs the pose matrix [S1, unofficial].

### Inputs and Outputs
**Inputs:**
- `poses`: Array of training camera poses, shape $(N, 4, 4)$, where each pose is a camera-to-world matrix $[\mathbf{R} | \mathbf{t}]$ [S1, S9, unofficial].
- `bds`: Bounding box of the scene, shape $(2, 3)$, containing `[min_xyz, max_xyz]` [S9, unofficial].
- `n_frames` (int): Number of camera poses to generate. Default: 120 [S4, S5, unofficial].
- `n_rots` (int): Number of full rotations around the scene. Default: 2 [S5, S9, unofficial].
- `focus_distance` (float): Weight for near vs far bound in focal calculation. Default: 0.75 [S4, S9, unofficial].
- `spiral_scale_r` (float): Multiplier for the camera radii. Default: 1.0 [S4, S8, unofficial].
- `spiral_scale_f` (float): Multiplier for the computed focal length. Default: 1.0 [S4, S8, unofficial].
- `zrate` (float): Rate of vertical oscillation in the spiral path. Default: 0.5 [S5, S9, unofficial].
- `NEAR_STRETCH` (float): Multiplier for the minimum bound. Default: 0.9 [S2, unofficial].
- `FAR_STRETCH` (float): Multiplier for the maximum bound. Default: 5.0 [S2, unofficial].

**Outputs:**
- `render_poses`: Array of generated camera poses, shape $(n\_frames, 4, 4)$ [S1, S9, unofficial].

### Data Structures
- **`poses`**: List of $4 \times 4$ matrices. The first three columns are the right, up, and forward (negative) axes of the camera [G]. The fourth column is the translation (camera center) [G].
- **`bds`**: $2 \times 3$ array. `bds[0]` is the minimum x, y, z; `bds[1]` is the maximum x, y, z.
- **`rads`**: 1D array of length 4. Contains the radii for x, y, z axes and a homogeneous 1.0 appended at the end [S4, unofficial]. Shape $(4,)$.
- **`render_poses`**: List of $4 \times 4$ matrices, appended sequentially.

### Steps

1. **Scene Analysis**:
   - Compute the average camera-to-world matrix `cam2world` from the input `poses` [S5, S9, unofficial].
   - Compute the mean up vector `up` from the y-axes (second column) of the input `poses` [S5, unofficial]. Sources differ on the up vector: [S9, unofficial] computes it as the normalized sum of the x-axes (`poses[:3, 0, :].sum(-1)`).
   - Transform the input camera centers to the average camera's coordinate system to compute radii robustly [S9, unofficial].
     - Let $C_i$ be the center of the $i$-th input pose [G].
     - Let $T$ be the inverse of `cam2world` [G].
     - Compute transformed centers $C'_i = T \cdot [C_i; 1]$ (homogeneous multiplication) [S9, unofficial].
     - Compute `radii` as the 90th percentile of the absolute values of $C'_i$ along each axis (x, y, z) [S2, S4, S9, unofficial].
     - Append 1.0 to `radii` to form a homogeneous vector `rads` of shape $(4,)$ [S1, S6, S9, unofficial].

2. **Focal Length Calculation**:
   - Calculate `near_bound` as `bds.min() * NEAR_STRETCH` [S2, unofficial].
   - Calculate `far_bound` as `bds.max() * FAR_STRETCH` [S2, unofficial].
   - Calculate the focal length `focal` using the weighted harmonic mean formula [S2, S4, S9, unofficial]:
     $$ \text{focal} = \frac{1}{\frac{1 - \text{focus\_distance}}{\text{near\_bound}} + \frac{\text{focus\_distance}}{\text{far\_bound}}} \times \text{spiral\_scale\_f} $$
   - Alternatively, if bounds are not provided, `focal` can be estimated as the mean norm of camera positions or extracted from intrinsics [S5, S7, unofficial].

3. **Parameterization and Pose Construction**:
   - Initialize an empty list `render_poses` [S6, unofficial].
   - Iterate $\theta$ from $0$ to $2\pi \times \text{n\_rots}$ with `n_frames` steps, excluding the final duplicate point to ensure a closed loop without redundancy [S1, S7, S9, unofficial].
   - For each $\theta$:
     - Compute the spiral offset vector in the average camera's local space:
       $$ \mathbf{t}_{local} = \text{rads} \times [\cos(\theta), -\sin(\theta), -\sin(\theta \times \text{zrate}), 1.0]^T $$
       Note: The y-component uses $-\sin(\theta)$ and the z-component uses $-\sin(\theta \times \text{zrate})$ to create the spiral shape [S1, S2, S4, S9, unofficial].
     - Compute the camera center position in world space:
       $$ \mathbf{c} = \text{cam2world} \times \mathbf{t}_{local} $$
       (Using the first 3 columns of `cam2world` for rotation/scaling and the 4th for translation, effectively $\mathbf{c} = \mathbf{R}_{avg} \mathbf{t}_{xyz} + \mathbf{t}_{avg}$) [S1, S2, S4, S9, unofficial].
     - Compute the look-at point in world space [G]. The camera looks towards a focal point located at distance `focal` along the negative z-axis of the average camera:
       $$ \mathbf{l} = \text{cam2world} \times [0, 0, -\text{focal}, 1.0]^T $$
     - Compute the viewing z-axis (forward direction):
       $$ \mathbf{z}_{axis} = \text{normalize}(\mathbf{c} - \mathbf{l}) $$
     - Compute the x-axis (right vector) as the normalized cross product of the fixed world up vector $\mathbf{u}_{world} = [0, 1, 0]$ and $\mathbf{z}_{axis}$:
       $$ \mathbf{x}_{axis} = \text{normalize}(\mathbf{u}_{world} \times \mathbf{z}_{axis}) $$
       [S3, S12, unofficial]. Note: Some implementations use the mean `up` vector from input poses instead of $[0,1,0]$ [S5, S9, unofficial].
     - Compute the y-axis (up vector) as:
       $$ \mathbf{y}_{axis} = \mathbf{z}_{axis} \times \mathbf{x}_{axis} $$
       [S3, S11, unofficial].
     - Construct the view matrix $\mathbf{P}$ using $\mathbf{x}_{axis}, \mathbf{y}_{axis}, \mathbf{z}_{axis}$ as columns and $\mathbf{c}$ as translation:
       $$ \mathbf{P} = [\mathbf{x}_{axis} | \mathbf{y}_{axis} | \mathbf{z}_{axis} | \mathbf{c}] $$
       [S1, S11, unofficial].
     - Append $\mathbf{P}$ to `render_poses`.

4. **Edge Cases and Pitfalls**:
   - **Degenerate Up Vector**: If the camera is looking directly up or down, the cross product with $[0,1,0]$ may vanish [G]. Use the mean input up vector or a fallback vector [S5, S9, unofficial].
   - **Precision**: Ensure `focal` is not zero to avoid division by zero in normalization [G].
   - **Boundary**: The path excludes the last point ($2\pi \times \text{n\_rots}$) to prevent the start and end poses from being identical, which can cause artifacts in video rendering [S1, S7, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def generate_spiral_path(poses, bds, n_frames=120, n_rots=2, focus_distance=0.75, 
                         spiral_scale_r=1.0, spiral_scale_f=1.0, zrate=0.5, 
                         near_stretch=0.9, far_stretch=5.0):
    """
    Generates a forward-facing spiral camera path.
    
    Args:
        poses: (N, 4, 4) array of camera-to-world matrices.
        bds: (2, 3) array of [min_xyz, max_xyz].
        n_frames: Number of poses to generate.
        n_rots: Number of rotations.
        focus_distance: Weight for near/far bound in focal calculation.
        spiral_scale_r: Radius scale factor.
        spiral_scale_f: Focal length scale factor.
        zrate: Vertical oscillation rate.
        near_stretch: Multiplier for min bound.
        far_stretch: Multiplier for max bound.
        
    Returns:
        render_poses: (n_frames, 4, 4) array of camera-to-world matrices.
    """
    # 1. Scene Analysis
    # Compute average pose (simplified arithmetic mean; geometric mean preferred for rotations)
    cam2world = np.mean(poses, axis=0)
    
    # Compute mean up vector from input poses (y-axes)
    up = np.mean(poses[:, :3, 1], axis=0)
    up = up / np.linalg.norm(up)
    
    # Transform centers to average camera space to compute radii
    cam2world_inv = np.linalg.inv(cam2world)
    centers = poses[:, :3, 3]
    centers_h = np.hstack([centers, np.ones((centers.shape[0], 1))])
    centers_cam = (cam2world_inv @ centers_h.T).T[:, :3]
    
    # Compute radii as 90th percentile of absolute values
    radii = np.percentile(np.abs(centers_cam), 90, axis=0)
    radii = radii * spiral_scale_r
    
    # Append 1.0 for homogeneous coordinate
    rads = np.append(radii, 1.0)
    
    # 2. Focal Length Calculation
    near_bound = np.min(bds) * near_stretch
    far_bound = np.max(bds) * far_stretch
    
    focal = 1.0 / ((1.0 - focus_distance) / near_bound + focus_distance / far_bound)
    focal = focal * spiral_scale_f
    
    # 3. Pose Construction
    render_poses = []
    thetas = np.linspace(0, 2 * np.pi * n_rots, n_frames, endpoint=False)
    
    for theta in thetas:
        # Compute local spiral offset
        t_local = np.array([
            np.cos(theta),
            -np.sin(theta),
            -np.sin(theta * zrate),
            1.0
        ])
        t_local = t_local * rads
        
        # Compute camera center in world space
        c = cam2world @ t_local
        c = c[:3]
        
        # Compute look-at point
        lookat_h = np.array([0.0, 0.0, -focal, 1.0])
        lookat = cam2world @ lookat_h
        lookat = lookat[:3]
        
        # Compute z-axis (forward)
        z_axis = c - lookat
        z_axis = z_axis / np.linalg.norm(z_axis)
        
        # Compute x-axis (right)
        x_axis = np.cross(up, z_axis)
        if np.linalg.norm(x_axis) < 1e-6:
            x_axis = np.array([1.0, 0.0, 0.0])
        x_axis = x_axis / np.linalg.norm(x_axis)
        
        # Compute y-axis (up)
        y_axis = np.cross(z_axis, x_axis)
        
        # Construct pose matrix
        pose = np.eye(4)
        pose[:3, 0] = x_axis
        pose[:3, 1] = y_axis
        pose[:3, 2] = z_axis
        pose[:3, 3] = c
        
        render_poses.append(pose)
        
    return np.array(render_poses)
```

## Subtopics

### [Circular Camera Path Generation](2734-circular-camera-path-generation.md)
Circular Camera Path Generation creates a sequence of camera poses arranged in a 360-degree circular trajectory around a central origin at a fixed height and radius. It differs from Spiral Camera Path Generation by omitting the vertical oscillation ($zrate=0$) and maintaining a constant elevation, making it suitable for scenes where vertical variation is not desired or the scene is strictly planar. Choose this when the camera should remain at a constant altitude. Link: [Circular Camera Path Generation](2734-circular-camera-path-generation.md).

### [Spherify Poses](11414-spherify-poses.md)
Spherify Poses reorients a set of input camera poses into a uniform spherical arrangement centered around the scene's centroid, ensuring consistent scale and distribution for novel view synthesis. It differs from Spiral Camera Path Generation by enforcing a strict spherical radius rather than a spiral trajectory with vertical offset, and by computing a 3D center from ray intersections rather than assuming a forward-facing spiral. Choose this when a full 360-degree spherical coverage is required, including overhead and under-view. Link: [Spherify Poses](11414-spherify-poses.md).

### Spiral Camera Pose Generation
A variant that generates camera poses in a circle but uses a specific look-at transformation logic. It computes the eye position based on the angle and radius, then uses a `look_at_view_transform` function to generate the rotation matrix, ensuring the camera always looks at the origin. It differs from the standard spiral by potentially using a different coordinate system convention (e.g., PyTorch3D's `PerspectiveCameras`) and handling the up-vector logic explicitly via the transform function. Choose this when integrating with libraries that provide high-level camera construction utilities. Link: Spiral Camera Pose Generation (Note: No separate article exists, so it is described here).

## Operating characteristics
- **Time Complexity**: $O(N)$ where $N$ is the number of frames, as each pose is computed in constant time [G].
- **Memory Complexity**: $O(N)$ to store the output poses [G].
- **Performance**: Generating 120-200 poses is instantaneous on modern hardware [G].
- **Strengths**: Smooth transitions, covers vertical variation, robust to scene scale via percentile-based radii [S2, S4, S9, unofficial].
- **Limitations**: Assumes forward-facing scenes [G]. The fixed focal length assumption may not match the training data's intrinsics perfectly [G].
- **When to use**: Evaluating NeRF on forward-facing datasets (LLFF, Tanks and Temples) [G].
- **When not to use**: When the camera needs to orbit at a fixed height (use [Orbit Camera Path Generation](7811-orbit-camera-path-generation.md)) or when full spherical coverage is needed (use [Spherify Poses](11414-spherify-poses.md)) [G].

## Background
Spiral camera paths are a standard evaluation protocol in neural radiance field (NeRF) research, particularly for forward-facing scenes [G]. The method was popularized by the original NeRF paper and subsequent implementations in libraries like `nerf-pl` and `multinerf` [S1, S2, S3, unofficial]. It is commonly used to generate video visualizations of novel views, demonstrating the model's ability to interpolate between training poses [G]. The specific parameterization using 90th percentile radii and harmonic mean focal length is a heuristic developed to ensure the camera stays within the scene bounds while maintaining a consistent focus [S4, S9, unofficial].

## Sources
[S1] bmild/nerf, https://github.com/bmild/nerf, fetched 2026-10-26 (unofficial)
[S2] google-research/multinerf, https://github.com/google-research/multinerf, fetched 2026-10-26 (unofficial)
[S3] kwea123/nerf_pl, https://github.com/kwea123/nerf_pl, fetched 2026-10-26 (unofficial)
[S4] nv-tlabs/Difix3D, https://github.com/nv-tlabs/Difix3D, fetched 2026-10-26 (unofficial)
[S5] emmanueladutwum123/nerf-from-scratch, https://github.com/emmanueladutwum123/nerf-from-scratch, fetched 2026-10-26 (unofficial)
[S6] damn8daniel/nerf-from-scratch, https://github.com/damn8daniel/nerf-from-scratch, fetched 2026-10-26 (unofficial)
[S7] weiyithu/NerfingMVS, https://github.com/weiyithu/NerfingMVS, fetched 2026-10-27 (unofficial)
[S8] meshroomHub/mrGSplat, https://github.com/meshroomHub/mrGSplat, fetched 2026-10-27 (unofficial)
[S9] rongduo/DOFGS_implementation, https://github.com/rongduo/DOFGS_implementation, fetched 2026-10-27 (unofficial)
[S10] InanXR/FLASH, https://github.com/InanXR/FLASH, fetched 2026-10-27 (unofficial)
[S11] gkouros/ref-dvgo, https://github.com/gkouros/ref-dvgo, fetched 2026-10-28 (unofficial)
[S12] Fhz2346/Neural-Volume-Rendering-and-Surface-Rendering, https://github.com/Fhz2346/Neural-Volume-Rendering-and-Surface-Rendering, fetched 2026-10-27 (unofficial)

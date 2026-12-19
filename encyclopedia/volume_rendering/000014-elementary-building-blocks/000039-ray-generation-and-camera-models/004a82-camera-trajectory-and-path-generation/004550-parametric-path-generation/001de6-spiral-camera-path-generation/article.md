# Spiral Camera Path Generation

Also called: Camera Path Generation for Evaluation, Forward-Facing Spiral Camera Path, Forward-facing spiral path generation, Novel View Synthesis Path, Render Path Spiral, Spiral Path Generation, load_tankstemple_data spiral generation

## Overview
Spiral Camera Path Generation creates a sequence of camera poses along a spiral trajectory for novel view synthesis, typically in forward-facing scenes [S1, S2, S4, S6, S9, unofficial]. Unlike [Circular Camera Path Generation](2734-circular-camera-path-generation.md) which maintains a fixed height, this method introduces vertical oscillation, and unlike [Spherify Poses](11414-spherify-poses.md) which enforces a strict spherical radius, it allows for elliptical cross-sections and vertical variation [G].

## How it works
**Inputs:**
- `poses`: Array of training camera poses, shape $(N, 4, 4)$, where each pose is a camera-to-world matrix $C_{2W}$ [S1, S9, unofficial].
- `bds`: Bounding box of the scene, containing `[min_bound, max_bound]` [S9, unofficial].
- `n_frames` ($N$): Number of output poses (default 120–200) [S4, S5, S11, unofficial].
- `n_rots` ($R$): Number of full rotations around the scene (default 2) [S5, S9, unofficial].
- `zrate` ($z_{rate}$): Vertical oscillation frequency multiplier (default 0.5) [S5, S9, unofficial].
- `focus_distance` ($f_{dist}$): Weight for near vs far bound in focal calculation (default 0.75) [S4, S9, unofficial].
- `spiral_scale_r` ($s_r$): Multiplier for the camera radii (default 1.0) [S4, S8, unofficial].
- `spiral_scale_f` ($s_f$): Multiplier for the computed focal length (default 1.0) [S4, S8, unofficial].
- `NEAR_STRETCH` ($n_{str}$): Multiplier for min bound (default 0.9) [S2, unofficial].
- `FAR_STRETCH` ($f_{str}$): Multiplier for max bound (default 5.0) [S2, unofficial].

**Outputs:**
- `render_poses`: List of generated camera poses [S9, unofficial].

**Data Structures:**
- `cam2world`: $4 \times 4$ average camera-to-world matrix [S5, S9, unofficial].
- `up`: Average up vector [S5, S9, unofficial].
- `rads`: $4 \times 1$ homogeneous radius vector $[r_x, r_y, r_z, 1]^T$ [S1, S9, unofficial].
- `focal`: Scalar focal length [S4, S9, unofficial].

**Steps:**

1. **Compute Average Pose and Up Vector:**
   Calculate the average camera-to-world matrix `cam2world` and the mean up vector from the input poses [S5, S9, unofficial].
   $$ \text{cam2world} = \text{poses\_avg}(\text{poses}) $$
   [G: `poses_avg` computes the average camera pose from the input poses.]
   The up vector is the mean of the y-axes (index 1) of the rotation matrices [S5, unofficial], or alternatively the normalized sum of the x-axes [S9, unofficial].
   $$ \mathbf{up} = \text{mean}(\text{poses}[:, :3, 1]) $$

2. **Compute Radii:**
   Transform the training camera centers into the average camera's coordinate system to compute the spread [S9, unofficial].
   $$ \mathbf{tt} = \text{ptstocam}(\text{poses}[:, :3, 3].T, \text{cam2world}).T $$
   Compute the 90th percentile of the absolute positions along each axis, scaled by $s_r$:
   $$ \mathbf{r}_{xyz} = \text{percentile}(|\mathbf{tt}|, 90, \text{axis}=0) \times s_r $$
   Append 1.0 to form the homogeneous radius vector:
   $$ \mathbf{rads} = [r_x, r_y, r_z, 1.0] $$
   [S1, S9, unofficial]

3. **Compute Focal Length:**
   Calculate near and far bounds from `bds`:
   $$ d_{near} = \text{bds}_{min} \times n_{str} $$
   $$ d_{far} = \text{bds}_{max} \times f_{str} $$
   [S2, unofficial]
   Compute the focal length using the weighted harmonic mean formula:
   $$ f = \left( \frac{1 - f_{dist}}{d_{near}} + \frac{f_{dist}}{d_{far}} \right)^{-1} \times s_f $$
   [S2, S4, S9, unofficial]

4. **Generate Poses:**
   Initialize empty list `render_poses` [S6, unofficial].
   Iterate $\theta$ from $0$ to $2\pi R$ with $N$ steps (excluding the last point to avoid duplication) [S1, S9, unofficial]:
   $$ \theta_i = \text{linspace}(0, 2\pi R, N, \text{endpoint}=False) $$
   
   For each $\theta$:
   a. Compute the spiral offset vector in the average camera's local space:
   $$ \mathbf{t} = \mathbf{rads} \odot [\cos(\theta), -\sin(\theta), -\sin(\theta \cdot z_{rate}), 1.0] $$
   Note: The signs of the sine terms define the spiral direction and vertical oscillation [S1, S9, unofficial].
   
   b. Transform to world space:
   $$ \mathbf{p} = \text{cam2world} \times \mathbf{t} $$
   $$ \mathbf{c} = \mathbf{p}[:3] $$
   
   c. Compute the look-at point (focal point) in world space:
   $$ \mathbf{l} = \text{cam2world} \times [0, 0, -f, 1.0] $$
   $$ \mathbf{lookat} = \mathbf{l}[:3] $$
   
   d. Compute the viewing direction (z-axis):
   $$ \mathbf{z} = \text{normalize}(\mathbf{c} - \mathbf{lookat}) $$
   [S1, S9, unofficial]
   
   e. Construct the view matrix:
   $$ \mathbf{x} = \text{normalize}(\mathbf{up} \times \mathbf{z}) $$
   $$ \mathbf{y} = \mathbf{z} \times \mathbf{x} $$
   $$ \mathbf{pose} = [\mathbf{x}, \mathbf{y}, \mathbf{z}, \mathbf{c}] $$
   Append $\mathbf{pose}$ to `render_poses` [S7, unofficial].

5. **Return:**
   Return the list of generated poses `render_poses` [S9, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def generate_spiral_path(poses, bds, n_frames=120, n_rots=2, zrate=0.5, 
                         focus_distance=0.75, spiral_scale_r=1.0, 
                         spiral_scale_f=1.0, near_stretch=0.9, far_stretch=5.0):
    """
    Generate a forward-facing spiral camera path.
    
    Args:
        poses: (N, 4, 4) array of training camera-to-world matrices.
        bds: (2, 3) array of [min_xyz, max_xyz] bounds.
        n_frames: Number of poses to generate.
        n_rots: Number of rotations.
        zrate: Vertical oscillation rate.
        focus_distance: Weight for near/far bound in focal calculation.
        spiral_scale_r: Radius scale factor.
        spiral_scale_f: Focal length scale factor.
        near_stretch: Near bound multiplier.
        far_stretch: Far bound multiplier.
        
    Returns:
        render_poses: List of (4, 4) generated pose matrices.
    """
    # Step 1: Average pose and up vector
    centers = poses[:, :3, 3]
    avg_center = np.mean(centers, axis=0)
    
    # Average rotation: mean of y-axes for up vector
    up = np.mean(poses[:, :3, 1], axis=0)
    up = up / np.linalg.norm(up)
    
    # Simplified average pose (mean of translation and rotation components)
    cam2world = np.mean(poses, axis=0)
    
    # Step 2: Compute Radii
    # Transform centers to average camera space: p_cam = R^T @ (p_world - t)
    R = cam2world[:3, :3]
    t = cam2world[:3, 3]
    tt = (R.T @ (centers.T - t[:, np.newaxis])).T
    
    # 90th percentile of absolute positions
    rads_xyz = np.percentile(np.abs(tt), 90, axis=0) * spiral_scale_r
    
    # Homogeneous radius vector
    rads = np.append(rads_xyz, 1.0)
    
    # Step 3: Compute Focal Length
    near_bound = bds[0].min() * near_stretch
    far_bound = bds[1].max() * far_stretch
    
    # Harmonic mean
    focal = 1.0 / ((1.0 - focus_distance) / near_bound + focus_distance / far_bound) * spiral_scale_f
    
    # Step 4: Generate Poses
    render_poses = []
    thetas = np.linspace(0, 2 * np.pi * n_rots, n_frames, endpoint=False)
    
    for theta in thetas:
        # Spiral offset in local space
        t_local = np.array([
            np.cos(theta),
            -np.sin(theta),
            -np.sin(theta * zrate),
            1.0
        ])
        
        # Scale by radii
        t_local = t_local * rads
        
        # Transform to world space
        position = cam2world @ t_local
        c = position[:3]
        
        # Look-at point
        lookat_vec = np.array([0.0, 0.0, -focal, 1.0])
        lookat = cam2world @ lookat_vec
        lookat = lookat[:3]
        
        # Z-axis (viewing direction)
        z = c - lookat
        z = z / np.linalg.norm(z)
        
        # X-axis
        x = np.cross(up, z)
        x = x / np.linalg.norm(x)
        
        # Y-axis
        y = np.cross(z, x)
        
        # Construct pose matrix
        pose = np.eye(4)
        pose[:3, 0] = x
        pose[:3, 1] = y
        pose[:3, 2] = z
        pose[:3, 3] = c
        
        render_poses.append(pose)
        
    return render_poses
```

**Edge Cases and Pitfalls:**
- **Precision:** [G] The harmonic mean calculation for focal length can become unstable if `near_bound` or `far_bound` are close to zero. Ensure bounds are strictly positive.
- **Boundaries:** The `endpoint=False` in the angle linspace ensures the last pose does not duplicate the first, preventing a discontinuity in the path [S1, S9, unofficial].
- **Degenerate Input:** [G] If training poses are collinear or have zero variance in one axis, the 90th percentile radius may be zero, causing division by zero or degenerate camera orientations. Add a small epsilon to radii if necessary.

## Subtopics

### [Circular Camera Path Generation](2734-circular-camera-path-generation.md)
Circular Camera Path Generation creates a sequence of camera poses arranged in a 360-degree circular trajectory around a central origin at a fixed height and radius. It is simpler than the spiral path as it lacks vertical oscillation ($z_{rate}=0$ effectively, or fixed z). Choose this when the scene is flat or when a strict horizontal orbit is required for evaluation.

### [Spherify Poses](11414-spherify-poses.md)
Spherify Poses reorients a set of input camera poses into a uniform spherical arrangement centered around the scene's centroid, ensuring consistent scale and distribution for novel view synthesis. It differs from [Circular Camera Path Generation](2734-circular-camera-path-generation.md) by computing a 3D center from ray intersections rather than assuming a 2D circular path, and from [Spiral Camera Path Generation](1635-spiral-camera-path-generation.md) by enforcing a strict spherical radius rather than a spiral trajectory with vertical offset [G].

### Spiral Camera Pose Generation
A variant that generates camera poses in a circle but constructs the camera using a specific `look_at_view_transform` and `PerspectiveCameras` object, often used in differentiable rendering frameworks [S12, unofficial]. It allows for explicit control over the up vector and focal length per camera, differing from the batch matrix construction in the standard spiral method [S12, unofficial].

## Operating characteristics
- **Time Complexity:** [G] $O(N)$, where $N$ is the number of frames to generate.
- **Memory Complexity:** [G] $O(N)$ to store the output poses.
- **Performance:** Generation is extremely fast, typically taking milliseconds for $N=200$ on a CPU [S11, unofficial].
- **Strengths:** Provides smooth, continuous views for novel view synthesis evaluation; adapts to scene scale via percentile-based radii [S1, S9, unofficial].
- **Limitations:** Assumes forward-facing scenes; may not cover the full volume of complex, non-forward-facing scenes as effectively as spherical paths [S2, S6, unofficial].
- **When to use:** Evaluation of forward-facing NeRFs (e.g., LLFF, Tank & Temple) [S2, S9, unofficial].
- **When not to use:** Scenes with significant depth variation in the z-axis that require full 360-degree coverage including overhead views [S11, unofficial].

## Background
Spiral camera paths were introduced as a standard evaluation protocol for forward-facing scene reconstruction, particularly in the context of the NeRF (Neural Radiance Fields) paper and subsequent works [S1, S2, unofficial]. The method was popularized by the LLFF (Local Light Field Fusion) dataset and the Blender synthetic dataset, where it provides a smooth fly-through for visualizing novel view synthesis quality [S1, S9, unofficial]. It has become a de facto standard in the NeRF community for generating consistent evaluation videos [S4, S6, unofficial].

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

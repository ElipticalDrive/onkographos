# Progressive Optimization with LODs


## Overview
Progressive Optimization with LODs organizes Gaussian primitives into a hierarchical workspace of three detail levels to support fast preview and high-resolution export while avoiding loading all native Gaussians during every optimization stage [S1]. It solves the problem of high GPU memory consumption and optimization instability when processing massive Gaussian datasets by allowing different stages of the pipeline to operate on subsets of the data [S1].

## How it works
The method organizes Gaussian primitives into a progressive workspace and refines them using an ERP-aware differentiable renderer [S1]. The process involves data structure initialization, coordinate transformation, rendering, and staged parameter optimization [S1].

### Inputs and Outputs
**Inputs:**
- Native Gaussian seed set (position, scale, rotation, color, opacity) distributed across shards [S1].
- Camera poses for panoramic views [S1].
- Target LOD configurations (Preview, Practical, Full-Native) [S1].

**Outputs:**
- Optimized Gaussian parameters for each LOD level [S1].
- Packed `.splat` assets for web-based exploration [S1].

### Data Structures
The workspace maintains three LOD tiers [S1]. Each tier stores a subset of the native Gaussians [S1].
- **Preview LOD:** Up to 1,000,000 Gaussians [S1].
- **Practical Warm-Start LOD:** Up to 5,000,000 Gaussians [S1].
- **Full-Native LOD:** Contains all generated primitives [S1].

Sampling is performed proportionally across shards so that each LOD preserves the spatial distribution of the native seed set [S1].

### Coordinate Transformation (ERP-Aware)
The renderer maps 3D Gaussian centers to 2D Equirectangular Projection (ERP) coordinates [S1]. Given a Gaussian center $x_w$ in world coordinates and camera pose $(R_c, t_c)$:

1.  **World to Camera Frame:**
    $$ x_c = R_c (x_w - t_c) $$
    Where $x_c = [x_c, y_c, z_c]^T$ [S1].

2.  **Inverse Spherical Projection to ERP:**
    Calculate spherical coordinates from the camera-frame vector:
    $$ r = \|x_c\| $$
    $$ \theta = x_c / r $$
    $$ \phi = \arcsin(z_c / r) $$
    $$ \lambda = \text{atan2}(y_c, x_c) $$
    
    Map to normalized ERP coordinates $(u, v)$:
    $$ u = \frac{\lambda + \pi}{2\pi} - \frac{1}{2} $$
    $$ v = \frac{\phi + \pi/2}{\pi} $$
    
    **Boundary Handling:**
    - Horizontal coordinates ($u$) wrap around the panorama seam [S1].
    - Vertical coordinates ($v$) are clamped to the valid latitude range [S1].

### Rendering
Instead of hard rasterization, the renderer splats each Gaussian over a local soft footprint [S1].
- **Footprint Size:** Proportional to the tangential scale divided by depth [S1].
- **Benefit:** Provides differentiable imagespace support and more stable gradients [S1].

### Optimization Stages
The optimization proceeds in stages, appending checkpoints to the workspace as additional LODs [S1].

1.  **Appearance Warm-Start:**
    - Geometry (centers) is fixed [S1].
    - Only appearance-related parameters (color, opacity) are updated [S1].
    - This leverages the metrically meaningful lifted RGB-D geometry initialization [S1].

2.  **Optional Conservative Geometry Refinement:**
    - Gaussian centers are allowed to move [S1].
    - **Constraints:**
        - Reduced learning rate [S1].
        - Delayed activation [S1].
        - Bounded displacement [S1].
    - **Purpose:** Prevents photometric gradients from pulling primitives away from the high-resolution geometric initialization [S1].

3.  **Multiview Refinement:**
    - Supervision is restricted to nearby panoramas (neighbor-based strategy) [S1].
    - Avoids optimizing every view against every other view, which is crucial for sparse wide-baseline captures where distant panoramas share little valid support [S1].

4.  **Shardwise Optimization (Large Scenes):**
    - Subsets of the Gaussian scene are processed independently [S1].
    - Allows native-resolution assets to be refined under GPU memory constraints [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def progressive_optimization(native_gaussians, camera_poses, shards):
    # 1. Initialize Workspace LODs
    # Sample proportionally across shards to preserve distribution [S1]
    preview_lod = sample_gaussians(native_gaussians, shards, max_count=1_000_000)
    practical_lod = sample_gaussians(native_gaussians, shards, max_count=5_000_000)
    full_native_lod = native_gaussians

    workspace = {
        'preview': preview_lod,
        'practical': practical_lod,
        'full_native': full_native_lod
    }

    # 2. Stage 1: Appearance Warm-Start [S1]
    for lod_name, lod_gaussians in workspace.items():
        optimize_appearance(lod_gaussians, camera_poses)

    # 3. Stage 2: Conservative Geometry Refinement (Optional) [S1]
    for lod_name, lod_gaussians in workspace.items():
        optimize_geometry_conservative(
            lod_gaussians, camera_poses,
            learning_rate=0.001, activation_delay=100, max_displacement=0.05
        )

    # 4. Stage 3: Multiview Refinement [S1]
    for lod_name, lod_gaussians in workspace.items():
        nearby_cameras = get_nearby_panoramas(camera_poses)
        optimize_multiview(lod_gaussians, nearby_cameras)

    # 5. Stage 4: Shardwise Optimization [S1]
    for shard in shards:
        shard_gaussians = get_shard_gaussians(full_native_lod, shard)
        optimize_shard(shard_gaussians, camera_poses)

    # 6. Export [S1]
    for lod_name, lod_gaussians in workspace.items():
        export_splat(lod_gaussians, filename=f"{lod_name}.splat")

    return workspace

def sample_gaussians(native_gaussians, shards, max_count):
    # Proportional sampling across shards to preserve distribution [S1]
    sampled = []
    for shard in shards:
        shard_gaussians = [g for g in native_gaussians if g.shard_id == shard]
        ratio = len(shard_gaussians) / len(native_gaussians)
        count = int(max_count * ratio)
        sampled.extend(shard_gaussians[:count])
    return sampled

def optimize_appearance(gaussians, camera_poses):
    # Keep geometry fixed, update color and opacity [S1]
    for g in gaussians:
        g.color = update_color(g, camera_poses)
        g.opacity = update_opacity(g, camera_poses)

def optimize_geometry_conservative(gaussians, camera_poses, learning_rate, activation_delay, max_displacement):
    # Allow centers to move with reduced LR, delayed activation, bounded displacement [S1]
    for g in gaussians:
        if current_step > activation_delay:
            displacement = compute_displacement(g, camera_poses)
            if norm(displacement) > max_displacement:
                displacement = displacement / norm(displacement) * max_displacement
            g.center += displacement * learning_rate

def get_nearby_panoramas(camera_poses):
    # Restrict supervision to nearby panoramas [S1]
    return [pose for pose in camera_poses if is_nearby(pose)]

def optimize_multiview(gaussians, nearby_cameras):
    # Optimize against nearby views only [S1]
    for g in gaussians:
        for cam in nearby_cameras:
            render_and_update(g, cam)

def get_shard_gaussians(full_native_lod, shard):
    return [g for g in full_native_lod if g.shard_id == shard]

def optimize_shard(shard_gaussians, camera_poses):
    # Process subsets independently under GPU memory constraints [S1]
    for g in shard_gaussians:
        for cam in camera_poses:
            render_and_update(g, cam)

def export_splat(gaussians, filename):
    # Convert to packed .splat asset: position, scale, RGBA, packed quaternion [S1]
    pass

def erp_renderer(gaussian, camera_pose):
    # Transform to camera frame [S1]
    x_c = rotate_translate(gaussian.center, camera_pose.R, camera_pose.t)

    # Inverse spherical projection to ERP [S1]
    r = norm(x_c)
    theta = x_c[0] / r
    phi = math.asin(x_c[2] / r)
    lambda_ = math.atan2(x_c[1], x_c[0])

    u = (lambda_ + math.pi) / (2 * math.pi) - 0.5
    v = (phi + math.pi / 2) / math.pi

    # Boundary handling [S1]
    u = wrap_around_seam(u)
    v = clamp_latitude(v)

    # Soft footprint splatting [S1]
    footprint_size = gaussian.tangential_scale / depth(x_c)
    return splat_soft_footprint(u, v, footprint_size, gaussian.color, gaussian.opacity)

def rotate_translate(center, R, t):
    return R @ (center - t)

def norm(v):
    return math.sqrt(sum(c**2 for c in v))

def wrap_around_seam(u):
    return u - math.floor(u)

def clamp_latitude(v):
    return max(0.0, min(1.0, v))

def depth(x_c):
    return x_c[2]

def splat_soft_footprint(u, v, size, color, opacity):
    # Differentiable imagespace support [S1]
    return color, opacity
```

### Parameters
- **Preview LOD Limit:** 1,000,000 Gaussians [S1].
- **Practical Warm-Start LOD Limit:** 5,000,000 Gaussians [S1].
- **Learning Rate:** Reduced for geometry refinement [S1].
- **Footprint Size:** Proportional to tangential scale / depth [S1].

### Edge Cases and Pitfalls
- **Sparse Wide-Baseline Captures:** Using distant panoramas for supervision can introduce unstable visibility constraints [S1]. The method mitigates this by restricting supervision to nearby panoramas [S1].
- **Photometric Gradient Pull:** Unconstrained geometry optimization can pull primitives away from the high-resolution geometric initialization [S1]. Mitigated by bounded displacement and delayed activation [S1].
- **GPU Memory:** Full-native optimization on large scenes requires shardwise processing to avoid OOM errors [S1].

## Subtopics

## Operating characteristics
- **Time Complexity:** Depends on the number of Gaussians in the active LOD and the number of views [S1]. Shardwise optimization allows parallel processing of subsets, reducing wall-clock time for large scenes by enabling concurrent refinement [S1].
- **Memory Complexity:** Linear with respect to the number of Gaussians in the current LOD [S1]. By using Preview (1M) and Practical (5M) LODs, memory usage is significantly lower than loading the full-native set during early optimization stages [S1].
- **Measured Performance:** Not given in the sources.
- **Scaling:** Scales to large scenes via shardwise optimization, which processes subsets independently under GPU memory constraints [S1].
- **Strengths:**
    - Fast preview capabilities due to low-res LODs [S1].
    - Stable optimization is achieved by decoupling appearance and geometry refinement [S1].
    - Robust handling of sparse panoramic data via neighbor-based supervision [S1].
- **Limitations:**
    - Requires careful tuning of conservative geometry refinement parameters (learning rate, delay, bounds) [S1].
    - ERP projection introduces seam wrapping and latitude clamping artifacts if not handled correctly [S1].
- **When to use:** When optimizing large-scale Gaussian splat scenes from sparse panoramic inputs where GPU memory is limited and stable convergence is critical [S1].
- **When not to use:** For small scenes where full-native optimization fits in memory and rapid convergence is not hindered by photometric gradients [S1].

## Background
The method originates from **PanoGS** (PanoGS: Foundation-Depth-Guided High-Resolution Gaussian Splatting from Sparse Panoramic Images for Interactive Web3D Exploration), published in **2026** [S1]. It was developed to address the challenges of interactive web-based exploration of high-resolution Gaussian splats derived from sparse panoramic inputs [S1]. The key innovation is the integration of a progressive workspace with three LODs and an ERP-aware differentiable renderer, allowing for efficient optimization and export of web-friendly splat assets [S1].

## Sources
[S1] PanoGS: Foundation-Depth-Guided High-Resolution Gaussian Splatting from Sparse Panoramic Images for Interactive Web3D Explora..., https://albertojaspe.net/publications/2026-Web3D-PanoGS.pdf, fetched 2026-10-29

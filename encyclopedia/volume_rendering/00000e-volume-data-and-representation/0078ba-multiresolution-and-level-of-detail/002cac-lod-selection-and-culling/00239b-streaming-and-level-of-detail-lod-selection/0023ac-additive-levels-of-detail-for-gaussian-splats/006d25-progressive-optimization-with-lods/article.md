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
    - Updates appearance-related parameters, mainly color and opacity [S1].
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

    workspace = {'preview': preview_lod, 'practical': practical_lod, 'full_native': full_native_lod}

    # 2. Stage 1: Appearance Warm-Start [S1]
    for lod_name, lod_gaussians in workspace.items():
        optimize_appearance(lod_gaussians, camera_poses, lr=0.01)

    # 3. Stage 2: Conservative Geometry Refinement (Optional) [S1]
    for lod_name, lod_gaussians in workspace.items():
        optimize_geometry_conservative(lod_gaussians, camera_poses, lr=0.001, delay=100, bound=0.05)

    # 4. Stage 3: Multiview Refinement [S1]
    for lod_name, lod_gaussians in workspace.items():
        nearby = get_nearby_panoramas(camera_poses, threshold=5.0)
        optimize_multiview(lod_gaussians, nearby, lr=0.001)

    # 5. Stage 4: Shardwise Optimization [S1]
    for shard in shards:
        shard_gaussians = get_shard_gaussians(full_native_lod, shard)
        optimize_shard(shard_gaussians, camera_poses, lr=0.001)

    # 6. Export [S1]
    for lod_name, lod_gaussians in workspace.items():
        export_splat(lod_gaussians, filename=f"{lod_name}.splat")

    return workspace

def sample_gaussians(native_gaussians, shards, max_count):
    sampled = []
    total = len(native_gaussians)
    for shard in shards:
        shard_gaussians = [g for g in native_gaussians if g.shard_id == shard]
        count = int(max_count * (len(shard_gaussians) / total)) if total > 0 else 0
        sampled.extend(shard_gaussians[:count])
    return sampled

def optimize_appearance(gaussians, camera_poses, lr):
    # Keep geometry fixed, update appearance-related parameters, mainly color and opacity [S1]
    for _ in range(100):
        for g in gaussians:
            for cam in camera_poses:
                loss = compute_rendering_loss(g, cam)
                g.color -= lr * (loss * g.color)
                g.opacity -= lr * (loss * g.opacity)

def optimize_geometry_conservative(gaussians, camera_poses, lr, delay, bound):
    # Allow centers to move with reduced LR, delayed activation, bounded displacement [S1]
    step = 0
    for _ in range(200):
        step += 1
        for g in gaussians:
            if step > delay:
                displacement = np.zeros(3)
                for cam in camera_poses:
                    displacement += compute_rendering_loss(g, cam) * (g.center - cam.position)
                if np.linalg.norm(displacement) > bound:
                    displacement = displacement / np.linalg.norm(displacement) * bound
                g.center += displacement * lr

def get_nearby_panoramas(camera_poses, threshold):
    # Restrict supervision to nearby panoramas [S1]
    nearby = []
    for i, pose_i in enumerate(camera_poses):
        for j, pose_j in enumerate(camera_poses):
            if i != j and np.linalg.norm(pose_i.position - pose_j.position) < threshold:
                nearby.append(pose_j)
    return nearby

def optimize_multiview(gaussians, nearby_cameras, lr):
    # Optimize against nearby views only [S1]
    for _ in range(100):
        for g in gaussians:
            for cam in nearby_cameras:
                loss = compute_rendering_loss(g, cam)
                g.color -= lr * (loss * g.color)
                g.opacity -= lr * (loss * g.opacity)

def get_shard_gaussians(full_native_lod, shard):
    return [g for g in full_native_lod if g.shard_id == shard]

def optimize_shard(shard_gaussians, camera_poses, lr):
    # Process subsets independently under GPU memory constraints [S1]
    for _ in range(100):
        for g in shard_gaussians:
            for cam in camera_poses:
                loss = compute_rendering_loss(g, cam)
                g.center -= lr * (loss * g.center)
                g.color -= lr * (loss * g.color)

def export_splat(gaussians, filename):
    # Convert to packed .splat asset: position, scale, RGBA, packed quaternion [S1]
    pass

def compute_rendering_loss(gaussian, camera_pose):
    # ERP projection and soft footprint splatting [S1]
    u, v, footprint_size = erp_project(gaussian, camera_pose)
    return (footprint_size * gaussian.opacity) ** 2

def erp_project(gaussian, camera_pose):
    # Transform to camera frame [S1]
    x_c = rotate_translate(gaussian.center, camera_pose.R, camera_pose.t)

    # Inverse spherical projection to ERP [S1]
    r = np.linalg.norm(x_c)
    phi = math.asin(x_c[2] / r)
    lambda_ = math.atan2(x_c[1], x_c[0])

    u = (lambda_ + math.pi) / (2 * math.pi) - 0.5
    v = (phi + math.pi / 2) / math.pi

    # Boundary handling [S1]
    u = wrap_around_seam(u)
    v = clamp_latitude(v)

    # Soft footprint size [S1]
    footprint_size = gaussian.tangential_scale / max(depth(x_c), 1e-6)
    return u, v, footprint_size

def rotate_translate(center, R, t):
    return R @ (center - t)

def wrap_around_seam(u):
    return u - math.floor(u)

def clamp_latitude(v):
    return max(0.0, min(1.0, v))

def depth(x_c):
    return x_c[2]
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
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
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
- **When not to use:** Not given in the sources.

## Background
The method originates from **PanoGS** (PanoGS: Foundation-Depth-Guided High-Resolution Gaussian Splatting from Sparse Panoramic Images for Interactive Web3D Exploration), published in **2026** [S1]. It was developed to address the challenges of interactive web-based exploration of high-resolution Gaussian splats derived from sparse panoramic inputs [S1]. The key innovation is the integration of a progressive workspace with three LODs and an ERP-aware differentiable renderer, allowing for efficient optimization and export of web-friendly splat assets [S1].

## Sources
[S1] PanoGS: Foundation-Depth-Guided High-Resolution Gaussian Splatting from Sparse Panoramic Images for Interactive Web3D Explora..., https://albertojaspe.net/publications/2026-Web3D-PanoGS.pdf, fetched 2026-10-29

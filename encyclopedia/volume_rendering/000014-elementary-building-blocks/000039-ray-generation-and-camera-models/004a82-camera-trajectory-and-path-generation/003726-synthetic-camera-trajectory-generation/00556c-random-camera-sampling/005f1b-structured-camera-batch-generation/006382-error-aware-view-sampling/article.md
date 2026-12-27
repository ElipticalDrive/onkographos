# Error-aware View Sampling


## Overview
Error-aware view sampling is a dynamic camera trajectory generation method that refines camera positions based on the current rendering error to ensure focused coverage of complex or poorly reconstructed regions [S1].

## How it works
The method operates in two phases: initial global coverage and iterative local refinement [S1].

**Inputs:**
- Reference image [S1].
- Current rendered image [S1].
- Set of 3D points [S1].
- Hyperparameters: $K$ (number of points for focal center) and sampling radius [S1].

**Outputs:**
- New camera poses (position and orientation) [S1].

**Data Structures:**
- Reference and rendered images [S1].
- 3D points [S1].
- Camera pose: Position $\mathbf{c}$ and look-at target $\mathbf{t}$ [G].

**Steps:**

1. **Initial Sampling (Global Coverage):**
   - Sample camera positions on a hulling sphere surrounding the object using farthest point sampling to ensure uniform initial distribution [S1].
   - Randomly perturb these sampled positions to break symmetry [S1].
   - Set the camera look-at target to the center of the object (centroid of the 3D points) [S1].
   - Repeat this process periodically during optimization to maintain global coverage [S1].

2. **Error-Aware Refinement (Local Focus):**
   - Downsample the reference image and the current rendered image [S1].
   - Compute the pixel-wise error between the downsampled images [S1].
   - Find the pixel coordinates $(u_{max}, v_{max})$ with the largest error value [S1].
   - Identify $K$ 3D points whose projection onto the image plane is closest to $(u_{max}, v_{max})$ [S1].
   - Calculate the mean 3D position $\mathbf{c}_{focus}$ of these $K$ points:
     $$ \mathbf{c}_{focus} = \frac{1}{K} \sum_{i=1}^{K} \mathbf{p}_i $$
     where $\mathbf{p}_i$ are the selected 3D points [S1].
   - Sample new camera positions on a sphere centered at $\mathbf{c}_{focus}$ with a relatively small radius (distance) [S1].
   - Set the new camera look-at target to $\mathbf{c}_{focus}$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def error_aware_view_sampling(points, ref_img, render_img, K, radius, fps_count, num_local_views, current_cam):
    # Phase 1: Initial Global Sampling (performed periodically)
    global_positions = farthest_point_sampling_on_sphere(fps_count)
    global_positions = [add_3d(p, random_perturbation(p)) for p in global_positions]
    object_center = [sum(p[i] for p in points) / len(points) for i in range(3)]
    global_cameras = [Camera(pos, object_center) for pos in global_positions]

    # Phase 2: Error-Aware Refinement
    # Downsample images (stride 4)
    ref_down = [[ref_img[r][c] for c in range(0, len(ref_img[0]), 4)] for r in range(0, len(ref_img), 4)]
    render_down = [[render_img[r][c] for c in range(0, len(render_img[0]), 4)] for r in range(0, len(render_img), 4)]

    # Compute error map and find max error pixel
    error_map = [[abs(ref_down[r][c] - render_down[r][c]) for c in range(len(ref_down[0]))] for r in range(len(ref_down))]
    max_val = -1.0
    max_r, max_c = 0, 0
    for r in range(len(error_map)):
        for c in range(len(error_map[0])):
            if error_map[r][c] > max_val:
                max_val = error_map[r][c]
                max_r, max_c = r, c
    max_error_pixel = (max_c, max_r) # (u, v)

    # Project points to image plane and find K closest
    projected_points = [project_to_image_plane(p, current_cam) for p in points]
    distances = [math.hypot(projected_points[i][0] - max_error_pixel[0], projected_points[i][1] - max_error_pixel[1]) for i in range(len(projected_points))]
    k_indices = sorted(range(len(distances)), key=lambda i: distances[i])[:K]
    k_points = [points[i] for i in k_indices]

    # Compute focal center
    focal_center = [sum(p[i] for p in k_points) / len(k_points) for i in range(3)]

    # Sample local cameras
    local_positions = sample_on_sphere(focal_center, radius, num_local_views)
    local_cameras = [Camera(pos, focal_center) for pos in local_positions]

    return global_cameras, local_cameras

def farthest_point_sampling_on_sphere(n):
    # Iterative farthest-point sampling on a unit sphere [G]
    if n <= 0: return []
    pts = [random_unit_vector()]
    for _ in range(1, n):
        max_d = -1.0
        best = random_unit_vector()
        for _ in range(100): # heuristic candidate sampling
            cand = random_unit_vector()
            d = min(math.hypot(cand[0]-p[0], cand[1]-p[1], cand[2]-p[2]) for p in pts)
            if d > max_d:
                max_d = d
                best = cand
        pts.append(best)
    return pts

def random_perturbation(pt, scale=0.1):
    return [pt[i] + random.gauss(0, 1) * scale for i in range(3)]

def project_to_image_plane(pt, cam):
    # Perspective projection to image coordinates [G]
    dx, dy, dz = pt[0] - cam.pos[0], pt[1] - cam.pos[1], pt[2] - cam.pos[2]
    if dz <= 0: return (0.0, 0.0) # behind camera
    fx, fy = 1.0, 1.0
    cx, cy = 0.0, 0.0
    u = fx * (dx / dz) + cx
    v = fy * (dy / dz) + cy
    return (u, v)

def sample_on_sphere(center, radius, n):
    return [add_3d(center, scale_3d(random_unit_vector(), radius)) for _ in range(n)]

def random_unit_vector():
    return normalize_3d([random.gauss(0, 1) for _ in range(3)])

def normalize_3d(v):
    mag = math.sqrt(sum(x*x for x in v))
    return [x/mag for x in v] if mag > 0 else [0.0, 0.0, 0.0]

def add_3d(a, b):
    return [a[i] + b[i] for i in range(3)]

def scale_3d(v, s):
    return [v[i] * s for i in range(3)]

class Camera:
    def __init__(self, pos, target):
        self.pos = pos
        self.target = target
```

**Parameters:**
- $K$: Number of points to average for the focal center [S1].
- Radius: Distance from the focal center for sampling new cameras. Described as "relatively small" [S1].
- Downsampling factor: Not given in the sources [G].
- FPS count: Not given in the sources [G].

**Edge Cases and Pitfalls:**
- Precision: Downsampling images may smooth out high-frequency errors, leading to suboptimal focal points [G].
- Boundaries: If the object has complex topology, the initial uniform sampling may be insufficient, necessitating the error-aware step [S1].
- Degenerate Input: If fewer than $K$ points are available (e.g., too few points), the method fails [G].

## Subtopics

### Mesh-Guided Multi-View Sampling
This variant uses a target mesh and camera poses to sample views [S2]. At each training step, $V$ camera views are sampled [S2]. All rays hitting the mesh across these views are identified [S2]. A random subset of these rays is selected to provide uniform coverage around the object [S2]. The rendering error against ground-truth pixels at the ray intersections is minimized to drive optimization (e.g., HKTex optimization) [S2].

## Operating characteristics
- Time Complexity: Not given in the sources [G].
- Memory Complexity: Not given in the sources [G].
- Strengths: Quickly converges on complex shapes by focusing on high-error regions. Improves point positions in small holes during large shape deformation [S1].
- Limitations: Requires rendering at each step to compute error, which can be computationally expensive [G].
- When to use: When optimizing geometry or texture for complex shapes where uniform sampling is insufficient [S1].
- When not to use: When computational resources are limited and rendering is too slow [G].

## Background
The method was introduced in "Differentiable surface splatting for point-based geometry processing" [S1]. It addresses the challenge of quick convergence in differentiable rendering for point-based geometry editing [S1]. The authors found that simple uniform sampling on a hulling sphere was insufficient for shapes with complex topology, leading to the development of the error-aware refinement strategy [S1].

## Sources
[S1] Differentiable surface splatting for point-based geometry processing, https://doi.org/10.1145/3355089.3356513, fetched 2026-10-26
[S2] Heat Kernel Textures the Geodesic Gaussians That Do Not Splat, https://doi.org/10.1007/978-3-032-37595-7_17, fetched 2026-10-29

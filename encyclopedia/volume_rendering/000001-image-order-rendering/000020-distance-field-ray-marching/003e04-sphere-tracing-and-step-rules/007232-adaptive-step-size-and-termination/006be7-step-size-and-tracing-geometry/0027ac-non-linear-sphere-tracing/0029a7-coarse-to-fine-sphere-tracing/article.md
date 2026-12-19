# Coarse-to-Fine Sphere Tracing

Also called: Multi-pass Sphere Tracing, Aggressive Marching with Resolution Splitting

## Overview
Coarse-to-Fine Sphere Tracing is a rendering strategy that accelerates distance-field ray marching by initiating the trace at a lower image resolution and progressively splitting rays to higher resolutions [S1, S2]. It leverages the spatial coherence of rays, where nearby rays in coarse grids march similarly, to reduce the computational load for final high-resolution steps [S1, S2]. Unlike single-resolution sphere tracing, this method trades off initial precision for speed, offering performance gains that depend on the convergence speed of the underlying tracing algorithm [S1, S2].

## How it works
**Inputs:**
- Signed Distance Function (SDF) query function $SDF(p)$ [G].
- Ray origin $O$ and direction $D$ for each pixel [G].
- Target image resolution $W \times H$ [G].
- Aggressive marching factor $\alpha$ (typically 1.5) [S1].
- Termination threshold $\epsilon$ (estimated minimal distance between 3D points of neighboring pixels) [S1].

**Outputs:**
- Final surface hit position and normal for each pixel [G].

**Data Structures:**
- Current resolution grid $R_{curr} \times C_{curr}$ [G].
- Ray state array storing origin, direction, current position $P$, and accumulated distance $t$ [G].
- SDF values array for the current grid [G].

**Numbered Steps:**
1. **Initialization:** Start with a coarse resolution, typically $1/4$ of the original resolution (e.g., $256 \times 256$ for a $512 \times 512$ target) [S1]. Initialize rays for this coarse grid [G].
2. **Aggressive Marching:** Perform a fixed number of marching steps (typically 3) at the current resolution [S1]. In each step, update the ray position using the aggressive strategy: $P_{new} = P_{old} + \alpha \cdot SDF(P_{old}) \cdot D$, where $\alpha = 1.5$ [S1]. This accelerates convergence, especially when far from the surface or when the ray angle with the surface normal is small [S1].
3. **Resolution Splitting:** If the current resolution is less than the target resolution, split each ray into four rays to double the resolution (quadrupling the pixel count) [S1]. Interpolate or duplicate ray states to the new finer grid [G].
4. **Repeat:** Repeat steps 2 and 3 until the full target resolution is reached. For a $1/4$ start to full resolution, this requires 6 splitting steps [S1].
5. **Final Convergence:** Continue standard sphere tracing at full resolution until all rays converge (i.e., $SDF(P) < \epsilon$) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Ray:
    def __init__(self, origin, direction, position=None, accumulated_distance=0.0):
        self.origin = origin
        self.direction = direction
        self.position = position if position is not None else origin
        self.accumulated_distance = accumulated_distance

def create_rays(origins, directions, width, height):
    rays = []
    for i in range(height):
        for j in range(width):
            idx = i * width + j
            rays.append(Ray(origins[idx], directions[idx]))
    return rays

def split_rays(rays, new_width, new_height):
    new_rays = []
    for ray in rays:
        for _ in range(4):
            new_rays.append(Ray(ray.origin, ray.direction, ray.position, ray.accumulated_distance))
    return new_rays

def all_converged(rays, epsilon, sdf_query):
    return all(sdf_query(ray.position) < epsilon for ray in rays)

def coarse_to_fine_sphere_trace(ray_origins, ray_directions, target_width, target_height, sdf_query, alpha=1.5, epsilon=0.01):
    curr_width = target_width // 2
    curr_height = target_height // 2
    rays = create_rays(ray_origins, ray_directions, curr_width, curr_height)
    
    while curr_width < target_width:
        for _ in range(3):
            for ray in rays:
                dist = sdf_query(ray.position)
                ray.position = ray.position + alpha * dist * ray.direction
                ray.accumulated_distance += alpha * dist
        new_width = curr_width * 2
        new_height = curr_height * 2
        rays = split_rays(rays, new_width, new_height)
        curr_width = new_width
        curr_height = new_height
        
    while not all_converged(rays, epsilon, sdf_query):
        for ray in rays:
            dist = sdf_query(ray.position)
            ray.position = ray.position + dist * ray.direction
            ray.accumulated_distance += dist
            
    return rays
```

**Parameters:**
- $\alpha$: Aggressive marching factor, typically 1.5 [S1].
- $\epsilon$: Termination threshold, estimated as $2 \times$ minimal distance between 3D points of neighboring pixels [S1].
- Steps per split: 3 marching steps before each resolution doubling [S1].

**Edge Cases and Pitfalls:**
- **Surface Penetration:** Aggressive marching may cause rays to pass through the surface ($SDF < 0$), which is crucial for sampling space behind the surface [S1].
- **Termination Threshold:** The threshold $\epsilon$ is set to the estimated minimal distance between 3D points of neighboring pixels [S1].
- **Precision:** Lower resolution steps may introduce initial position errors, but spatial coherence helps mitigate this [S1, S2].

## Subtopics

### [Multi-Resolution Sphere Tracing](9465-multi-resolution-sphere-tracing.md)
Multi-Resolution Sphere Tracing is a rendering strategy that improves performance by gradually increasing the resolution of the sphere tracing process across multiple render passes. It leverages the observation that rays have already been traced far along during lower-resolution passes, reducing the computational load for the final high-resolution steps. Unlike single-resolution sphere tracing, this method trades off initial precision for speed, offering performance gains that depend on the convergence speed of the underlying tracing algorithm.

### Low-Resolution Acceleration Phase
An optimization for primary rays in GPU scheduling that uses low-resolution sphere tracing for initial steps [S2]. Provides a speedup of 30-50% over straightforward per-pixel ray tracing [S2].

## Operating characteristics
- **Time Complexity:** Reduced compared to single-resolution sphere tracing due to fewer steps at high resolution [S1]. The aggressive marching factor $\alpha$ further reduces iterations [S1].
- **Memory Complexity:** Similar to single-resolution, but requires storing ray states across multiple resolution levels during splitting [S1].
- **Measured Performance:** Provides a speedup of 30-50% over straightforward per-pixel ray tracing [S2]. Binary sphere tracing performed poorly, requiring approximately twice as many iterations [S2].
- **Strengths:** Faster convergence due to aggressive marching and reduced high-resolution steps [S1]. Effective for primary rays in GPU scheduling [S2].
- **Limitations:** Aggressive marching may cause rays to pass through the surface ($SDF < 0$), requiring sampling of space behind the surface [S1].
- **When to Use:** When rendering complex implicit surfaces with high computational cost per SDF query [S1]. When GPU scheduling benefits from low-resolution acceleration [S2].
- **When Not to Use:** When high precision is critical from the start, or when the scene has low spatial coherence [S1, S2].

## Background
Coarse-to-Fine Sphere Tracing was introduced in the DIST paper (2020) as a strategy to speed up sphere tracing by starting at low resolution and splitting rays to higher resolutions [S1]. It builds on the observation that nearby rays march similarly, leveraging this property for performance gains [S1]. The method is used in rendering deep implicit signed distance functions with differentiable sphere tracing [S1].

## Sources
[S1] DIST: Rendering Deep Implicit Signed Distance Function With Differentiable Sphere Tracing, https://doi.org/10.1109/cvpr42600.2020.00209, fetched 2026-10-26
[S2] Kernel-Reflection Sequences, https://doi.org/10.2312/stag.20161364, fetched 2026-10-26

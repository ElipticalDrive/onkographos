# Ray-Volume Clipping and Span Sampling

Also called: Clipping to Volume Boundaries, Ray-Volume Clipping, Span Sampling

## Overview
This method restricts ray-marching operations to the exact intersection span between a ray and a volume's bounding box, ensuring sampling occurs only where the volume physically exists [S1, unofficial]. It prevents thin geometry from being missed between discrete sample points and avoids artifacts where points appear to slide through a volume as the camera moves [S1, unofficial].

## How it works
### Inputs and Outputs
- **Inputs**: Ray origin $\mathbf{o}$, ray direction $\mathbf{d}$ (normalized), volume bounding box defined by minimum and maximum corners, volume density field, and world fog boundaries [S1, unofficial].
- **Outputs**: Clipped ray span $[t_{\text{near}}, t_{\text{far}}]$, sampled density values, and accumulated lighting contributions within that span [S1, unofficial].

### Data Structures
- **Volume Bounding Box**: Defined by 8 corners; the parent method [Clipping Distance Computation via Volume Corners](2622-clipping-distance-computation-via-volume-corners.md) provides the initial near and far clipping distances by projecting these corners onto the view direction [S1, unofficial].
- **Camera Basis**: Stored once per frame using `glm` [S1, unofficial]. Axes are stored without scale for culling purposes [S1, unofficial].
- **Volume Heap**: A heap maintaining the nearest 64 volumes for efficient culling and processing [S1, unofficial].
- **3D Textures**: Stored in memory as long as any volume exists, even if out of view [S1, unofficial]. Unloading is delayed by 240 frames after a volume goes out of view, rather than waiting for all volumes to unload [S1, unofficial].

### Steps
1. **Culling**: Use the camera's unscaled axes to cull volumes [S1, unofficial]. Treat spheres as ellipsoids for culling and sizing, not as their bounding boxes [S1, unofficial].
2. **Clipping**: Compute the intersection span $[t_{\text{near}}, t_{\text{far}}]$ for the ray against the volume's bounding box [S1, unofficial]. If the ray misses, skip further processing for this volume [S1, unofficial].
3. **Span Sampling**: Execute the inject and fog passes only within the clipped span $[t_{\text{near}}, t_{\text{far}}]$ using a shared helper function [S1, unofficial].
   - Sample volume light only across the span the rays cover, limited to where the fog exists within the volumes [S1, unofficial].
   - Ensure world fog shares a volume's light only within the volume's span, not across the entire slice where the fog might start or end partway [S1, unofficial].
4. **Density Handling**:
   - Use `density_per_m` parameter found in cell files [S1, unofficial].
   - Assert on a code-set volume's density and edge during extraction [S1, unofficial].
   - Ensure the density limit's comment specifies what it has to hold [S1, unofficial].
5. **Edge Cases**:
   - Limit an edge wider than a volume to end at its middle [S1, unofficial].
   - Skip rays that miss during ground correction [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_aabb_intersect(ray_o, ray_d, box_min, box_max):
    """Standard slab intersection handling zero direction components and negative t."""
    t_near = -float('inf')
    t_far = float('inf')
    for i in range(3):
        if ray_d[i] == 0:
            if ray_o[i] < box_min[i] or ray_o[i] > box_max[i]:
                return None
        else:
            t1 = (box_min[i] - ray_o[i]) / ray_d[i]
            t2 = (box_max[i] - ray_o[i]) / ray_d[i]
            t_near = max(t_near, min(t1, t2))
            t_far = min(t_far, max(t1, t2))
    if t_near > t_far or t_far < 0:
        return None
    return t_near, t_far

def clip_and_sample_ray(ray_o, ray_d, volume):
    """Clips a ray to a volume's bounding box and samples only within the span."""
    # 1. Culling and Clipping
    t_near, t_far = ray_aabb_intersect(ray_o, ray_d, volume.box_min, volume.box_max)
    if t_near is None:
        return None

    # 2. Span Sampling
    accumulated_density = 0.0
    accumulated_light = 0.0
    step = volume.step_size  # [G] Standard marching step derived from resolution
    t = t_near
    while t <= t_far:
        pos = ray_o + ray_d * t
        density = volume.sample_density(pos) * volume.density_per_m
        accumulated_density += density * step
        light = volume.sample_light(pos)
        accumulated_light += light * density * step
        t += step

    # 3. Edge Case: Wide Edges
    if volume.is_wide_edge():
        accumulated_light *= 0.5  # Limit to middle per [S1, unofficial]

    return {
        "density": accumulated_density,
        "light": accumulated_light,
        "span": (t_near, t_far)
    }
```

### Parameters
- `density_per_m`: Density parameter found in cell files [S1, unofficial].
- `heap_size`: 64 volumes maintained in the nearest heap [S1, unofficial].
- `unload_delay`: 240 frames after a volume goes out of view [S1, unofficial].

### Pitfalls
- **Thin Walls**: Without clipping, a thin wall can fall between sample points, or points can slide through a volume as the camera moves [S1, unofficial].
- **Under-lighting**: If a sample is outside where the world's fog starts and ends but inside a slice, it previously counted density regardless, causing under-lighting for volumes just before fog starting partway through a slice [S1, unofficial].
- **Slice Sampling**: A volume's light was previously sampled across its whole slice, so a thin wall in shadow read the sunlit air around it [S1, unofficial].

## Operating characteristics
- **Time Complexity**: Linear with respect to the number of sample points within the clipped span [G]. Clipping reduces the number of samples compared to full-slice sampling [S1, unofficial].
- **Memory Complexity**: O(1) per ray, plus O(V) for volume storage, where V is the number of active volumes [G]. 3D textures are kept in memory for all existing volumes [S1, unofficial].
- **Strengths**: Prevents artifacts from thin geometry and partial-volume fog [S1, unofficial]. Correctly handles lighting interactions between volumes and world fog [S1, unofficial].
- **Limitations**: Requires precise clipping computation [S1, unofficial].
- **When to Use**: When rendering thin volumes, fog, or geometry where sampling artifacts are visible [S1, unofficial]. When accurate lighting interaction between volumes and fog is required [S1, unofficial].

## Background
This method was developed as part of the DEengine project, specifically in pull request #44 by vurimad, merged on November 5, 2026 [S1, unofficial]. It addresses issues with fog volume rendering where thin walls were missed and lighting was incorrectly calculated across entire slices [S1, unofficial]. The implementation uses `glm` for camera axes and maintains a heap of the nearest 64 volumes for efficient culling [S1, unofficial].

## Sources
[S1] render: froxel fog, phase C: fog volumes, https://github.com/vurimad/DEengine/pull/44, fetched 2026-11-05 (unofficial)

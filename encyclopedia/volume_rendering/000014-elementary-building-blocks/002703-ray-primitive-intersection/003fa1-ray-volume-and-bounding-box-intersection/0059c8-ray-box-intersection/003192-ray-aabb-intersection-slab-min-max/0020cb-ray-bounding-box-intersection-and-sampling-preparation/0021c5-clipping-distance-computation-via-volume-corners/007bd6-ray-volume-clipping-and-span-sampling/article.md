# Ray-Volume Clipping and Span Sampling

Also called: Clipping to Volume Boundaries, Ray-Volume Clipping, Span Sampling

## Overview
This method restricts ray-marching operations to the specific intersection span between a ray and a volume's bounding box, ensuring that sampling occurs only where the volume physically exists. It prevents thin geometry from being missed between discrete sample points and avoids artifacts where points appear to slide through a volume as the camera moves. Unlike sibling methods that may sample across entire slices or ignore boundary constraints, this approach isolates the lighting and density calculations to the exact clipped interval, which is critical for correctly handling thin walls and partial-volume fog interactions.

## How it works
### Inputs and Outputs
- **Inputs**: Ray origin $\mathbf{o}$, ray direction $\mathbf{d}$ (normalized), volume bounding box defined by min/max corners, volume density field, and world fog boundaries.
- **Outputs**: Clipped ray span $[t_{near}, t_{far}]$, sampled density values, and accumulated lighting contributions within that span.

### Data Structures
- **Volume Bounding Box**: Defined by 8 corners. The parent method [Clipping Distance Computation via Volume Corners](2622-clipping-distance-computation-via-volume-corners.md) provides the near and far clipping distances $t_{near}$ and $t_{far}$ by projecting these corners onto the view direction.
- **Camera Basis**: Stored once per frame using `glm` [S1, unofficial]. Axes are stored without scale for culling purposes [S1, unofficial].
- **Volume Heap**: A heap maintaining the nearest 64 volumes for efficient culling and processing [S1, unofficial].
- **3D Textures**: Stored in memory as long as any volume exists, even if out of view [S1, unofficial]. Unloading is delayed by 240 frames after a volume goes out of view [S1, unofficial].

### Steps
1. **Culling**: Use the camera's unscaled axes to cull volumes. Treat spheres as ellipsoids for culling/sizing, not as their bounding boxes [S1, unofficial].
2. **Clipping**: Compute the intersection span $[t_{near}, t_{far}]$ for the ray against the volume's bounding box. If the ray misses, skip further processing for this volume [S1, unofficial].
3. **Span Sampling**: Execute the inject and fog passes only within the clipped span $[t_{near}, t_{far}]$ using a shared helper function [S1, unofficial].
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
def clip_and_sample_ray(ray_origin, ray_direction, volume):
    """
    Clips a ray to a volume's bounding box and samples only within the span.
    """
    # 1. Culling and Clipping
    # Use pre-computed t_near and t_far from parent method
    t_near, t_far = compute_clipping_distances(ray_origin, ray_direction, volume.corners)
    
    # If ray misses, skip
    if t_near > t_far:
        return None

    # 2. Span Sampling
    # Shared helper for inject and fog passes
    accumulated_density = 0.0
    accumulated_light = 0.0
    
    # Sample within the clipped span
    # Step size depends on resolution and span length
    step_size = calculate_step_size(t_far - t_near)
    
    t = t_near
    while t <= t_far:
        # Sample position
        pos = ray_origin + ray_direction * t
        
        # Check if position is within volume bounds (redundant if clipping is exact, but safe)
        if not volume.contains(pos):
            t += step_size
            continue
            
        # Sample density
        density = volume.sample_density(pos)
        
        # Accumulate density
        accumulated_density += density * step_size
        
        # Sample light only within the span
        # World fog shares volume's light only within this span
        light = volume.sample_light(pos)
        accumulated_light += light * density * step_size
        
        t += step_size

    # 3. Edge Case: Wide Edges
    # If edge is wider than volume, limit to middle
    if volume.is_wide_edge():
        accumulated_light *= 0.5  # Simplified representation of "end at middle"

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
- **Time Complexity**: Linear with respect to the number of sample points within the clipped span. Clipping reduces the number of samples compared to full-slice sampling.
- **Memory Complexity**: O(1) per ray, plus O(V) for volume storage, where V is the number of active volumes. 3D textures are kept in memory for all existing volumes [S1, unofficial].
- **Strengths**: Prevents artifacts from thin geometry and partial-volume fog. Correctly handles lighting interactions between volumes and world fog.
- **Limitations**: Requires precise clipping computation. Memory usage can be high if many volumes are kept in memory [S1, unofficial].
- **When to Use**: When rendering thin volumes, fog, or geometry where sampling artifacts are visible. When accurate lighting interaction between volumes and fog is required.

## Background
This method was developed as part of the DEengine project, specifically in pull request #44 by vurimad, merged on November 5, 2026 [S1, unofficial]. It addresses issues with fog volume rendering where thin walls were missed and lighting was incorrectly calculated across entire slices. The implementation uses `glm` for camera axes and maintains a heap of the nearest 64 volumes for efficient culling [S1, unofficial].

## Sources
[S1] render: froxel fog, phase C: fog volumes, https://github.com/vurimad/DEengine/pull/44, fetched 2026-11-05 (unofficial)

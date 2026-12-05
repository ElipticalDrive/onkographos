# Multi-Mode Rendering with Iso-surfaces and Meshes

Also called: Hybrid Ray Tracing for Iso-surfaces and Meshes, Surface-Volume Hybrid Rendering

## Overview
Multi-Mode Rendering with Iso-surfaces and Meshes is a rendering technique that combines hardware-accelerated ray-triangle intersection for surface geometry (meshes/iso-surfaces) with volume ray marching, using clipping planes to control the integration range [S1]. It supports volume data, implicit iso-surfaces, and triangle meshes, using separate BVHs and hardware-accelerated intersection tests [S1]. It is distinguished from its siblings by its specific two-stage surface hit detection (mesh BVH then iso-surface BVH) followed by volume integration, utilizing RTX hardware acceleration for the surface components [S1].

## How it works
The method operates in three distinct phases: surface intersection detection, ray shortening, and volume integration [S1]. It supports multiple data types: triangle meshes, implicit isosurfaces, and volumetric scalar fields [S1].

### Inputs and Outputs
*   **Inputs:**
    *   Camera ray $r(t) = o + t \cdot d$, where $o$ is the origin and $d$ is the direction [G].
    *   Triangle mesh geometry [S1].
    *   Implicit isosurface defined by a scalar field and an iso-value $v_{iso}$ [S1].
    *   Volumetric scalar field data [S1].
    *   Clipping plane parameters defining $t_{min}$ and $t_{max}$ [S1].
*   **Outputs:**
    *   Final pixel color $C_{final}$ and opacity $\alpha_{final}$ [G].

### Data Structures
The method maintains separate BVHs for different data types to optimize traversal [S1]:
1.  **Mesh BVH:** A bounding volume hierarchy containing triangle primitives, queried using hardware-accelerated ray-triangle intersection (e.g., RTX) [S1].
2.  **Iso-surface BVH:** A BVH representing the implicit isosurface, rebuilt whenever the iso-value $v_{iso}$ changes [S1].
3.  **Volume BVH:** A BVH representing the volumetric data (e.g., ExaBricks structure), used for ray marching and empty space skipping within the volume [S1].

### Algorithm Steps
The rendering process for a single pixel ray proceeds as follows [S1]:
1.  **Mesh Surface Intersection:** Trace the ray $r$ against the Mesh BVH using hardware-accelerated ray-triangle intersection [S1]. Let $t_{mesh}$ be the distance to the nearest intersection [G]. If no intersection is found, set $t_{mesh} = \infty$ [G].
2.  **Iso-surface Intersection:** Transform the ray into the volume space (if coordinate systems differ) [S1]. Trace the transformed ray against the Iso-surface BVH to find the nearest intersection with the implicit isosurface [S1]. Let $t_{iso}$ be the distance to this intersection [G]. If no intersection is found, set $t_{iso} = \infty$ [G].
3.  **Determine Surface Hit:** Calculate the nearest surface hit distance $t_{surface} = \min(t_{mesh}, t_{iso})$ [G]. If $t_{surface} = \infty$, the ray does not hit any surface geometry within the scene bounds [G].
4.  **Shorten Ray:** Determine the effective integration limit $t_{end}$ for the volume rendering [S1]. This is constrained by the clipping planes and the surface hit: $t_{end} = \min(t_{max}, t_{surface})$, where $t_{max}$ is the far clipping plane distance [S1]. The near clipping plane $t_{min}$ is also applied [S1]. The volume integration interval is $[t_{min}, t_{end}]$ [G].
5.  **Volume Integration:** Trace the shortened ray through the Volume BVH to integrate the volume up to $t_{end}$ [S1].
6.  **Surface Contribution:** If a surface was hit ($t_{surface} < t_{max}$), compute the surface color and normal at the hit point [S1]. For iso-surface hits, compute the gradient to derive the normal [S1]. Apply shading models and ambient occlusion if enabled [S1].
7.  **Final Compositing:** Blend the volume contribution and the surface contribution [G]. The volume is rendered up to $t_{surface}$, and the surface color is blended with the accumulated volume color at that depth [G].

### Parameters
*   **Iso-value ($v_{iso}$):** The scalar threshold for isosurface extraction [S1]. Changing this requires rebuilding the Iso-surface BVH [S1].
*   **Clipping Planes:** Defined by $t_{min}$ and $t_{max}$ intervals on the ray. Implemented by setting `ray.tmin` and `ray.tmax` [S1].
*   **Ambient Occlusion:** Supported for better depth cues, using two rays per pixel on surface and iso-surface geometry [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_multi_mode_ray(ray_origin, ray_direction, mesh_bvh, iso_surface_bvh, volume_bvh, 
                          iso_value, t_min, t_max, step_size, transfer_function, shading_model):
    """
    Renders a single ray using Multi-Mode Rendering with Iso-surfaces and Meshes.
    """
    # Step 1: Trace against Mesh BVH
    t_mesh = mesh_bvh.intersect(ray_origin, ray_direction)
    if t_mesh is None:
        t_mesh = float('inf')

    # Step 2: Trace against Iso-surface BVH
    # Transform ray to volume space if necessary [G]
    ray_vol_origin = ray_origin
    ray_vol_dir = ray_direction
    t_iso = iso_surface_bvh.intersect(ray_vol_origin, ray_vol_dir, iso_value)
    if t_iso is None:
        t_iso = float('inf')

    # Step 3: Determine nearest surface hit
    t_surface = min(t_mesh, t_iso)

    # Step 4: Shorten ray for volume integration
    t_end = min(t_max, t_surface)
    
    # Step 5: Volume Integration
    vol_color = [0.0, 0.0, 0.0]
    vol_alpha = 0.0
    t = t_min
    while t < t_end:
        pos = ray_origin + t * ray_direction
        val = volume_bvh.sample(pos)
        c, a = transfer_function(val)
        vol_color = vol_color + c * (1.0 - vol_alpha)
        vol_alpha = vol_alpha + a * (1.0 - vol_alpha)
        t += step_size

    # Step 6: Surface Contribution
    surface_color = [0.0, 0.0, 0.0]
    surface_alpha = 0.0
    
    if t_surface < t_max:
        if t_mesh <= t_iso:
            hit_point = ray_origin + t_mesh * ray_direction
            normal = mesh_bvh.get_normal(hit_point)
        else:
            hit_point = ray_origin + t_iso * ray_direction
            # Compute gradient for iso-surface normal [G]
            # Source prefers analytic gradients by default for continuity and speed
            normal = compute_gradient_normal(hit_point, volume_bvh)
        
        surface_color = shading_model(ray_origin, hit_point, normal, ray_direction)
        surface_alpha = 1.0

    # Step 7: Final Compositing
    final_alpha = vol_alpha + surface_alpha * (1.0 - vol_alpha)
    final_color = vol_color + surface_color * surface_alpha * (1.0 - vol_alpha)
    
    return final_color, final_alpha

def compute_gradient_normal(point, volume_bvh):
    """Compute surface normal via central differences [G]."""
    eps = 1e-4
    dx = volume_bvh.sample([point[0]+eps, point[1], point[2]]) - volume_bvh.sample([point[0]-eps, point[1], point[2]])
    dy = volume_bvh.sample([point[0], point[1]+eps, point[2]]) - volume_bvh.sample([point[0], point[1]-eps, point[2]])
    dz = volume_bvh.sample([point[0], point[1], point[2]+eps]) - volume_bvh.sample([point[0], point[1], point[2]-eps])
    return normalize([dx, dy, dz])

def normalize(v):
    """Standard vector normalization [G]."""
    length = (v[0]**2 + v[1]**2 + v[2]**2)**0.5
    if length == 0: return [0.0, 0.0, 0.0]
    return [v[0]/length, v[1]/length, v[2]/length]
```

### Edge Cases and Pitfalls
*   **Iso-surface BVH Rebuild:** The Iso-surface BVH must be rebuilt whenever the iso-value changes [S1].
*   **Coordinate Space Transformation:** Rays must be correctly transformed into volume space before querying the Iso-surface BVH [G].
*   **Precision:** Hardware-accelerated ray-triangle intersection is generally robust, but floating-point precision issues may arise at grazing angles or very small triangles [G].
*   **Ambient Occlusion:** Enabling ambient occlusion uses two additional rays per pixel for surface and iso-surface geometry [S1].

## Operating characteristics
*   **Time Complexity:** Dominated by BVH traversal and volume integration. Surface intersection is $O(\log N)$ for BVH traversal, where $N$ is the number of primitives. Volume integration is proportional to the number of samples within $[t_{min}, t_{end}]$ [S1].
*   **Memory Complexity:** Requires storing three BVHs (Mesh, Iso-surface, Volume). The Iso-surface BVH size depends on the complexity of the isosurface [S1].
*   **Performance:** Hardware-accelerated ray-triangle intersection (RTX) provides significant speedup for mesh rendering. Empty space skipping via BVHs reduces the number of volume samples [S1]. Iso-surfaces generally offer more potential for empty space skipping due to their sparsity compared to dense volume data [S1].
*   **Strengths:** Efficient handling of mixed geometry and volume data; high-quality surface rendering; flexible clipping [S1].
*   **Limitations:** Requires rebuilding Iso-surface BVH for iso-value changes; increased implementation complexity; potential for aliasing if surface and volume boundaries are not aligned [S1].

## Background
This method is part of the ExaBricks rendering framework, which focuses on ray tracing structured AMR (Adaptive Mesh Refinement) data [S1]. It was introduced to support realistic evaluation of data structures under conditions involving implicit isosurfaces and direct volume rendering [S1]. The approach leverages modern GPU hardware (RTX) for surface intersection, combining it with software-based volume ray marching [S1]. It is used in scientific visualization for large-scale datasets, such as those from the Exajet and LANL Impact simulations [S1].

## Sources
[S1] PDF Ray Tracing Structured AMR Data Using ExaBricks, https://www.sci.utah.edu/~wald/Publications/2020/exabrick/exabrick.pdf, fetched 2026-10-30

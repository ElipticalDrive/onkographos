# Multi-Mode Rendering with Iso-surfaces and Meshes

Also called: Hybrid Ray Tracing for Iso-surfaces and Meshes, Surface-Volume Hybrid Rendering

## Overview
Multi-Mode Rendering with Iso-surfaces and Meshes is a hybrid rendering technique that combines hardware-accelerated ray-triangle intersection for explicit surface geometry (meshes) and implicit iso-surfaces with volume ray marching for direct volume rendering [S1]. It solves the problem of efficiently rendering scenes containing both dense volumetric data and sharp surface boundaries by using surface geometry to define integration bounds for the volume data [S1]. Unlike pure volume rendering, it leverages empty space skipping via separate BVHs for iso-surfaces, and unlike pure mesh rendering, it preserves the internal structure of volumetric data up to the surface boundary [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Ray origin $o$, ray direction $d$, near clipping plane $t_{min}$, far clipping plane $t_{max\_clip}$, step size $s$, mesh BVH, iso-surface BVH, volume BVH, transfer function $TF$, and optional ambient occlusion parameters [G].
*   **Outputs:** Final color $C_{final}$ and final alpha $\alpha_{final}$ for each pixel [G].

**Data Structures:**
*   **Mesh BVH:** Bounding Volume Hierarchy for triangle meshes, optimized for hardware-accelerated ray-triangle intersection (e.g., RTX) [S1].
*   **Iso-surface BVH:** Bounding Volume Hierarchy for implicit iso-surfaces [S1].
*   **Volume BVH:** Bounding Volume Hierarchy for the volumetric scalar field data [S1].
*   **Clipping Planes:** Implemented by modifying the ray's $[t_{min}, t_{max}]$ interval [S1].

**Numbered Steps:**
1.  **Mesh Intersection:** Trace the ray against the mesh BVH using hardware-accelerated ray-triangle intersection to find the nearest intersection distance $t_{mesh}$ [S1].
2.  **Iso-surface Intersection:** Transform the ray into the volume coordinate space [S1]. Trace the transformed ray against the iso-surface BVH to find the nearest intersection distance $t_{iso}$ [S1].
3.  **Determine Surface Limit:** Calculate the nearest surface hit point $t_{surface} = \min(t_{mesh}, t_{iso})$ [S1].
4.  **Clip Ray:** Determine the integration end point $t_{end} = \min(t_{max\_clip}, t_{surface})$ [S1].
5.  **Volume Integration:** Trace the ray from $t_{min}$ to $t_{end}$ using volume ray marching through the volume BVH [S1]. Accumulate color and alpha using standard front-to-back compositing [G].
6.  **Surface Contribution:** If $t_{surface} < t_{max\_clip}$, compute the surface color and normal at $t_{surface}$ [G].
7.  **Final Compositing:** Blend the volume contribution and the surface contribution using standard front-to-back alpha compositing [G].

**Formulas:**
*   **Volume Integration:**
    $$ \alpha_{vol} = \sum_{i} \alpha_i \prod_{j=0}^{i-1} (1 - \alpha_j) $$
    $$ C_{vol} = \sum_{i} C_i \alpha_i \prod_{j=0}^{i-1} (1 - \alpha_j) $$
    Where $\alpha_i$ and $C_i$ are the opacity and color at sample $i$, derived from the transfer function $TF$ applied to the sampled scalar value [G].
*   **Final Color:**
    $$ C_{final} = C_{vol} + C_{surf} \cdot \alpha_{surf} \cdot (1 - \alpha_{vol}) $$
    $$ \alpha_{final} = \alpha_{vol} + \alpha_{surf} \cdot (1 - \alpha_{vol}) $$
    Where $C_{surf}$ and $\alpha_{surf}$ are the color and alpha of the surface hit [G].

**Parameters:**
*   **Step Size:** Not given in the sources [G].
*   **Ambient Occlusion:** Supported for better depth cues, using two rays per pixel on surface and iso-surface geometry [S1].
*   **Iso-value:** Determines the iso-surface geometry; requires BVH rebuild upon change [S1].

**Edge Cases and Pitfalls:**
*   **Iso-value Change:** The iso-surface BVH must be rebuilt when the iso-value changes, which can be computationally expensive [S1].
*   **Coordinate Transformation:** Rays must be correctly transformed into volume space before intersecting the iso-surface BVH [S1].
*   **Precision:** Hardware-accelerated intersection provides robustness, but precision issues may arise at grazing angles or near clipping planes [G].
*   **Degenerate Bounds:** If $t_{end} \le t_{min}$, the volume integration loop is skipped and only the surface contribution (if any) is returned [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_multi_mode_ray(ray_origin, ray_direction, t_min, t_max_clip, step_size, mesh_bvh, iso_surface_bvh, volume_bvh, transfer_function):
    # Normalize ray direction so step_size represents world distance [G]
    d_len = math.sqrt(ray_direction[0]**2 + ray_direction[1]**2 + ray_direction[2]**2)
    if d_len == 0:
        return [0.0, 0.0, 0.0], 0.0
    d = [ray_direction[i] / d_len for i in range(3)]
    o = ray_origin

    # Step 1: Mesh Intersection
    t_mesh = trace_bvh(mesh_bvh, o, d)
    if t_mesh is None:
        t_mesh = float('inf')

    # Step 2: Iso-surface Intersection
    # Transform ray to volume coordinate space [S1]
    o_vol, d_vol = transform_ray_to_volume_space(o, d)
    t_iso = trace_bvh(iso_surface_bvh, o_vol, d_vol)
    if t_iso is None:
        t_iso = float('inf')

    # Step 3: Determine Surface Limit
    t_surface = min(t_mesh, t_iso)

    # Step 4: Clip Ray
    t_end = min(t_max_clip, t_surface)
    if t_end < t_min:
        t_end = t_min

    # Handle degenerate bounds
    if t_end <= t_min:
        if t_surface < t_max_clip:
            hit_pos = [o[i] + t_surface * d[i] for i in range(3)]
            normal = compute_surface_normal(hit_pos, mesh_bvh, iso_surface_bvh, o_vol, d_vol)
            surf_color = apply_shading_model(hit_pos, normal, d)
            return surf_color, 1.0
        return [0.0, 0.0, 0.0], 0.0

    # Step 5: Volume Integration
    vol_color = [0.0, 0.0, 0.0]
    vol_alpha = 0.0
    transmittance = 1.0
    t = t_min
    while t < t_end:
        pos = [o[i] + t * d[i] for i in range(3)]
        density = sample_volume_field(volume_bvh, pos)
        alpha = 1.0 - math.exp(-density * step_size)
        weight = transmittance * alpha
        c, a = transfer_function(density)
        for i in range(3):
            vol_color[i] += weight * c[i]
        vol_alpha += weight
        transmittance *= (1.0 - alpha)
        t += step_size

    # Step 6: Surface Contribution
    surf_color = [0.0, 0.0, 0.0]
    surf_alpha = 0.0
    if t_surface < t_max_clip:
        hit_pos = [o[i] + t_surface * d[i] for i in range(3)]
        normal = compute_surface_normal(hit_pos, mesh_bvh, iso_surface_bvh, o_vol, d_vol)
        surf_color = apply_shading_model(hit_pos, normal, d)
        surf_alpha = 1.0

    # Step 7: Final Compositing
    final_alpha = vol_alpha + surf_alpha * (1.0 - vol_alpha)
    final_color = [0.0, 0.0, 0.0]
    for i in range(3):
        final_color[i] = vol_color[i] + surf_color[i] * surf_alpha * (1.0 - vol_alpha)
    return final_color, final_alpha

def trace_bvh(bvh, origin, direction):
    # Standard BVH traversal to find nearest positive t intersection [G]
    stack = [bvh.root]
    t_hit = float('inf')
    while stack:
        node = stack.pop()
        if not intersects_bounding_box(node.bbox, origin, direction):
            continue
        if node.is_leaf:
            for prim in node.primitives:
                t = intersect_primitive(prim, origin, direction)
                if t is not None and 0 < t < t_hit:
                    t_hit = t
        else:
            stack.extend(node.children)
    return t_hit if t_hit < float('inf') else None

def transform_ray_to_volume_space(origin, direction):
    # Apply inverse world-to-volume affine transformation [G]
    return origin, direction # Placeholder for actual matrix multiplication [G]

def sample_volume_field(volume_bvh, pos):
    # Query volume BVH to retrieve scalar value at position [G]
    return 0.0 # Standard volume lookup implementation [G]

def compute_surface_normal(hit_pos, mesh_bvh, iso_surface_bvh, o_vol, d_vol):
    # Compute geometric normal from mesh or gradient from iso-surface [G]
    return [0.0, 0.0, 1.0] # Standard normal computation [G]

def apply_shading_model(hit_pos, normal, direction):
    # Evaluate lighting model at hit point [G]
    return [0.0, 0.0, 0.0] # Standard shading evaluation [G]
```

## Operating characteristics
*   **Time Complexity:** Dominated by ray-triangle intersection for meshes and ray-marching for volume [S1]. Iso-surface BVH traversal provides empty space skipping due to sparsity [S1].
*   **Memory Complexity:** Requires maintaining separate BVHs for volume, iso-surfaces, and meshes [S1].
*   **Strengths:** Efficient rendering of hybrid scenes with sharp surfaces and volumetric data; hardware acceleration for meshes; empty space skipping for iso-surfaces [S1].
*   **Limitations:** Requires BVH rebuilds for iso-surface changes; complex implementation due to multiple data structures and coordinate transformations [S1].
*   **When to Use:** Scenes with both explicit surface geometry and volumetric data where surface details are critical [S1].

## Background
Multi-Mode Rendering with Iso-surfaces and Meshes is part of the ExaBricks rendering framework, which supports various rendering modes including implicit isosurfaces and direct volume rendering [S1]. The method was developed to evaluate the ExaBricks data structure under realistic conditions, leveraging hardware-accelerated ray-triangle intersection and separate BVHs for efficient rendering [S1]. It is used in scientific visualization for large-scale datasets, such as those from the Exajet and LANL Impact simulations [S1].

## Sources
[S1] Ray Tracing Structured AMR Data Using ExaBricks, https://www.sci.utah.edu/~wald/Publications/2020/exabrick/exabrick.pdf, fetched 2026-10-30

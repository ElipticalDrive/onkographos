# Hybrid Volume-Surface Rendering

Also called: Tri-MipRF Hybrid Rendering, Volume Rendering (MRIcro), Vosh rendering

## Overview
Hybrid Volume-Surface Rendering combines volume ray marching with surface rendering to achieve high-fidelity visualizations with improved performance [S1][S2, unofficial][S3]. It restricts volume integration to the region between the camera and the nearest surface intersection, then composites the surface contribution at that boundary [G]. It differs from [Multi-Mode Rendering with Iso-surfaces and Meshes](2165-multi-mode-rendering-with-iso-surfaces-and-meshes.md) by explicitly using the surface hit point to terminate volume accumulation and blend surface color, and from [Hybrid Isosurface/DVR Rendering](8367-hybrid-isosurface-dvr-rendering.md) by often employing rasterized proxy meshes or explicit surface models rather than just implicit isosurfaces for the termination boundary [S1, S3].

## How it works
The method integrates volume and surface data by using surface geometry to define the integration bounds for volume ray marching [S2, unofficial].

### Inputs and Outputs
*   **Inputs:**
    *   Ray origin $o$ and direction $d$.
    *   Volume data structure (e.g., voxel grid, neural field, or splat list) [S1][S2, unofficial][S3].
    *   Surface representation (e.g., triangle mesh, implicit surface, or proxy mesh) [S1][S2, unofficial][S3].
    *   Transfer function mapping scalar values to color and opacity [G].
    *   Shading model for the surface [G].
*   **Outputs:**
    *   Final pixel color $C_{final}$ and alpha $\alpha_{final}$ [G].

### Data Structures
*   **Volume Data:** Stored as a 3D grid or implicit function. Access is typically via trilinear interpolation or neural network query [S1][S2, unofficial].
*   **Surface Data:** Stored as a triangle mesh with a bounding volume hierarchy (BVH) for acceleration, or as an implicit function with a BVH [S1][S2, unofficial].
*   **Proxy Mesh:** In some implementations (e.g., Tri-MipRF), a decimated mesh derived from the volume's density field is used to approximate the surface for fast rasterization [S1].

### Steps
1.  **Surface Intersection:** Determine the distance $t_{surf}$ to the nearest surface intersection along the ray.
    *   If a proxy mesh is used, rasterize the mesh to find the hit point for the ray's central axis [S1].
    *   If an implicit surface or mesh is used, perform ray-triangle or ray-implicit intersection [G].
    *   If no surface is intersected within the view volume, $t_{surf} = \infty$ [G].
2.  **Integration Limit:** Calculate the end of the volume integration interval:
    $$ t_{end} = \min(t_{max\_clip}, t_{surf}) $$
    where $t_{max\_clip}$ is the far clipping plane [S3].
3.  **Volume Integration:** Perform front-to-back volume ray marching from $t_{min}$ to $t_{end}$ [S2, unofficial][S3].
    *   Sample the volume scalar field $s(t)$ at each step.
    *   Compute opacity $\alpha(t)$ and color $c(t)$ using the transfer function.
    *   Accumulate color $C_{vol}$ and alpha $\alpha_{vol}$:
        $$ \alpha_{vol} = \sum_i w_i, \quad C_{vol} = \sum_i w_i c_i $$
        where $w_i = \alpha_i \prod_{j < i} (1 - \alpha_j)$ is the weight of sample $i$ [G].
4.  **Surface Contribution:** Compute the surface color $C_{surf}$ and alpha $\alpha_{surf}$ at the intersection point [S2, unofficial][S3].
    *   For neural volume representations (e.g., Vosh), the surface color may be refined using a multi-layer perceptron (MLP) based on the accumulated volume features [S2, unofficial]:
        $$ C_{vosh} = C_{vosh,d} + \text{MLP}(C_{vosh,d}, F_{vosh}, d) $$
        where $C_{vosh,d}$ is the diffuse color and $F_{vosh}$ are view-dependent features [S2, unofficial].
    *   For standard meshes, apply a shading model (e.g., Phong, PBR) using the surface normal and lighting [G].
    *   The mesh weight $w_m$ is the remaining transmittance:
        $$ w_m = 1 - \sum_i w_i = 1 - \alpha_{vol} $$
        [S2, unofficial].
5.  **Final Compositing:** Blend the volume and surface contributions [S2, unofficial][S3]:
    $$ C_{final} = C_{vol} + w_m C_{surf} $$
    $$ \alpha_{final} = \alpha_{vol} + w_m \alpha_{surf} $$
    If the surface is opaque ($\alpha_{surf}=1$), this simplifies to standard alpha compositing where the surface color replaces the volume color behind it [S3].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_hybrid_ray(ray_origin, ray_direction, t_min, t_max_clip, step_size, 
                      volume_sampler, surface_bvh, surface_shading_model, transfer_function, volume_bounds=None):
    """
    Renders a single ray using hybrid volume-surface rendering.
    
    Args:
        ray_origin: (x, y, z) tuple
        ray_direction: (x, y, z) tuple (normalized)
        t_min: float, near clipping plane
        t_max_clip: float, far clipping plane
        step_size: float, distance between volume samples
        volume_sampler: callable, returns scalar density at (x, y, z)
        surface_bvh: callable, returns (t_hit, hit_point, normal) or None
        surface_shading_model: callable, returns (color, alpha) at hit_point
        transfer_function: callable, returns (color, alpha) from density
        volume_bounds: optional AABB (min, max) to skip empty space [G]
        
    Returns:
        (final_color, final_alpha)
    """
    # Step 1: Surface Intersection
    surface_hit = surface_bvh(ray_origin, ray_direction)
    
    if surface_hit is None:
        t_surface = float('inf')
    else:
        t_surface, hit_point, normal = surface_hit

    # Step 2: Integration Limit
    t_end = min(t_max_clip, t_surface)
    
    # Clamp t_min to 0.0 to prevent negative marching distances
    t_min = max(t_min, 0.0)
    
    # If no volume region exists, return transparent
    if t_end <= t_min:
        return [0.0, 0.0, 0.0], 0.0

    # Step 3: Volume Integration
    vol_color = [0.0, 0.0, 0.0]
    vol_alpha = 0.0
    transmittance = 1.0
    t = t_min
    
    while t < t_end:
        # Sample at step center for better accuracy [G]
        pos = (ray_origin[0] + (t + step_size / 2) * ray_direction[0],
               ray_origin[1] + (t + step_size / 2) * ray_direction[1],
               ray_origin[2] + (t + step_size / 2) * ray_direction[2])
        
        # Skip sampling outside volume bounds if provided [G]
        if volume_bounds is not None:
            if not (volume_bounds.min[0] <= pos[0] <= volume_bounds.max[0] and
                    volume_bounds.min[1] <= pos[1] <= volume_bounds.max[1] and
                    volume_bounds.min[2] <= pos[2] <= volume_bounds.max[2]):
                t += step_size
                continue
                
        density = volume_sampler(pos)
        c_vol, a_vol = transfer_function(density)
        
        # Compute opacity for this step
        alpha = 1.0 - math.exp(-density * step_size)
        weight = transmittance * alpha
        
        # Accumulate
        for i in range(3):
            vol_color[i] += weight * c_vol[i]
        vol_alpha += weight
        transmittance *= (1.0 - alpha)
        
        t += step_size

    # Step 4: Surface Contribution
    surf_color = [0.0, 0.0, 0.0]
    surf_alpha = 0.0
    
    if surface_hit is not None:
        hit_point, normal = surface_hit[1], surface_hit[2]
        surf_color, surf_alpha = surface_shading_model(hit_point, normal, ray_origin, ray_direction)

    # Step 5: Final Compositing
    # w_m is the remaining transmittance from volume
    w_m = 1.0 - vol_alpha
    
    final_alpha = vol_alpha + w_m * surf_alpha
    final_color = [0.0, 0.0, 0.0]
    for i in range(3):
        final_color[i] = vol_color[i] + w_m * surf_color[i]
        
    return final_color, final_alpha
```

### Parameters
*   **Step Size:** Controls volume sampling density. Smaller values increase accuracy but reduce performance [G].
*   **Air/Surface Threshold:** In MRIcro, the minimum brightness value counted as part of the volume [S4].
*   **Surface Depth:** In MRIcro, the number of voxels beneath the surface averaged to determine surface intensity [S4].
*   **Overlay ROI/Depth:** In MRIcro, the depth beneath the surface to search for overlays [S4].

### Edge Cases and Pitfalls
*   **Viewpoint Dependency:** In MRIcro, objects below the surface are mapped based on the viewer's line of sight, causing subcortical objects to appear to move when the viewpoint changes [S4]. This differs from methods using surface normals for projection (e.g., mri3dX) [S4].
*   **Precision:** Ray marching precision near the surface boundary can cause artifacts if $t_{end}$ is not aligned with the surface hit [G].
*   **Degenerate Input:** If the surface is not intersected, the method degrades to pure volume rendering [G].
*   **Empty Space:** Marching through empty volume regions wastes computation; bounding box checks or occupancy grids should be used to skip them [G].

## Subtopics

### [Hybrid Ray Tracing and Rasterization](21971-hybrid-ray-tracing-and-rasterization.md)
Hybrid Ray Tracing and Rasterization combines the accuracy of ray tracing with the performance of rasterization. It uses rasterization for the primary image pass and ray tracing to augment effects like reflections, shadows, and global illumination. In the context of volume-surface hybridization, this often involves rasterizing a proxy mesh to quickly determine surface bounds for ray marching.

## Operating characteristics
*   **Time Complexity:** Proportional to the number of volume samples before the surface hit plus the cost of surface intersection. By limiting volume samples to the region before the surface, performance is significantly improved compared to full volume rendering [S1].
*   **Memory Complexity:** Depends on the storage of the volume data and surface mesh [G].
*   **Performance:** Achieves real-time performance (>60 FPS) on consumer GPUs (e.g., Nvidia RTX 3060) when using proxy meshes and efficient sampling [S1].
*   **Strengths:** Combines the structural clarity of surface rendering with the internal detail of volume rendering; faster than pure volume rendering for opaque or semi-opaque surfaces [S1][S2, unofficial][S3].
*   **Limitations:** Viewpoint-dependent artifacts in some implementations (MRIcro); requires accurate surface representation [S4].
*   **When to Use:** When real-time performance is required for scenes where surface occlusion defines the outer boundary and internal density provides detail [S1, S4].
*   **When Not to Use:** When the volume data is the primary focus and surface occlusion is not critical, or when the surface geometry is unknown or highly complex [G].

## Background
*   **Origin:** The concept of combining volume and surface rendering has been explored in various forms, including early splatting techniques for semi-transparent objects [S5, unofficial] and modern neural radiance field variants [S1][S2, unofficial].
*   **Development:**
    *   MRIcro software popularized a specific hybrid approach for medical imaging, using orthographic projection and line-of-sight mapping [S4].
    *   Tri-MipRF introduced a proxy mesh-based hybrid strategy for real-time neural rendering [S1].
    *   Vosh (Voxel-Mesh Hybrid Representation) integrated voxel grids with optimized meshes for real-time view synthesis [S2, unofficial].
    *   Neural Volumes used hybrid rendering to avoid occluding high-fidelity mesh regions [S3].
*   **Usage:** Widely used in medical imaging (MRIcro) for visualizing lesions on brain surfaces [S4], and in real-time neural rendering (Tri-MipRF, Vosh) for view synthesis [S1][S2, unofficial].

## Sources
[S1] Tri-MipRF: Tri-Mip Representation for Efficient Anti-Aliasing Neural Radiance Fields, https://doi.org/10.1109/iccv51070.2023.01811, fetched 2026-10-26
[S2] Voxel-Mesh Hybrid Representation for Real-Time View Synthesis, https://doi.org/10.48550/arxiv.2403.06505, fetched 2026-10-26 (unofficial)
[S3] Neural Volumes: Learning Dynamic Renderable Volumes from Images, https://arxiv.org/abs/1906.07751, fetched 2026-10-26
[S4] Volume Rendering the Cortex - University of South Carolina, https://people.cas.sc.edu/rorden/mricro/render/index.html, fetched 2026-10-27
[S5] EWA Splatting - Computer Graphics Laboratory, https://cgl.ethz.ch/Downloads/Publications/Papers/2002/p_Zwi02b.pdf, fetched 2026-10-29 (unofficial)
[S6] A Hybrid Rendering Framework for the Real-time Manipulation of Volume and Surface Models, https://core.ac.uk/download/55863.pdf, fetched 2026-11-03 (unofficial)

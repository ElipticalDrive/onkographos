# Template-based Ray-Casting

Also called: Base Plane Ray Casting, VolumePro Rendering Pipeline Stages

## Overview
Template-based Ray-Casting is a direct volume rendering technique that eliminates ray-form variation and rounding errors by casting rays from a base plane (one of the six volume faces with the largest projection area, closer to the viewer) instead of the screen window, then mapping the projected image to the screen [S3, unofficial]. It solves the problem of inconsistent voxel access patterns and interpolation artifacts inherent in standard screen-space ray casting by ensuring all rays share the same geometric form relative to the voxel grid [S3, unofficial]. It is distinguished from its siblings by its specific hardware-friendly memory access pattern (slice-parallel) and its use of a pre-computed ray template, which sets it apart from [Wavelet-Assisted Volume Ray Casting](10893-wavelet-assisted-volume-ray-casting.md) (which uses hierarchical data structures) and [Accumulative Rendering](14504-accumulative-rendering.md) (which processes samples in screen order).

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D scalar volume dataset $V$, a camera view (position, orientation, field of view), and a target screen resolution.
*   **Output:** A 2D image $I$ on the screen window.

**Data Structures:**
1.  **Volume Data:** A 3D array of voxels.
2.  **Ray Template:** A fixed sequence of 3D integer vectors $(\Delta x, \Delta y, \Delta z)$ that defines the relative displacement between consecutive voxels along a ray. The standard template uses 26-connectivity (adjacent voxels joined by a vertex) [S3, unofficial].
3.  **Base Plane Image:** An intermediate 2D buffer storing the accumulated color and opacity values for the base plane.

**Numbered Steps:**
1.  **Select Base Plane:** Identify the volume face most parallel and nearest to the image plane as the base plane [S1, unofficial][S3, unofficial]. This is one of the six volume faces with the largest projection area on the screen and is closer to the viewer [S3, unofficial].
2.  **Generate Template:** Calculate the form of the rays once. Since rays from the base plane are parallel to the volume grid axes (or have a fixed skew), their relative voxel traversal pattern is identical for all pixels. Store this pattern in the Ray Template [S3, unofficial].
3.  **Cast Rays from Base Plane:** Emit a series of parallel rays from each pixel on the base plane into the volume, following the stored template [S3, unofficial].
4.  **Sample and Integrate:** For each ray, read and process voxels in planes (slices) parallel to the base plane. Access memory a scanline at a time in top-to-bottom order to ensure regular, object-order data access [S1, unofficial]. Perform tri-linear interpolation on the samples [S1, unofficial][S3, unofficial]. Accumulate the optical properties (color and opacity) using front-to-back compositing.
5.  **Warp to Screen:** Map the resulting base-plane image onto the final screen image plane using a warping transformation [S1, unofficial][S3, unofficial].

**Formulas:**
*   **Ray Origin on Base Plane:** For a pixel $(u, v)$ on the base plane, the ray origin $O_{base}$ is determined by the camera projection of the base plane coordinates.
*   **Voxel Access:** The $k$-th voxel sampled along a ray is accessed at index:
    $$ V_{idx} = V_{start} + \sum_{i=0}^{k-1} T_i $$
    where $T_i$ is the $i$-th vector from the Ray Template.
*   **Interpolation:** Tri-linear interpolation is used to sample the volume at non-integer coordinates [S1, unofficial].
*   **Compositing:** Standard front-to-back alpha compositing is applied to the interpolated samples.

**Parameters:**
*   **Ray Connectivity:** The 26-ray template is typically used, where adjacent voxels are joined by a vertex, containing fewer voxels than 6-ray and sampling voxel space uniformly [S3, unofficial].
*   **Pipeline Clock Speed:** In the VolumePro implementation, pipelines run at 125 MHz, accepting a new voxel every cycle [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **View-Dependent Artifacts:** Switching base planes can cause visible artifacts if sub-pixel ray starting locations are not supported. VolumePro prevents this by allowing rays to start at sub-pixel locations and performing tri-linear interpolation [S1, unofficial].
*   **Metric Incompatibility:** When combined with space-leaping (see Subtopics), the 26-connected ray template may be incompatible with distance transformation metrics (e.g., city-block or 3-4-5 chamfer), leading to over-jumping and missed objects [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def template_based_ray_casting(volume, camera, screen_res):
    # 1. Select Base Plane
    # Identify the volume face most parallel and nearest to the image plane.
    # Let this be the 'base_plane' coordinate system (e.g., XY plane of volume).
    base_plane = select_base_plane(volume, camera)
    
    # 2. Generate Template
    # Calculate the ray form once. Using 26-connectivity.
    # Template is a list of (dx, dy, dz) steps.
    template = generate_26_ray_template()
    
    # 3. Initialize Base Plane Image
    # Buffer to store accumulated color and opacity for the base plane.
    base_image = initialize_image(base_plane.width, base_plane.height)
    
    # 4. Cast Rays from Base Plane
    for u in range(base_plane.width):
        for v in range(base_plane.height):
            # Ray origin on base plane
            ray_origin = get_ray_origin(base_plane, u, v, camera)
            ray_direction = get_ray_direction(base_plane, camera)
            
            # Accumulate optical properties
            accumulated_color = (0.0, 0.0, 0.0)
            accumulated_opacity = 0.0
            
            # Current position in volume coordinates
            current_voxel = ray_origin_to_voxel(ray_origin)
            
            # Traverse using template
            for step in template:
                # Check if current voxel is within volume bounds
                if not is_inside_volume(current_voxel):
                    break
                
                # Sample volume at current voxel
                # Tri-linear interpolation is performed here [S1, unofficial]
                sample_color, sample_opacity = sample_volume(volume, current_voxel)
                
                # Front-to-back compositing
                # Note: In hardware implementations like VolumePro, this is pipelined
                alpha = sample_opacity * (1.0 - accumulated_opacity)
                accumulated_color += sample_color * alpha
                accumulated_opacity += alpha
                
                if accumulated_opacity >= 1.0:
                    break
                
                # Move to next voxel using template step
                current_voxel += step
            
            # Store result in base plane image
            base_image[u, v] = (accumulated_color, accumulated_opacity)
    
    # 5. Warp to Screen
    # Map the base-plane image to the screen window
    screen_image = warp_image(base_image, camera, screen_res)
    
    return screen_image
```

## Subtopics

### [Cube-4](14515-cube-4.md)
Cube-4 is a parallel, scalable hardware architecture for real-time volume rendering that implements a slice-parallel ray-casting algorithm. It solves the memory-processor bandwidth bottleneck by connecting each rendering pipeline directly to its dedicated voxel memory module using a skewed memory organization, allowing conflict-free parallel access to rows of voxels. Unlike previous Cube architectures that used complex global interconnects, Cube-4 relies only on local and fixed-bandwidth interconnections between neighboring pipelines, enabling easy scalability. It differs from Shear Warp techniques by computing Phong illumination and surface normals on-the-fly for every sample without pre-computation or additional data storage.

### Template-Leaping
Template-Leaping is a combined method using a template for ray form and a conversion table to handle metric incompatibility between the 26-connected ray template and the DT metric (city block or 3-4-5 chamfer) [S3, unofficial]. It accelerates rendering by jumping through the volume according to the Distance Transformation (DT) value at the current voxel [S3, unofficial].
*   **Definition:** A technique to skip empty space in volume rendering by combining ray templates with distance transformation metrics [S3, unofficial].
*   **Steps:**
    1.  Build a conversion table for the city-block metric by repeating each incremental template entry $N$ times, where $N$ is the sum of its $x, y, z$ increments [S3, unofficial].
    2.  Build a conversion table for the 3-4-5 chamfer metric by repeating each entry two additional times compared to the city-block construction [S3, unofficial].
    3.  Use the cumulative template, which contains the total number of increments in $x, y, z$ directions to reach the current voxel from the start [S3, unofficial].
    4.  During rendering, if the DT value at the current voxel is $D$, jump $D$ steps in the conversion table to find the next voxel to sample [S3, unofficial].
*   **Parameters:** The cumulative template is used for space-leaping [S3, unofficial].
*   **Layout:** Each template entry contains $xyz$ increments and a pointer to the first occurrence in the conversion table [S3, unofficial].
*   **Pitfall:** Metric Incompatibility. A 26-connected step may correspond to city-block distances of 1, 2, or 4, causing over-jumping and missed objects if not handled by the conversion table [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N \cdot L)$, where $N$ is the number of pixels and $L$ is the average ray length in voxels. The template approach reduces the overhead of ray generation and voxel addressing per pixel.
*   **Memory Complexity:** $O(V)$ for the volume data, plus $O(1)$ for the template and base plane image.
*   **Measured Performance:** In the VolumePro ASIC implementation, pipelines run at 125 MHz, accepting a new voxel every cycle [S1, unofficial]. The architecture allows each voxel to be read from volume memory exactly once per frame [S1, unofficial].
*   **Strengths:** Regular, object-order data access improves memory bandwidth utilization. Eliminates ray-form variation and rounding errors. Supports sub-pixel ray starting locations to prevent view-dependent artifacts [S1, unofficial].
*   **Limitations:** Requires warping step to map base plane to screen. View-dependent artifacts can occur if sub-pixel support is absent [S1, unofficial]. Metric incompatibility issues arise when combined with space-leaping [S3, unofficial].
*   **When to use:** Real-time volume rendering on hardware with limited memory bandwidth, such as the VolumePro ASIC.
*   **When not to use:** When high-quality supersampling is required without sub-pixel support, or when the volume orientation makes base plane selection inefficient.

## Background
Template-based Ray-Casting was introduced as an optimization for direct volume rendering, specifically implemented in the VolumePro chip by Real Time Visualizations [S2, unofficial]. It is based on the same basic technique as Shear Warp [S2, unofficial]. The method was developed to address the computational cost of ray casting by pre-computing ray forms and optimizing memory access patterns [S3, unofficial]. It is used in high-performance volume visualization systems, particularly those requiring real-time feedback [S1, unofficial].

## Sources
[S1] Volume Visualization and Volume Rendering Techniques, https://www.cs.unh.edu/~cs880/visualization/Meissner-VolRenderingEGTutorial-rdb.pdf, fetched 2026-10-27 (unofficial)
[S2] Volume Rendering concepts for 3D GEEKs., https://www.jch.com/jch/volurend.html, fetched 2026-10-27 (unofficial)
[S3] Simple visualization techniques for die casting part and die design. Final report, July 1, 1995--September 30, 1997, https://digital.library.unt.edu/ark:/67531/metadc690873/?q=voxelization triangle mesh, fetched 2026-10-28 (unofficial)

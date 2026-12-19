# Object-Order Ray-Casting

Also called: Data-parallel volume rendering, Object order algorithms, Upson's V-buffer, V-buffer

## Overview
Object-Order Ray-Casting is a volume rendering technique that combines the high-quality image generation of standard ray-casting (trilinear interpolation) with the memory efficiency of object-order traversal [S1]. It solves the cache-miss problem inherent in image-order ray-casting by transforming the volume data so that resampling locations coincide with integer grid points, allowing predictable memory access [S1, S5]. Unlike Shear-Warp, it avoids low sampling rates on the z-axis and artifacts at 45-degree viewing angles; unlike Splatting, it avoids the blurring of small details [S1].

## How it works
**Inputs and Outputs:**
- Input: A 3D scalar volume dataset $V$, a view direction, and an orthogonal projection matrix.
- Output: A 2D image frame buffer.

**Data Structures:**
- Volume Data: A 3D array of scalar values.
- Frame Buffer: Accumulates color and opacity for each pixel.

**Method Steps:**
1. **Transformation:** Decompose the transformation of the volume into a set of affine transforms requiring shear and scale operations along orthogonal axes [S5]. This aligns the volume slices with the view direction such that resample locations coincide with integer grid points [S5].
2. **Projection:** Project the volume cells (parallelepipeds) onto the image plane using orthogonal projection [S1].
3. **Traversal:** Iterate through the volume cells in object order (typically back-to-front or sorted by depth) [S1].
4. **Intersection:** For each cell, compute the intersection with rays passing through the projected cell area [S1].
5. **Sampling:** Load the values and gradients of the 8 vertices of the cell [S1]. Sample colors and opacities along the ray within the cell using trilinear interpolation [S1][S3, unofficial].
6. **Compositing:** Update the frame buffer for the affected pixels using the front-to-back accumulation model [S1][S2, unofficial].
7. **Termination:** The ray accumulation stops when exiting the volume or reaching an opacity of one [S2, unofficial].

**Optical Model and Formulas:**
The underlying optical model is Kajiya's low albedo form [S1]. The intensity $I_\lambda$ is the integral of the color contribution $C_\lambda(s)$ weighted by the extinction coefficient $\tau(s)$ and the accumulated opacity (occlusion) from the viewpoint to $s$:

$$I_\lambda = \int_0^t C_\lambda(s) \times \tau(s) \times \exp\left(-\int_0^s \tau(t) \, dt\right) ds \quad (1)$$

Where:
- $I_\lambda$: Amount of light of wavelength $\lambda$ reaching the viewpoint.
- $C_\lambda(s)$: Color contribution at location $s$.
- $\tau(s)$: Extinction coefficient at location $s$.
- $t$: Total length of the ray through the volume.

The integral is approximated using a Riemann sum with even sampling distance $\Delta s$ [S1]. The accumulated color $C_{i+1}$ and opacity $\alpha_{i+1}$ are updated recursively in front-to-back order using the sampled color $C_s$ and opacity $\alpha_s$ at step $i$ [S1]:

$$C_{i+1} = C_i + (1-\alpha_i) \alpha_s C_s \quad (2)$$
$$\alpha_{i+1} = \alpha_i + (1 - \alpha_i) \alpha_s \quad (3)$$

Where:
- $C_i, \alpha_i$: Accumulated color and opacity before step $i$.
- $C_s, \alpha_s$: Sampled color and opacity at the current step.

**Parameters:**
- Sampling distance $\Delta s$: Determines accuracy vs. speed. Large $\Delta s$ accelerates rendering but produces low-quality images [S1].
- Target Performance: Up to 10 fps on current workstations [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def object_order_ray_casting(volume, view_direction, frame_buffer):
    # 1. Transform volume to align with view direction
    # Decompose into shear/scale operations along orthogonal axes
    transformed_volume = transform_volume(volume, view_direction)
    
    # 2. Project cells and determine traversal order
    # Sort cells by depth relative to viewpoint
    cells = get_cells(transformed_volume)
    cells.sort_by_depth()
    
    for cell in cells:
        # 3. Load cell vertices
        vertices = get_cell_vertices(cell)
        
        # 4. Determine rays intersecting this cell
        # Project cell to image plane to find affected pixels
        affected_pixels = project_cell_to_pixels(cell, frame_buffer.width, frame_buffer.height)
        
        for pixel in affected_pixels:
            ray = get_ray_for_pixel(pixel, view_direction)
            
            # 5. Intersect ray with cell
            entry, exit = intersect_ray_cell(ray, cell)
            
            if entry is None:
                continue
                
            # 6. Sample along ray within cell
            # Use trilinear interpolation on vertex values
            num_samples = calculate_num_samples(entry, exit, delta_s)
            
            accumulated_color = frame_buffer[pixel].color
            accumulated_alpha = frame_buffer[pixel].alpha
            
            for i in range(num_samples):
                t = entry + i * delta_s
                sample_pos = ray.origin + t * ray.direction
                
                # Sample scalar value and derive color/opacity
                scalar_val = trilinear_interpolate(transformed_volume, sample_pos, vertices)
                color_s, alpha_s = classify(scalar_val)
                
                # Update accumulation (front-to-back)
                # C_{i+1} = C_i + (1 - alpha_i) * alpha_s * C_s
                # alpha_{i+1} = alpha_i + (1 - alpha_i) * alpha_s
                weight = (1 - accumulated_alpha) * alpha_s
                accumulated_color = accumulated_color + weight * color_s
                accumulated_alpha = accumulated_alpha + weight
                
                # Early termination if fully opaque
                if accumulated_alpha >= 1.0:
                    break
            
            # 7. Write to frame buffer
            frame_buffer[pixel].color = accumulated_color
            frame_buffer[pixel].alpha = accumulated_alpha
```

**Subtopics:**
- [Volume Ray Casting with Barycentric Interpolation and Phong Lighting](2419-volume-ray-casting-with-barycentric-interpolation-and-phong-.md): Adds shading to the object-order traversal.
- [Front-to-Back Rendering with Dynamic Screen](2637-front-to-back-rendering-with-dynamic-screen.md): Uses a dynamic screen to handle perspective.
- [Backward Mapping (Ray Tracing)](3009-backward-mapping-ray-tracing.md): Image-order approach, suffers from cache misses.
- [Hybrid Ray-Casting](3180-hybrid-ray-casting.md): Intermediate approach, warps an intermediate image.
- [Van Hook-Levoy Ray-Casting](3594-van-hook-levoy-ray-casting.md): Classic image-order ray casting.
- [Single-pass Raycasting](6121-single-pass-raycasting.md): Optimized for GPU single-pass execution.
- [RaycastBrightnessControl](6526-raycastbrightnesscontrol.md): Controls brightness in ray casting.

## Operating characteristics
- **Time Complexity:** Depends on the number of voxels and the sampling rate. The algorithm aims for interactive rates (up to 10 fps) [S1].
- **Memory Complexity:** Requires storage for the volume and frame buffer. Memory access is predictable, leading to efficient bandwidth utilization [S4].
- **Performance:** Demonstrated at approximately 3 fps for a $256^3$ bonsai dataset in a two-pass implementation [S1].
- **Strengths:** Combines speed of object-order methods (optimized volume run, easy space leaping) with quality of ray-casting (trilinear interpolation) [S1]. Avoids cache misses of image-order methods [S1]. Avoids blurring of Splatting [S1]. Avoids artifacts of Shear-Warp at 45-degree angles [S1].
- **Limitations:** Difficult to implement algorithmic optimizations like early-ray termination compared to image-order methods [S4]. Requires efficient hidden volume removal to compensate for the loss of early ray termination [S1]. Large sampling distances reduce quality [S1].

## Background
Originated from the need for interactive high-quality volume rendering [S1]. It builds on Upson's V-buffer technique [S2, unofficial]. The method was introduced to overcome the limitations of image-order ray-casting (slow due to cache misses) and object-order methods (low quality or inefficient hidden volume removal) [S1]. It is used in scientific visualization and medical imaging [S1].

## Sources
[S1] A new object-order ray-casting algorithm, https://doi.org/10.5555/602099.602130, fetched 2026-10-26
[S2] DTIC ADA258905: Methods for Viewing Radar Cross Section Data in Three Dimensions, https://archive.org/details/DTIC_ADA258905, fetched 2026-10-26 (unofficial)
[S3] volume rendering, https://grokipedia.com/page/Volume_rendering, fetched 2026-10-26 (unofficial)
[S4] Ray Casting Architectures for Volume Visualization, https://vcg.seas.harvard.edu/publications/19990101-ray-casting-architetures-for-volume-visualization/paper, fetched 2026-10-27
[S5] Three Architectures for Volume Rendering, https://vcg.seas.harvard.edu/publications/19950801-three-architectures-for-volume-rendering/paper, fetched 2026-10-29

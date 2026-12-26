# Hardware-Accelerated Axis-Aligned Splatting Framework

Also called: Axis-aligned volume splatting, Axis-aligned volume splatting framework

## Overview
The Hardware-Accelerated Axis-Aligned Splatting Framework is a rendering method for regular or rectilinear volume datasets that utilizes axis-aligned splatting with three distinct traversal orders [S1][S2, unofficial]. It solves the problem of efficiently rendering large volumetric data on hardware by decoupling the projection of voxels into slices from the final pixel accumulation [S1][S2, unofficial]. It sets itself apart from standard immediate-mode splatting by employing a retained-mode scheme with proxy geometry compression to avoid CPU-GPU memory bandwidth bottlenecks, and from pure ray casting by using object-order projection of textured quads [S1][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A regular or rectilinear 3D volume dataset [S1][S2, unofficial].
*   **Output:** A 2D image with final color and opacity values [S1][S2, unofficial].

**Data Structures:**
*   **Volume Data:** 3D grid of voxels [S1][S2, unofficial].
*   **Intermediate Buffer:** Framebuffer or texture storing the accumulated contributions of splats within a single slice [S1][S2, unofficial].
*   **Accumulation Buffer:** Framebuffer or texture storing the final composited result across all slices [S1][S2, unofficial].
*   **Proxy Geometry:** A textured quad representing the splat footprint of a single voxel [S1][S2, unofficial].

**Parameters:**
*   **Traversal Axis:** One of the three major axes (X, Y, or Z) [S1][S2, unofficial]. The axis is selected based on which is most parallel to the viewing direction [S1][S2, unofficial].
*   **Composition Order:** Back-to-front or front-to-back [S1][S2, unofficial].

**Steps:**
1.  **Axis Selection:** Determine the major axis (X, Y, or Z) that is most parallel to the current viewing direction [S1][S2, unofficial].
2.  **Slice Partitioning:** Partition the volume data into slices perpendicular to the selected major axis [S1][S2, unofficial].
3.  **Proxy Geometry Generation:** For each voxel, attach a textured quad (proxy geometry) representing its splat [S1]. The quad's geometry is calculated using an adaptive EWA scheme, which analyzes the resampling filter to determine the quad's shape and size [S1][S2, unofficial].
4.  **Stage 1 - Slice Splatting:** Select one slice perpendicular to the major axis [S1][S2, unofficial]. Project all voxels in this slice onto the screen [S2, unofficial]. Rasterize the proxy quads for these voxels [S1]. Add the contributions (color and opacity) of these splats into the **Intermediate Buffer** [S1][S2, unofficial].
5.  **Stage 2 - Slice Composition:** Perform back-to-front or front-to-back compositing of the slices [S2, unofficial]. Read the result from the **Intermediate Buffer** (for the current slice) and the **Accumulation Buffer** (for previous slices) [S1][S2, unofficial]. Composite these values using standard volume rendering compositing equations (e.g., $C_{out} = C_{in} + (1 - \alpha_{in}) C_{splat}$, $\alpha_{out} = \alpha_{in} + (1 - \alpha_{in}) \alpha_{splat}$) [G]. Write the result to the **Accumulation Buffer** [S1][S2, unofficial].
6.  **Iteration:** Repeat Steps 4 and 5 for all slices along the selected axis [S1][S2, unofficial].
7.  **Final Output:** The **Accumulation Buffer** contains the final rendered image [S1][S2, unofficial].

**Alternative Composition Method:**
*   **Splat-every-sample composition:** Composition is performed directly without using an intermediate buffer [S1][S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Viewing Direction Alignment:** The selection of the major axis must be robust [S1][S2, unofficial]. If the viewing direction is nearly parallel to two axes, the choice may affect performance or quality [S2, unofficial]. The sources note that for the nonsymmetric case, similar adaptive criteria can be derived [S2, unofficial].
*   **Memory Bandwidth:** Immediate mode algorithms suffer from memory bandwidth bottlenecks between CPU and GPU [S1]. The retained-mode scheme with proxy geometry compression is used to mitigate this [S1].
*   **Precision:** Standard floating-point precision is assumed for buffer operations. No specific precision requirements are given in the sources [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_volume(volume_data, view_direction, width, height):
    # Step 1: Select traversal axis (0=X, 1=Y, 2=Z) most parallel to view_direction
    axis = max(range(3), key=lambda i: abs(view_direction[i]))

    # Step 2: Determine slice traversal order (back-to-front or front-to-back)
    back_to_front = view_direction[axis] > 0
    slice_indices = range(volume_data.shape[axis])
    if not back_to_front:
        slice_indices = reversed(slice_indices)

    # Initialize accumulation buffer with zero color and alpha
    accumulation_buffer = [[(0.0, 0.0, 0.0, 0.0) for _ in range(height)] for _ in range(width)]

    # Process each slice
    for z in slice_indices:
        # Stage 1: Splat slice into intermediate buffer
        intermediate_buffer = [[(0.0, 0.0, 0.0, 0.0) for _ in range(height)] for _ in range(width)]

        # Extract current slice and iterate over voxels
        slice_data = volume_data.transpose(axis, 0, 1)[z]
        for y in range(slice_data.shape[0]):
            for x in range(slice_data.shape[1]):
                voxel = slice_data[y, x]
                # [G] Compute adaptive EWA quad vertices by projecting voxel footprint to screen space
                quad_vertices = compute_quad_geometry(voxel, view_direction)
                # [G] Rasterize quad, accumulating color and alpha into intermediate buffer
                rasterize_quad_to_buffer(quad_vertices, voxel.color, voxel.alpha, intermediate_buffer, width, height)

        # Stage 2: Compose slice into accumulation buffer
        for w in range(width):
            for h in range(height):
                c_acc, a_acc = accumulation_buffer[w][h]
                c_int, a_int = intermediate_buffer[w][h]
                # Standard front-to-back compositing [G]
                c_out = c_acc + (1.0 - a_acc) * c_int
                a_out = a_acc + (1.0 - a_acc) * a_int
                accumulation_buffer[w][h] = (c_out, a_out)

    return accumulation_buffer
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1][S2, unofficial].
*   **Memory Complexity:** Not given in the sources [S1][S2, unofficial].
*   **Measured Performance:** Not given in the sources [S1][S2, unofficial].
*   **Scaling:** Not given in the sources [S1][S2, unofficial].
*   **Strengths:**
    *   High image quality due to adaptive EWA filtering [S1][S2, unofficial].
    *   Better rendering performance than full EWA splatting [S1][S2, unofficial].
    *   Avoids memory bandwidth bottlenecks between CPU and GPU through retained-mode proxy geometry compression [S1][S2, unofficial].
*   **Limitations:**
    *   Requires regular or rectilinear volume datasets [S1][S2, unofficial].
    *   Two-stage composition (slice-by-slice) requires an intermediate buffer alongside the accumulation buffer [S1][S2, unofficial].
*   **When to use:** When rendering regular or rectilinear volumes on hardware-accelerated systems where memory bandwidth is a concern and high image quality is desired [S1][S2, unofficial].
*   **When not to use:** Not suitable for irregular or unstructured volume data [S1][S2, unofficial].

## Background
The framework is described in [S1][S2, unofficial]. It builds on an axis-aligned volume splatting scheme [30] and incorporates an adaptive EWA volume splatting approach [S1][S2, unofficial]. The framework was designed to address the limitations of immediate mode algorithms, specifically the memory bandwidth bottleneck between CPU and GPU [S1][S2, unofficial]. It is used for rendering regular or rectilinear volume datasets [S1][S2, unofficial].

## Sources
[S1] Hardware-Accelerated Adaptive EWA Volume Splatting, https://publications.ri.cmu.edu/storage/publications/pub_files/pub4/chen_wei_2004_1/chen_wei_2004_1.pdf, fetched 2026-10-27
[S2] Hardware-Accelerated Adaptive EWA Volume Splatting, https://studylib.net/doc/14460374/hardware-accelerated-adaptive-ewa-volume-splatting, fetched 2026-11-16 (unofficial)

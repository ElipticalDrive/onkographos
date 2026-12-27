# Multi-layer Volume Ray Casting

Also called: raycast1Layer, segment-by-segment ray casting

## Overview
Multi-layer Volume Ray Casting is a unified framework for GPU-based volume rendering that treats volume datasets, clipping geometry, embedded opaque/semi-transparent objects, editing masks, and non-empty-space boundaries as Volume-of-Interests (VOIs) [S1]. It solves the problem of correctly rendering nested, overlapping, and self-intersecting VOIs with distinct material properties by encoding their visibility into a pre-computed ray-layer buffer [S1]. Unlike single-layer ray casting, which cannot skip empty spaces between visible samples or handle embedded objects producing multiple layers, this method explicitly stores non-overlapping ray segments, allowing segment-by-segment rendering with material-specific transfer functions and shading [S1]. It sets itself apart from polygon-assisted ray casting by storing only the Z-coordinate of segment starts (reducing memory and ensuring bricking compatibility) and from multi-pass depth peeling ray casters by performing all ray casting in a single pass using the buffer [S1].

## How it works
**Inputs:**
*   Volume dataset (partitioned into bricks for bricking support) [S1].
*   Ray-layer buffer: A per-pixel array of ray segments [S1].
*   Transfer function texture: A stacked 2D texture where sampling coordinates are offset by `materialID` × `D`, where `D` is the size of a single transfer function [S1].
*   `renderMpr` flag: Boolean indicating whether Multi-Planar Reformation (MPR) layers should be rendered [S1].
*   VOI Priority Map: Implicitly encoded in the ray-layer buffer generation; higher priority VOIs overwrite lower priority ones [S1].

**Outputs:**
*   Final color and opacity for each pixel [S1].

**Data Structures:**
*   **Ray-layer Buffer:** Per-pixel array [S1]. Each entry represents a non-overlapping ray segment [S1]. Fields:
    *   `rayStart`: Starting Z-coordinate (depth) of the segment [S1].
    *   `materialID`: Integer identifier for the material/VOI associated with this segment [S1].
    *   (Note: The end coordinate `rayEnd` is derived or stored implicitly during the peeling/simplification phase, but the buffer primarily drives the iteration via `rayStart` and `materialID` [S1]).

**Numbered Steps:**
1.  **Ray-Layer Buffer Generation (Pre-processing):** Convert all VOI information (boundaries, clipping geometry, embedded objects) into a ray-layer buffer [S1]. Perform depth peeling on all VOI boundaries [S1]. Organize peeled fragments into layers based on material ID and priority [S1]. For each pixel, encode a set of non-overlapping ray segments, recording the starting Z-coordinate and material ID [S1]. This step shifts computational workload to layer sorting to keep the ray-casting loop simple [S1].
2.  **Multi-Layer Ray Casting Loop (Per Pixel):** Initialize accumulated opacity $\alpha_{acc} = 0$ and accumulated color $C_{acc} = (0,0,0,0)$ [G]. Fetch the current layer information from the ray-layer buffer for the current pixel [S1]. Let this be segment $S_i$ with start `rayStart`, end `rayEnd`, and material ID `materialID` [S1]. If the segment is invalid or empty, skip to the next segment [S1]. Call `raycast1Layer` with `rayStart`, `rayEnd`, and `materialID` [S1]. If `raycast1Layer` returns `true`, continue to the next segment in the buffer [S1]. If `raycast1Layer` returns `false`, terminate the ray for this pixel [S1].
3.  **`raycast1Layer` Function (Per Segment):** Check if `rayStart` is behind the far end of the current brick [S1]. If so, return `false` (terminate ray for current brick) [S1]. If `renderMpr` is set, render the MPR layer in the intersection of [`rayStart`, `rayEnd`] with the current brick before standard ray casting [S1]. Inspect accumulated opacity $\alpha_{acc}$ [S1]. Determine the number of samples $N$ for the segment based on desired resolution [G]. For $i = 0$ to $N-1$: Calculate sample position $t_i = rayStart + i \cdot \Delta t$, where $\Delta t = (rayEnd - rayStart) / N$ [G]. Sample volume data at $t_i$ to get scalar value $v$ and gradient $\nabla v$ [G]. Map $v$ to color $C$ and opacity $\alpha$ using the transfer function for `materialID` [S1]. The transfer function is fetched from the stacked texture at coordinate offset `materialID` × `D` [S1]. Apply shading using gradients estimated from the ray-layer buffer surfaces [S1]. Composite: $C_{acc} = C_{acc} + C \cdot \alpha \cdot (1 - \alpha_{acc})$, $\alpha_{acc} = \alpha_{acc} + \alpha \cdot (1 - \alpha_{acc})$ [G]. If $\alpha_{acc} \ge 1.0$, break loop [S1]. Check if `rayEnd` is behind the far end of the brick [S1]. If yes, return `false` (terminate ray for current brick); otherwise, return `true` to continue to the next ray segment [S1].

**Formulas:**
*   Transfer function coordinate offset: $coord = (t, \text{materialID} \times D)$, where $t$ is the sample position along the ray and $D$ is the size of a single transfer function [S1].
*   Front-to-back compositing: $C_{acc} = C_{acc} + C \cdot \alpha \cdot (1 - \alpha_{acc})$, $\alpha_{acc} = \alpha_{acc} + \alpha \cdot (1 - \alpha_{acc})$, where $C$ and $\alpha$ are the sampled color and opacity, and $C_{acc}$ and $\alpha_{acc}$ are the accumulated color and opacity [G].
*   Sample position: $t_i = \text{rayStart} + i \cdot \Delta t$, where $\Delta t = (\text{rayEnd} - \text{rayStart}) / N$ and $N$ is the sample count [G].

**Parameters:**
*   `materialID`: Integer assigned to each VOI to determine rendering order in overlapped regions [S1]. Higher priority overwrites lower priority [S1]. Identical priorities result in blending [S1].
*   `D`: Size of a single transfer function within the stacked texture [S1].
*   `renderMpr`: Flag for enabling MPR rendering within segments [S1].
*   VOI Priority: Integer priority number [S1]. Higher priority overwrites lower priority [S1]. Identical priorities result in blending [S1].
*   Default VOI: Implicit bounding box of the volume, lowest priority [S1].
*   Typical values: Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Empty Spaces:** Single-layer ray casting cannot skip empty spaces between the first and last visible samples [S1]. Multi-layer encoding solves this by explicitly storing non-overlapping segments [S1].
*   **Embedded Objects:** Single-layer representation cannot cope with embedded objects producing multiple layers [S1]. The ray-layer buffer handles this by storing multiple segments per pixel [S1].
*   **Bricking Compatibility:** Storing only the Z value (not full 3D texture coordinates) ensures sampling locations align across bricks, which is critical for bricking [S1].
*   **Priority Handling:** Multiple VOIs may share identical priorities; their contributions are blended [S1]. Higher priority overwrites lower priority [S1].
*   **Precision/Boundaries:** Returning `false` when `rayStart` or `rayEnd` is behind the far end of the brick correctly terminates the ray for the current brick without incorrectly discarding valid subsequent layers [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def multi_layer_ray_cast(ray_layer_buffer, volume_data, transfer_functions, renderMpr, brick_far_end, D):
    for pixel in ray_layer_buffer:
        alpha_acc = 0.0
        color_acc = (0.0, 0.0, 0.0, 0.0)
        for segment in pixel.segments:
            ray_start, ray_end, material_id = segment.start, segment.end, segment.material_id
            if not raycast1_layer(ray_start, ray_end, material_id, alpha_acc, color_acc, volume_data, transfer_functions, renderMpr, brick_far_end, D):
                break
        pixel.color = color_acc
        pixel.opacity = alpha_acc

def raycast1_layer(ray_start, ray_end, material_id, alpha_acc, color_acc, volume_data, transfer_functions, renderMpr, brick_far_end, D):
    if ray_start >= brick_far_end:
        return False
    if renderMpr:
        # [G] Render MPR layer in intersection of [ray_start, ray_end] with brick
        pass
    if alpha_acc >= 1.0:
        return False
    N = 100  # [G] Standard sample count for segment resolution
    dt = (ray_end - ray_start) / N
    for i in range(N):
        t = ray_start + i * dt
        v = volume_data.sample(t)  # [G] Trilinear interpolation
        # [S1] Transfer function offset: material_id * D
        coord = (t, material_id * D)
        C, alpha = sample_transfer_function(transfer_functions, coord)  # [G] Standard transfer function lookup
        # [G] Apply shading using gradients estimated from ray-layer buffer surfaces
        color_acc = color_acc + C * alpha * (1.0 - alpha_acc)
        alpha_acc = alpha_acc + alpha * (1.0 - alpha_acc)
        if alpha_acc >= 1.0:
            break
    if ray_end >= brick_far_end:
        return False
    return True

def sample_transfer_function(texture, coord):
    # [G] Standard 2D texture lookup with trilinear interpolation
    return texture[coord]
```

## Subtopics

### [Ray-Layer Buffer Generation via Depth Peeling](9474-ray-layer-buffer-generation-via-depth-peeling.md)
Generates the ray-layer buffer by depth-peeling VOI definitions and grouping fragments into ordered layers based on material ID and priority. Sets itself apart from standard GPU CSG by performing priority/ID logic inside a fragment program rather than hardware stencil buffers. Choose when dealing with complex, nested, self-intersecting VOIs.

### [Layer Separation Heuristic](11327-layer-separation-heuristic.md)
Separates volume layers for multi-frame rate rendering by identifying main visual effects along a ray. Sets itself apart from simple depth-based splitting by evaluating opacity and color impact metrics rather than fixed depth intervals. Choose when optimizing for frame rate with depth cue preservation.

## Operating characteristics
*   **Time Complexity:** The multi-pass depth peeling cost is nearly ignorable compared to the ray casting cost [S1]. The algorithm shifts computational workload to layer sorting to keep the ray-casting loop simple [S1].
*   **Memory Complexity:** Uses a ray-layer buffer per pixel [S1]. Storing only the Z value of the starting position reduces memory usage compared to storing full 3D texture coordinates [S1].
*   **Performance:** Using a single shared ray-layer buffer for the whole volume (with bricking) is more efficient and easier to debug than using a different buffer for each brick [S1].
*   **Strengths:** Handles empty-space skipping, volume clipping, embedding opaque/semi-transparent objects, and CSG operations in a unified framework [S1]. Supports multiple transfer functions in a single pass [S1]. GPU-efficient due to single-pass ray casting [S1].
*   **Limitations:** Requires pre-computation of the ray-layer buffer [S1]. Relies on depth peeling which can be complex for highly intersecting geometries (though cost is low relative to ray casting) [S1].
*   **When to Use:** Medical imaging and scientific visualization software for interactive volume editing, cutaway views, and prioritized overlay of geometric masks, MPRs, and embedded objects [S1].
*   **When Not to Use:** Simple volume rendering without complex VOI interactions or embedded objects, where single-layer ray casting suffices [S1].

## Background
Multi-layer Volume Ray Casting was presented by Wei Li from Siemens Corporate Research [S1]. It integrates various volume rendering enhancements into a unified framework, treating volume datasets and geometric objects as VOIs with priority numbers [S1]. The method addresses limitations in previous approaches such as polygon-assisted ray casting (which stores 3D coordinates) and multi-pass depth peeling ray casters (which require multiple rendering passes) [S1]. It is used in medical imaging and scientific visualization for interactive editing and complex overlay scenarios [S1].

## Sources
[S1] Multi-layer Volume Ray Casting on GPU, https://doi.org/10.2312/vg/vg10/005-012, fetched 2026-10-26

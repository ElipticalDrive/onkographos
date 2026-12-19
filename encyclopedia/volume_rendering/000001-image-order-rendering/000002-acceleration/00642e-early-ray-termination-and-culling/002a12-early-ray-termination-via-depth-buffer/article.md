# Early Ray Termination via Depth Buffer

Also called: Depth-based Early Termination, Early Ray Termination via Z-Buffer Masking, Early Z Test, Early z-buffer kill, Early z-culling, Rendering-Driven Occlusion Culling

## Overview
Early Ray Termination via Depth Buffer is an acceleration technique for volume rendering that skips fragment shader execution for rays that have already accumulated sufficient opacity to be considered visually saturated [S1, unofficial][S2][S3, unofficial]. It solves the problem of redundant computation in dense or semi-transparent volumes where front-to-back compositing would otherwise process many samples that contribute negligibly to the final color [S2]. Unlike sibling methods that may use precomputed opacity maps or inference, this method leverages the GPU's hardware depth buffer (Z-buffer) to perform occlusion culling directly during the rendering pipeline, effectively killing fragments before they incur the cost of texture sampling and shading [S1, S3, unofficial].

## How it works
The method relies on the front-to-back traversal order of volume rendering, which allows the accumulated opacity of a ray to be monitored and used to cull subsequent samples [S1, S3, unofficial].

### Inputs and Outputs
*   **Inputs:**
    *   Volume data (voxels).
    *   Transfer function mapping scalar values to color ($c$) and opacity ($\alpha$) [S1, unofficial].
    *   Current accumulated ray color ($C$) and opacity ($A$) [S1, unofficial].
    *   Depth buffer (Z-buffer) initialized with depth values representing the "saturated" threshold [S3, unofficial].
    *   Threshold parameter ($T$) for opacity saturation (typically $0.0 \le T \le 1.0$) [S3, unofficial].
*   **Outputs:**
    *   Final image with reduced fragment shader invocations [S1, S3, unofficial].
    *   Updated depth buffer reflecting the new saturation state of rays [S3, unofficial].

### Data Structures
*   **Depth Buffer:** A 2D array of depth values.
    *   Value `0.0` (near clipping plane) indicates a ray is terminated/saturated [S2].
    *   Value `1.0` (far clipping plane) indicates a ray is active and not yet saturated [S2].
    *   *Note:* Some implementations write the maximal depth of saturated rays to the buffer, relying on the depth test to fail for subsequent closer fragments [S1, unofficial]. Both achieve the same logical culling: preventing fragment generation for rays that are already "opaque enough" [S1, unofficial].

### Formulas
The standard front-to-back compositing equations are:
$$ C_{i+1} = (1 - A_i) \cdot \alpha_i \cdot c_i + C_i $$
$$ A_{i+1} = (1 - A_i) \cdot \alpha_i + A_i $$
Where:
*   $C_i, A_i$: Accumulated color and opacity at sample index $i$.
*   $c_i, \alpha_i$: Sample color and opacity from the transfer function.
*   $i$: Sample index along the ray.

A ray is considered saturated when $A_i \approx 1$ (or exceeds a threshold $T$) [S1, S3, unofficial].

### Parameters
*   **Saturation Threshold ($T$):** The opacity value at which a ray is considered fully opaque. Varies between $0.0$ and $1.0$ depending on rendering mode (e.g., isosurface vs. full volume) [S3, unofficial].
*   **Re-initialization Interval ($n$):** The frequency with which the depth buffer is updated. To balance the cost of the separate update pass against the benefit of early termination, the depth buffer is typically re-initialized only for every $n$-th volume slice. A typical value is $n = 10$ [S2].

### Steps
1.  **Front-to-Back Traversal:** Reconstruct the volume slice stack in front-to-back order [S1, S3, unofficial].
2.  **Depth Buffer Initialization (Optional/Periodic):** If the current slice index is a multiple of $n$ (or at the start of the frame), perform a separate rendering pass to update the depth buffer [S2][S3, unofficial]. In this pass, examine the opacity of fragments from the previous slice/compositing step [S3, unofficial]. If a fragment's opacity exceeds the threshold $T$, mark it as terminated [S3, unofficial]. Write `0.0` (near plane) to the depth buffer for terminated rays, or write the maximal depth for saturated rays, depending on the depth test configuration [S1, unofficial][S2]. Write `1.0` (far plane) for all other active rays [S2].
3.  **Volume Slicing and Rendering:** For the current slice, rasterize the volume geometry (e.g., bricks or slices) [S1, unofficial]. The hardware depth test prevents fragment shader execution for rays that are already saturated [S1, S3, unofficial].
4.  **Compositing:** Execute the fragment shader for surviving fragments to compute color and opacity [S1, unofficial]. Composite the result into the frame buffer using the front-to-back equations [S1, unofficial].
5.  **Repeat:** Proceed to the next slice in the front-to-back order [S3, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def early_ray_termination_via_depth_buffer(volume_slices, threshold, n):
    """
    volume_slices: list of slice data, ordered front-to-back [S1, S3, unofficial]
    threshold: opacity threshold T [S3, unofficial]
    n: re-initialization interval [S2]
    """
    width = volume_slices[0].width
    height = volume_slices[0].height
    
    # Initialize depth buffer with far plane value (1.0) for active rays [S2]
    depth_buffer = [[1.0] * width for _ in range(height)]
    previous_opacity_buffer = [[0.0] * width for _ in range(height)]
    
    for slice_index, slice_data in enumerate(volume_slices):
        # Step 2: Periodic Depth Buffer Update
        if slice_index % n == 0:
            for y in range(height):
                for x in range(width):
                    opacity = previous_opacity_buffer[y][x]
                    if opacity > threshold:
                        # Mark as terminated: write near plane (0.0) [S2]
                        depth_buffer[y][x] = 0.0
                    else:
                        # Mark as active: write far plane (1.0) [S2]
                        depth_buffer[y][x] = 1.0
        
        # Step 3: Volume Slicing and Rendering
        # Rasterize the current volume slice/brick [S1, unofficial]
        # The hardware depth test prevents fragment shader execution for terminated rays [S1, S3, unofficial]
        current_color_buffer = []
        current_opacity_buffer = []
        
        for y in range(height):
            row_color = []
            row_opacity = []
            for x in range(width):
                if depth_buffer[y][x] == 0.0:
                    # Ray is terminated, skip fragment shader [S1, unofficial]
                    row_color.append(0.0)
                    row_opacity.append(0.0)
                else:
                    # Execute fragment shader for surviving fragments [S1, unofficial]
                    sample_color, sample_opacity = sample_volume(slice_data, x, y)
                    acc_color = current_color_buffer[y][x] if y < len(current_color_buffer) and x < len(current_color_buffer[y]) else 0.0
                    acc_opacity = current_opacity_buffer[y][x] if y < len(current_opacity_buffer) and x < len(current_opacity_buffer[y]) else 0.0
                    
                    # Front-to-back compositing [S1, unofficial]
                    new_color = (1.0 - acc_opacity) * sample_opacity * sample_color + acc_color
                    new_opacity = (1.0 - acc_opacity) * sample_opacity + acc_opacity
                    
                    row_color.append(new_color)
                    row_opacity.append(new_opacity)
            current_color_buffer.append(row_color)
            current_opacity_buffer.append(row_opacity)
            
        # Step 4: Composite and Update State
        previous_opacity_buffer = current_opacity_buffer
        
    return current_color_buffer

def sample_volume(slice_data, x, y):
    """Standard volume sampling to retrieve color and opacity at pixel (x,y) [G]."""
    return 0.5, 0.3
```

### Edge Cases and Pitfalls
*   **Overhead:** Early ray termination is performed only once per brick (or slice), not per octree node or sample. Performing the test more frequently (e.g., per sample) incurs overhead from changing fragment shaders and performing tests that annihilates the benefits [S1, unofficial].
*   **Cost of Update Pass:** The separate pass for initializing/updating the depth buffer consumes rendering time. If the volume is sparse or has low opacity, the cost of the update pass may outweigh the savings from early termination [S2][S3, unofficial].
*   **Fragment Shader Complexity:** The benefit of early z-culling depends on the computational cost of the fragment shader. If the fragment shader is very simple, the overhead of the depth test and update pass may not be justified [S3, unofficial].

## Subtopics

### [Depth Prepass with Equal-Depth Shading](15884-depth-prepass-with-equal-depth-shading.md)
Optimizes rendering of overlapping opaque spheres by ensuring shading and ray tracing execute only for the nearest sphere per pixel, bypassing the loss of GPU hidden-surface removal caused by discard-based impostors. It differs from standard depth testing by using a dedicated depth prepass followed by a shading pass with `depth_compare: Equal`, which restores per-pixel culling on architectures where fragment discard disables hardware optimizations.

## Operating characteristics
*   **Time Complexity:** Reduces the number of fragment shader invocations proportional to the number of saturated rays [S3, unofficial]. The cost is dominated by the volume traversal and the periodic depth buffer update pass [S2].
*   **Memory Complexity:** Requires an additional depth buffer and potentially an opacity buffer for the update pass [S3, unofficial].
*   **Performance:** Effective for dense volumes or isosurface rendering where rays terminate early [S3, unofficial]. Speed-ups are significant when the fragment shader is computationally expensive [S3, unofficial].
*   **Strengths:** Leverages existing GPU hardware (depth buffer) for culling, minimizing software overhead [S1, unofficial]. Simple to implement on modern graphics APIs.
*   **Limitations:** Requires front-to-back rendering order [S1, unofficial]. The periodic update pass introduces latency and may not be suitable for highly dynamic scenes where every sample matters [S2]. Not effective for very sparse volumes or simple fragment shaders [S3, unofficial].
*   **When to Use:** Dense volume rendering, isosurface rendering, complex fragment shaders [S3, unofficial].
*   **When Not to Use:** Sparse volumes, simple fragment shaders, real-time applications with strict latency constraints where the update pass overhead is prohibitive [S2].

## Background
The technique was introduced in the context of GPU-accelerated volume rendering to address the bottleneck of fragment shader execution [S1, unofficial][S2][S3, unofficial]. It builds on the principle that rays accumulating high opacity do not contribute significantly to the final image and can be safely discarded [S2]. The method was popularized in works such as "Optimizing GPU Volume Rendering" by Danny Ruijters [S1, unofficial] and "Real-Time Advection and Volumetric Illumination for the Visualization of 3D Unsteady Flow" by Weiskopf et al. [S2]. It is a form of rendering-driven occlusion culling [S3, unofficial].

## Sources
[S1] PDF Optimizing GPU Volume Rendering - Danny Ruijters, https://dannyruijters.nl/docs/OptimizingGPUVolumeRendering_final.pdf, fetched 2026-10-26 (unofficial)
[S2] Real-Time Advection and Volumetric Illumination for the Visualization of 3D Unsteady Flow, https://doi.org/10.2312/vissym/eurovis05/013-020, fetched 2026-10-30
[S3] GPU-Accelerated D2VR, https://doi.org/10.2312/vg/vg06/023-030, fetched 2026-10-26 (unofficial)

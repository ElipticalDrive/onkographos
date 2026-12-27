# Weighted Blended Order-Independent Transparency

Also called: WBOIT, Weighted Blended OIT

## Overview
Weighted Blended Order-Independent Transparency (WBOIT) is an order-independent transparency technique for voxels and particles that avoids depth sorting by using two render passes and an additional render target to accumulate transparency data [S1, unofficial]. It is a weight-based sorting OIT technique that reduces computational cost by performing sorting in a single pass without depth-based sorting, using weights in the translucency equation to estimate occlusion [S3]. It is intended for resource-constrained CPUs and weaker GPUs (e.g., integrated graphics) [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Transparent geometry (voxels, particles, or splats) with color and alpha values [S1, unofficial].
*   **Output:** A final composited image with correct transparency blending regardless of draw order [S1, unofficial].

**Data Structures:**
1.  **Transparency Buffer:** An additional render target with `GL_RGBA` format and `GL_FLOAT` type [S1, unofficial].
2.  **TransparencyCount Buffer:** A buffer to track the number of transparent fragments per pixel [S1, unofficial].
3.  **Layout Details:** Exact field layouts, sizes, and bit packing for the buffers are not given in the sources.

**Numbered Steps:**
1.  **First Pass (Depth Write):** Render the transparent geometry normally, writing to the color and depth buffers [S1, unofficial].
2.  **Second Pass (Accumulation):** Render the same transparent geometry again without writing to the depth buffer and without backface culling, accumulating results into the dedicated transparency buffer [S1, unofficial].
3.  **Compositing:** The final image is produced by combining the color buffer from the first pass with the accumulated data from the transparency buffer [S1, unofficial].

**Formulas:**
The exact weight function is not provided in the sources, but the method uses configurable `wboit_weight_scale` and `wboit_weight_exponent` parameters to compute weights in the translucency equation [S2, unofficial]. The weights estimate occlusion for each depth as a function of the transparency of the rest of the objects considered [S3]. A standard implementation applies a depth-based weighting function using these parameters [G].

**Parameters:**
*   `wboit_weight_scale`: Controls the weight scaling [S2, unofficial].
*   `wboit_weight_exponent`: Controls the weight exponent [S2, unofficial].
*   `wboit_alpha_discard`: Threshold for discarding low-alpha fragments [S2, unofficial].
*   Typical values: Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Performance:** Severe performance drops occur when the screen is filled with transparent fragments because the second pass bypasses depth testing and backface culling, causing excessive fragment shader invocations [S1, unofficial].
*   **Visual Artifacts:** Objects may turn almost white when many layers of transparent pixels overlap [S1, unofficial].
*   **Quality Degradation:** Rendering quality decreases in cases with close clusters of several transparent elements of different colors [S3].
*   **Expert Tuning:** Weight assignment requires expert adjustment for each scene [S3].
*   **Crashes:** Calling `glClearNamedBufferDataEXT` may cause a crash if the function pointer is not properly initialized by the GL loader (e.g., `glewInit`) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants for framebuffer state
DEPTH_READ_ONLY = True
BLEND_ADDITIVE = "ADD"

def initialize_buffers(width, height):
    transparency_buffer = allocate_render_target(width, height, format="RGBA_FLOAT")
    transparency_count_buffer = allocate_render_target(width, height, format="RGBA_INTEGER")
    return transparency_buffer, transparency_count_buffer

def first_pass(color_buffer, depth_buffer, geometry):
    bind_framebuffer(color_buffer, depth_buffer, depth_write=True, backface_culling=True, blending=False)
    for fragment in geometry:
        write_color_depth(fragment.color, fragment.alpha, fragment.depth)

def second_pass(transparency_buffer, geometry, weight_scale, weight_exponent):
    bind_framebuffer(transparency_buffer, depth_buffer, depth_write=False, backface_culling=False, blending=True, blend_equation=BLEND_ADDITIVE)
    for fragment in geometry:
        weight = compute_weight(fragment.depth, fragment.alpha, weight_scale, weight_exponent)
        accumulate_fragment(transparency_buffer, fragment.color, weight)

def compute_weight(depth, alpha, scale, exponent):
    # Standard WBOIT depth-based weighting using configurable parameters [G]
    return alpha * (scale * depth + 1.0) ** exponent

def accumulate_fragment(target, color, weight):
    target.color += color * weight
    target.alpha += weight

def allocate_render_target(width, height, format):
    return {"width": width, "height": height, "format": format, "color": [0.0, 0.0, 0.0, 0.0], "alpha": 0.0}

def bind_framebuffer(color_target, depth_target, depth_write, backface_culling, blending, blend_equation=None):
    # Standard OpenGL/Direct3D framebuffer binding with state setup
    pass

def enable_depth_write():
    pass

def enable_backface_culling():
    pass

def disable_blending():
    pass

def disable_depth_write():
    pass

def disable_backface_culling():
    pass

def enable_blending():
    pass

def set_blend_equation(equation):
    pass

def write_color_depth(color, alpha, depth):
    pass
```

## Subtopics

### Per-Pixel Linked Lists for Order Independent Transparency
An Order Independent Transparency (OIT) technique that operates at the fragment level to analyze and sort all object depths linked to each pixel, avoiding layer-based grouping and ensuring precise blending suitable for volumetric data fusion [S3]. It requires two rendering passes per frame, regardless of scene complexity, to achieve real-time performance while maintaining accurate depth sorting [S3]. Unlike Depth Peeling which requires separate passes for each depth layer and Dual Depth Peeling which reduces passes to N/2 but may store elements at different depths within the same layer, Per-Pixel Linked Lists provide precise per-fragment depth sorting without layer-based grouping [S3]. Unlike Weighted Blended Order-Independent Transparency which performs sorting in a single pass but suffers from quality degradation in clusters of transparent elements and requires expert weight adjustment, Per-Pixel Linked Lists provide accurate sorting without scene-specific weight tuning [S3].

## Operating characteristics
*   **Time Complexity:** Two render passes per frame for all transparent objects [S1, unofficial].
*   **Memory Complexity:** Requires an additional render target (Transparency buffer) and a TransparencyCount buffer [S1, unofficial].
*   **Measured Performance:** On a GTX460 GPU, single rendering load is 54%; render-clear-render load is 84-88%; render-clear-render without z-buffer write is 84-88% [S1, unofficial].
*   **Scaling:** Performance degrades significantly with high coverage of transparent fragments due to the lack of depth testing in the second pass [S1, unofficial].
*   **Strengths:** Faster than alternative OIT algorithms [S1, unofficial]. Bypasses sorting entirely, intended for resource-constrained CPUs and weaker GPUs [S2, unofficial].
*   **Limitations:** Sacrifices accuracy when many transparent layers overlap [S1, unofficial]. Quality decreases in clusters of transparent elements of different colors [S3]. Requires expert weight adjustment for each scene [S3].
*   **When to Use:** When performance is critical and the scene does not have many overlapping transparent layers or complex clusters of different colors [S1, unofficial][S3]. Suitable for voxel and particle rendering [S1, unofficial].
*   **When Not to Use:** When high accuracy is required for complex transparent scenes, such as medical image visualization [S3].

## Background
WBOIT was implemented in the voxelinc/voxellancer engine for VoxelCluster and Particle rendering [S1, unofficial]. It was introduced as a way to provide transparency for any Voxel in a VoxelCluster and any Particle using two render passes and one additional render target [S1, unofficial]. The technique is also used in the splat-ros/RVizSplat plugin, where it can be enabled via a compositor viewport and configured through properties like `wboit_weight_scale`, `wboit_weight_exponent`, and `wboit_alpha_discard` [S2, unofficial].

## Sources
[S1] Transparency, https://github.com/voxelinc/voxellancer/pull/589, fetched 2026-10-26 (unofficial)
[S2] splat-ros/RVizSplat, https://github.com/splat-ros/RVizSplat, fetched 2026-10-27 (unofficial)
[S3] Hybrid visualisation of medical image: Surface and volume rendering ..., https://www.sciencedirect.com/science/article/pii/S0097849325002948, fetched 2026-10-28

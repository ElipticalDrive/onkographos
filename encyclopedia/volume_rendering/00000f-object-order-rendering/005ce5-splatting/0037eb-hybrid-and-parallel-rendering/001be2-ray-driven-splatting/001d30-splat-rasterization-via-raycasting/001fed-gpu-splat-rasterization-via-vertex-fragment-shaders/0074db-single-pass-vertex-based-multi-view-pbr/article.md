# Single-pass vertex-based multi-view PBR

Also called: GPU VS

## Overview
A single-pass implementation that calculates parametric coordinates for all target views in the vertex shader and performs a simple test in the fragment shader to achieve ray-splat intersection [S1]. It generates multiple spatial views (e.g., eight views for auto-stereoscopic displays) in a single geometry pass, avoiding the overhead of multiple render-to-texture cycles [S1]. It differs from the fragment-based approach [GPU Splat Rasterization via Vertex/Fragment Shaders](2152-gpu-splat-rasterization-via-vertex-fragment-shaders.md) by shifting the ray-splat intersection calculation to the vertex stage, resulting in a conceptually elegant but performance-limited implementation due to hardware architecture constraints [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of points and $V$ target views (typically $V=8$ for auto-stereoscopic displays) [S1].
*   **Output:** A composite spatial image rendered in a single pass [S1].
**Data Structures:** Not given in the sources [S1].
**Steps:**
1.  **Vertex Shader Execution:** For each point primitive, iterate through all $V$ views [S1]. Transform the point center and calculate the parametric coordinates for each view [S1]. Store the results in varyings accessible to the fragment shader [S1].
2.  **Rasterization:** The point is rasterized as a primitive covering the screen area [G].
3.  **Fragment Shader Execution:** For each fragment, receive the interpolated parametric coordinates from the vertex shader [S1]. Perform a simple test to determine which view's contribution is valid for the current pixel [S1]. Retrieve the pre-computed parametric coordinate for the specific view and apply the ray-splat intersection test [S1]. Accumulate color based on the splat kernel [G].
**Formulas:** Not given in the sources [S1].
**Parameters:**
*   $V$: Number of views. Typically 8 for auto-stereoscopic displays [S1].
**Edge Cases and Pitfalls:**
*   **Hardware Limitations:** The method relies on handling large uniform arrays or branching [S1]. On hardware with limited vertex shader resources or no dynamic indexing, performance degrades significantly [S1].
*   **Array Indexing:** Variable array indices are not supported on older shader models (e.g., GeForce 7800GTX), requiring compile-time resolution and extensive branching logic [S1].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Vertex Shader
def main_vertex(point_pos, point_radius, view_mats, num_views):
    view_params = []
    for v in range(num_views):
        view_pos = mat_mul(view_mats[v], point_pos)
        # Compute parametric coordinates for ray-splat intersection
        # Not given in the sources.
        param = [0.0, 0.0, 0.0, 0.0]
        view_params.append(param)
    return view_params

# Fragment Shader
def main_fragment(view_params, frag_coord):
    # Determine which view corresponds to this fragment
    # Not given in the sources.
    active_v = 0
    param = view_params[active_v]
    # Simple test to achieve ray-splat intersection
    # Not given in the sources.
    if True:
        # Accumulate color based on splat kernel
        # Not given in the sources.
        return [0.0, 0.0, 0.0, 1.0]
    return None
```

## Subtopics

### [Multi-view Point Splatting with 1+1 Pass PBR](23120-multi-view-point-splatting-with-1-1-pass-pbr.md)
Extends this method to support auto-stereoscopic displays by grouping points via graph coloring to reduce overdraw and using enlarged image-aligned quads. It differs by requiring a second pass for compositing according to a wavelength-selective filter mask, whereas this method attempts to do it in a single pass.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Performance:** The method is always at least twice as fast as the standard multi-pass approach, but performs worse than the fragment-based approach [S1]. On GeForce 7800GTX hardware, fragment processing is optimized (24 fragment shaders vs 8 vertex shaders), meaning at least three times more fragments than vertices can be processed simultaneously [S1].
*   **Strengths:** Conceptually elegant; reduces rendering to a single pass [S1].
*   **Limitations:** Poor performance on hardware favoring fragment processing or lacking dynamic array indexing, due to compile-time resolution requirements and extensive branching [S1].
*   **When not to use:** When performance is critical and the hardware favors fragment processing or lacks variable array index support [S1].

## Background
Originated in the context of multi-view point-based rendering for auto-stereoscopic displays [S1]. It was proposed as an alternative to multi-pass rendering and fragment-based single-pass approaches, and evaluated on hardware such as the GeForce 7800GTX [S1].

## Sources
[S1] Multi-view point splatting, https://doi.org/10.1145/1174429.1174479, fetched 2026-11-03

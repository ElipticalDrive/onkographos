# Multi-Texture Interpolation

Also called: 2D Multi-Texture Trilinear Interpolation, Multi-Texture Blending, Multi-Texture Trilinear Interpolation, Multi-texturing for Tri-linear Interpolation, Trilinear Interpolation via Register Combiners

## Overview
Multi-Texture Interpolation is a hardware-accelerated technique that enables real trilinear interpolation for 2D texture-based volume rendering by computing intermediate slices on the fly using multi-texture hardware combiners [S6]. It solves the visual artifacts caused by the fixed number of object-aligned slices and the resulting undersampling at off-angles by blending two adjacent 2D texture slices [S2, unofficial][S3, unofficial][S6]. It builds on [2D Texture-Based Volume Rendering](916-2d-texture-based-volume-rendering.md) by adding a third interpolation dimension without requiring 3D texture support [S4, unofficial][S6].

## How it works
**Inputs and Outputs:**
*   **Input:** Two adjacent fixed volume slices, $S_i$ and $S_{i+1}$, stored in separate 2D textures. The interpolation factor $\alpha \in [0, 1]$ representing the relative position of the intermediate slice between $S_i$ and $S_{i+1}$ [S4, unofficial].
*   **Output:** An intermediate slice $S_{i+\alpha}$ with trilinearly interpolated color and alpha values, ready for back-to-front alpha blending into the frame buffer [S4, unofficial][S6].

**Data Structures:**
*   **Texture 0:** Contains the 2D image data for slice $S_i$ [S4, unofficial][S6].
*   **Texture 1:** Contains the 2D image data for slice $S_{i+1}$ [S4, unofficial][S6].
*   **Constant Color Register:** Stores the interpolation factor $\alpha$ as a 4-component vector (typically $(\alpha, \alpha, \alpha, \alpha)$) [S4, unofficial][S5, unofficial].

**Algorithm Steps:**
1.  **Slice Selection:** Determine the two adjacent fixed slices, $S_i$ and $S_{i+1}$, that bracket the current sampling position along the view ray [S6].
2.  **Interpolation Factor Calculation:** Calculate $\alpha$, the normalized distance from $S_i$ to the current sampling position. Choose the location of intermediate slices depending on the actual view direction to guarantee equidistant sample distances [S4, unofficial][S6].
3.  **Texture Binding:** Store each slice image in a separate 2D-texture and specify fixed slices $S_i$ and $S_{i+1}$ as texture 0 and texture 1 using the multi-texture extension [S4, unofficial][S6].
4.  **Combiner Setup:** Configure a single general combiner stage (e.g., General Combiner 0) to compute a component-wise weighted sum $A \cdot B + C \cdot D$ [S4, unofficial][S5, unofficial][S6]. Map the interpolation factor $\alpha$ from the constant color register to input variable $A$, and simultaneously invert it and map to variable $C$ [S4, unofficial][S5, unofficial]. In the RGB-portion, assign variable $B$ to the RGB components of texture 0 and variable $D$ to the RGB components of texture 1 respectively [S4, unofficial][S6]. Analogously, interpolate alpha-components in the Alpha-portion [S4, unofficial][S6].
5.  **Interpolation Execution:** The hardware performs the blending operation in one clock cycle, computing the trilinearly interpolated color and alpha values for the intermediate slice [S4, unofficial][S5, unofficial][S6].
6.  **Alpha Blending:** Combine the output of the first combiner stage with pixel values already in the frame buffer using back-to-front $\alpha$-blending without modification by the final combiner stage [S4, unofficial][S6].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def setup_combiner(alpha):
    """Simulates GPU register combiner setup for trilinear interpolation."""
    # Constant color register stores alpha
    const_color = (alpha, alpha, alpha, alpha)
    
    # Combiner 0 configuration
    combiner_0 = {
        'A': const_color,
        'B': 'TEXTURE_0',
        'C': (1.0 - alpha, 1.0 - alpha, 1.0 - alpha, 1.0 - alpha),  # INVERT(A)
        'D': 'TEXTURE_1',
        'operation': 'AB + CD'
    }
    
    # Final combiner configuration for back-to-front blending
    final_combiner = {
        'A': 'PRIMARY_COLOR',
        'B': 'SECONDARY_COLOR',
        'C': (0.0, 0.0, 0.0, 1.0),  # ZERO
        'D': 'CONST_COLOR_2',
        'operation': 'AB + CD'
    }
    return combiner_0, final_combiner

def execute_interpolation(tex0_rgb, tex1_rgb, alpha):
    """Executes the combiner math: S_{i+alpha} = (1-alpha)*S_i + alpha*S_{i+1}"""
    w0 = 1.0 - alpha
    w1 = alpha
    # Component-wise weighted sum
    interpolated_rgb = tuple(w0 * c0 + w1 * c1 for c0, c1 in zip(tex0_rgb, tex1_rgb))
    return interpolated_rgb

def blend_with_framebuffer(interpolated_pixel, frame_buffer_pixel, alpha_blend):
    """Standard back-to-front alpha blending [G]."""
    return tuple(
        interpolated_pixel[i] * alpha_blend + frame_buffer_pixel[i] * (1.0 - alpha_blend)
        for i in range(3)
    )
```

**Parameters:**
*   **$\alpha$:** Interpolation factor. Determined by the view direction to ensure equidistant sampling [S4, unofficial][S6].
*   **Opacity Scale Factor:** Opacity values must be adapted according to the new slice distance. This is approximated by a constant linear scale factor [S6].

**Edge Cases and Pitfalls:**
*   **Texture Coordinate Correction:** Visual artifacts occur if texture coordinates are not corrected or if blending computation is incorrect, particularly when mapping texture slices at incorrect positions [S6].
*   **Memory Bandwidth:** While the interpolation itself is fast, the need to access two full textures per pixel can be limited by memory bandwidth [S6].
*   **Opacity Adaptation:** Failure to adapt opacity for the interpolated slice distance results in incorrect density accumulation [S6].

## Subtopics

### [Multi-Texture Performance Enhancement](4543-multi-texture-performance-enhancement.md)
Reduces draw calls by mapping multiple slices to a single polygon, accepting perspective artifacts for speed.

### [Multi-Texture Pipeline Rendering](4945-multi-texture-pipeline-rendering.md)
Uses a sequential pipeline of multi-texture units to compute intermediate slices, allowing separate updates for color/lighting components.

## Operating characteristics
*   **Time Complexity:** The interpolation is performed within one clock cycle of the graphics hardware, so an intermediate slice is rendered at almost the same performance as a fixed single-textured slice [S6].
*   **Memory Complexity:** Requires storing each slice in a separate 2D texture. No additional memory is needed for intermediate slices as they are computed on the fly [S6].
*   **Measured Performance:** On a standard PC with an NVIDIA GeForce 256, multi-texturing reduced the number of polygons to be rendered by a factor of 2 compared to single-texture approaches. However, the actual speedup was limited to a factor of 1.8 due to memory bandwidth constraints, as complete texture information must be accessed during one render pass [S6].
*   **Strengths:** Removes visual artifacts from fixed slice counts; provides constant sampling rate; allows supersampling by increasing the number of slices; significantly higher performance than 3D textures for larger volumes by exploiting GPU and memory bandwidth in parallel [S2, unofficial][S6].
*   **Limitations:** Actual speedup is limited by memory bandwidth; requires hardware support for multi-texturing and register combiners; opacity must be manually adapted for slice distance [S6].
*   **When to use:** When high visual fidelity is required and 3D texture support is unavailable or inefficient for large volumes [S2, unofficial][S6].
*   **When not to use:** When memory bandwidth is the primary bottleneck and slight visual artifacts are acceptable (consider [Multi-Texture Performance Enhancement](4543-multi-texture-performance-enhancement.md) instead) [S6].

## Background
Multi-Texture Interpolation was introduced to overcome the undersampling problems associated with large inter-slice distances at off-angles in early GPU-based volume rendering [S3, unofficial]. The first implementation using commodity GPUs for volume rendering, published by RezkSalama et al., used the stack-of-textures approach since 3D texturing was not supported at the time [S3, unofficial]. Engel et al. later replaced this technique with pre-integrated transfer function tables [S3, unofficial]. The specific method of using register combiners for trilinear interpolation was detailed in works by Meißner and Guthe, and others, who exploited rasterization hardware to display volumes on standard PC graphics processors like the NVIDIA GeForce 256 [S4, unofficial][S5, unofficial][S6].

## Sources
[S1] State-of-the-Art in GPU-Based Large-Scale Volume Visualization, https://vcg.seas.harvard.edu/publications/20150513-stateof-the-art-in-gpu-based-large-scale-volume-visualization/paper, fetched 2026-10-24
[S2] Real-Time Volume Graphics [03] GPU-Based Volume Rendering Real-Time Volume Graphics [03] GPU-Based Volume Rendering. Volume Rendering. Image order approach:. Data Set. Image Plane. Eye. For each pixel, https://www.slideserve.com/risa/real-time-volume-graphics-03-gpu-based-volume-rendering, fetched 2026-10-25 (unofficial)
[S3] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S4] Volume Visualization and Volume Rendering Techniques, https://www.cs.unh.edu/~cs880/visualization/Meissner-VolRenderingEGTutorial-rdb.pdf, fetched 2026-10-27 (unofficial)
[S5] Volume visualization and volume rendering techniques, https://vcg.seas.harvard.edu/publications/20000101-volume-visualization-and-volume-rendering-techniques/paper, fetched 2026-10-27 (unofficial)
[S6] Interactive Volume Rendering on Standard PC Graphics ..., https://courses.cs.duke.edu/spring03/cps296.8/papers/VolVisforPCHardware.pdf, fetched 2026-10-28

# Multi-Texture Register Combiner Volume Rendering
Also called: Multi-Stage Rasterization Volume Rendering, NV_register_combiners Volume Rendering, Volume Rendering via 2D Textures and Register Combiners, Volume Rendering via 2D Textures using Register Combiners

## Overview
A volume rendering technique that uses multi-texture register combiners to perform interpolation and compositing in a single rendering pass, bypassing standard OpenGL texturing units [S1, S2, unofficial]. It represents the volume data set using three object-aligned texture stacks and selects the active stack based on the view direction to prevent degenerated projected polygons [S1, S2, unofficial]. It differs from standard OpenGL 1.2 multi-texturing by providing explicit per-fragment control through a two-stage general combiner and a final combiner, which efficiently resolves dynamic opacity adaptation and avoids the visual artifacts of simple bilinear interpolation [S1, S2, unofficial].

## How it works
**Inputs:**
*   Volume data set [S1, S2, unofficial].
*   View direction [S1, S2, unofficial].
*   Frame buffer containing previously composited fragments [S1, S2, unofficial].

**Outputs:**
*   Final composited pixel color and opacity in the frame buffer [S1, S2, unofficial].

**Data Structures:**
*   **Texture Stacks:** The volume data set is represented by three object-aligned 2D texture stacks [S1, S2, unofficial].
*   **Register Combiner Stages:**
    *   Two flexible general rasterization stages [S1, S2, unofficial].
    *   One final combiner stage with restricted functionality [S1, S2, unofficial].
    *   Each general stage is divided into an RGB-portion and a separate Alpha-portion [S1, S2, unofficial].
    *   Input registers are programmable and combined flexibly [S1, S2, unofficial].
    *   Output registers of the first general stage serve as input registers for the second stage [S1, S2, unofficial].
    *   Output registers of the second general stage are directed into the final combiner stage [S1, S2, unofficial].
*   **Data Range:** Fixed point color components are usually clamped to $[0, 1]$ but can internally be expanded to a signed range of $[-1, 1]$ to handle vector components [S1, S2, unofficial].

**Steps:**
1.  **Stack Selection:** Choose one of the three object-aligned texture stacks for rendering based on the current view direction to avoid degenerated projected polygons [S1, S2, unofficial].
2.  **Polygon Rendering:** Render textured polygons for the chosen stack in back-to-front order [S1, S2, unofficial].
3.  **Fragment Generation:** Generate fragments for each polygon. The `NV_register_combiners` extension bypasses standard OpenGL texturing units to perform multi-texture interpolation and shading [S1, S2, unofficial].
4.  **Opacity Adaptation:** Adapt the opacity of slices with respect to the distance between consecutive sample points. This distance varies with the view direction, and the adaptation accounts for the thickness these samples represent [S1, S2, unofficial].
5.  **Compositing:** Composite the generated fragments with the pixels already in the frame buffer using $\alpha$-blending [S1, S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_volume(volume_data, view_direction, frame_buffer):
    # Step 1: Stack Selection
    # Choose the stack aligned with the view direction to avoid degenerate polygons [G]
    stack = volume_data.stacks[0] # Implementation detail: Not given in the sources.

    # Step 2: Polygon Rendering (Back-to-Front)
    # Render polygons for the chosen stack in back-to-front order [S1, S2, unofficial]
    polygons = sorted(volume_data.stacks[0].polygons, key=lambda p: dot(p.normal, view_direction), reverse=True)

    for polygon in polygons:
        # Step 3: Fragment Generation & Combiner Processing
        # Bypass standard OpenGL texturing units using NV_register_combiners [S1, S2, unofficial]
        # Two general stages (RGB/Alpha) process programmable input registers
        # Fixed-point components internally expanded from [0, 1] to [-1, 1] [S1, S2, unofficial]
        fragment = generate_fragment(polygon, stack)

        # Step 4: Opacity Adaptation
        # Adapt opacity based on distance between consecutive sample points [S1, S2, unofficial]
        sample_distance = compute_sample_distance(view_direction)
        adapted_opacity = fragment.opacity * sample_distance

        # Step 5: Compositing
        # Composite with frame buffer using alpha-blending [S1, S2, unofficial]
        fb_pixel = frame_buffer.get_pixel(fragment.position)
        new_color = fb_pixel.color * (1.0 - adapted_opacity) + fragment.color * adapted_opacity
        new_opacity = fb_pixel.opacity + adapted_opacity * (1.0 - fb_pixel.opacity)
        frame_buffer.set_pixel(fragment.position, new_color, new_opacity)

def generate_fragment(polygon, stack):
    # Simulate register combiner pipeline output [G]
    return type('Fragment', (), {'color': (0.0, 0.0, 0.0), 'opacity': 0.5, 'position': (0, 0)})()

def compute_sample_distance(view_direction):
    # Distance between consecutive sample points varies with view direction [S1, S2, unofficial]
    return 1.0
```

**Edge Cases and Pitfalls:**
*   **Degenerate Polygons:** Choosing the wrong stack relative to the view direction can result in degenerated projected polygons [S1, S2, unofficial].
*   **Visual Artifacts:** Simple bilinear interpolation within original slices can lead to visually less pleasant results, which this method aims to avoid [S1, S2, unofficial].
*   **Opacity Adaptation:** Failure to adapt opacity with respect to the distance between consecutive sample points can lead to incorrect thickness representation [S1, S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Not given in the sources.
*   **Strengths:**
    *   Performs complex calculations like interpolation and compositing in a single rendering pass [S1, S2, unofficial].
    *   Bypasses standard OpenGL texturing units for explicit control over per-fragment information [S1, S2, unofficial].
    *   Avoids visual artifacts of simple bilinear interpolation [S1, S2, unofficial].
*   **Limitations:**
    *   Requires specific hardware support (Nvidia GeForce 256 and `NV_register_combiners` extension) [S1, S2, unofficial].
    *   Limited to 2D texture stacks [S1, S2, unofficial].
*   **When to Use:** When explicit control over per-fragment information is needed and hardware supports `NV_register_combiners` [S1, S2, unofficial].
*   **When Not to Use:** When hardware does not support `NV_register_combiners` [S1, S2, unofficial].

## Background
*   **Origin:** Introduced by Nvidia as part of the `NV_register_combiners` extension for the GeForce 256 graphics processor [S1, S2, unofficial].
*   **History:** Developed to address the limitations of OpenGL 1.2 multi-texturing, which was considered too static for many applications [S1, S2, unofficial].
*   **Usage:** Used in volume rendering techniques that exploit 2D textures [S1, S2, unofficial].

## Sources
[S1] Volume Visualization and Volume Rendering Techniques, https://www.cs.unh.edu/~cs880/visualization/Meissner-VolRenderingEGTutorial-rdb.pdf, fetched 2026-10-27 (unofficial)
[S2] Volume visualization and volume rendering techniques, https://vcg.seas.harvard.edu/publications/20000101-volume-visualization-and-volume-rendering-techniques/paper, fetched 2026-10-27 (unofficial)

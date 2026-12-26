# Square-based voxel rendering

Also called: 2D square mapping, Simplified voxel rendering

## Overview
Square-based voxel rendering is a technique for small voxel sets that maps 3D voxels to 2D squares (tiles) on the screen to achieve real-time performance with visual compromises, avoiding the GPU load of dense polygon sets while maintaining voxel destructibility [S1]. The method projects each voxel as a flat 2D square onto the framebuffer using a simplified perspective-like projection, prioritizing CPU-based software rendering speed over volumetric accuracy [S1].

## How it works
**Inputs and outputs:**
*   **Input:** A list of voxels, each defined by spatial coordinates $(x, y, z)$ and a color value [S1].
*   **Input:** Screen dimensions (`frame_buffer_width`, `frame_buffer_height`) and center offsets (`half_screen_width`, `half_screen_height`) [S1].
*   **Input:** An empirical parameter `SIZE_FACTOR` (square size) [S1].
*   **Input:** A depth buffer (`zBuffer`) initialized to maximum depth or infinity [S1].
*   **Output:** A 2D framebuffer (`frameBuffer`) containing the final pixel colors [S1].

**Data structures:**
*   `voxel`: A struct or object with fields `x`, `y`, `z` (floats), and `color` (e.g., RGBA or integer) [S1].
*   `frameBuffer`: A 1D array of size `frame_buffer_width * frame_buffer_height` [S1].
*   `zBuffer`: A 1D array of size `frame_buffer_width * frame_buffer_height`, storing depth values [S1].

**Parameters:**
*   `SIZE_FACTOR`: An empirical constant controlling the mapped square size [S1]. It is usually constant per frame [S1]. If the model is far, use a smaller number to prevent overlap; if close, use a larger number to prevent gaps [S1].

**Steps:**
1. For each voxel in the input set:
    a. Calculate the inverse depth: $per\_z = 1.0 / voxel.z$ [S1].
    b. Determine the 2D screen coordinates of the square's corners using the projection formulas:
       $$xs1 = ((voxel.y - SIZE\_FACTOR) \times per\_z) + half\_screen\_width$$
       $$ys1 = -((voxel.x - SIZE\_FACTOR) \times per\_z) + half\_screen\_height$$
       $$xs2 = ((voxel.y + SIZE\_FACTOR) \times per\_z) + half\_screen\_width$$
       $$ys2 = -((voxel.x + SIZE\_FACTOR) \times per\_z) + half\_screen\_height$$
       Where $xs1, ys1$ is the top-left corner and $xs2, ys2$ is the bottom-right corner [S1].
    c. Rasterize the square defined by $[xs1, xs2]$ and $[ys1, ys2]$:
       i. Iterate $i$ from $xs1$ to $xs2$ [S1].
       ii. Iterate $j$ from $ys1$ to $ys2$ [S1].
       iii. Calculate the framebuffer index: $index = i \times frame\_buffer\_width + j$ [S1].
       iv. Skip the pixel if it is out of bounds: if $j > frame\_buffer\_width$ or $i > frame\_buffer\_height$ or $j < 0$ or $i < 0$, continue to the next iteration [S1].
       v. Perform depth testing: if $voxel.z < zBuffer[index]$, update the buffers:
           $$zBuffer[index] = voxel.z$$
           $$frameBuffer[index] = voxel.color$$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_square_based_voxels(voxels, frame_buffer_width, frame_buffer_height, half_screen_width, half_screen_height, size_factor):
    # Initialize buffers
    z_buffer = [float('inf')] * (frame_buffer_width * frame_buffer_height)
    frame_buffer = [None] * (frame_buffer_width * frame_buffer_height)

    for voxel in voxels:
        # Guard against division by zero [G]
        if voxel.z == 0:
            continue
            
        # 1. Calculate inverse depth
        per_z = 1.0 / voxel.z

        # 2. Calculate square corners
        xs1 = ((voxel.y - size_factor) * per_z) + half_screen_width
        ys1 = -((voxel.x - size_factor) * per_z) + half_screen_height
        xs2 = ((voxel.y + size_factor) * per_z) + half_screen_width
        ys2 = -((voxel.x + size_factor) * per_z) + half_screen_height

        # 3. Rasterize the square
        # Source uses integer iteration bounds directly from xs1/xs2 [S1]
        x_start = int(xs1)
        x_end = int(xs2) + 1
        y_start = int(ys1)
        y_end = int(ys2) + 1

        for i in range(x_start, x_end):
            for j in range(y_start, y_end):
                # Boundary check matches source exactly [S1]
                if j > frame_buffer_width or i > frame_buffer_height or j < 0 or i < 0:
                    continue

                index = i * frame_buffer_width + j

                # Depth test and update
                if voxel.z < z_buffer[index]:
                    z_buffer[index] = voxel.z
                    frame_buffer[index] = voxel.color

    return frame_buffer
```

**Edge cases and pitfalls:**
*   **Gaps and Overlap:** If the model is close to the view plane and `SIZE_FACTOR` is too small, gaps appear between mapped voxels [S1]. If the model is far and `SIZE_FACTOR` is too large, squares overlap excessively [S1].
*   **Back-to-Front Rendering:** If voxels are rendered back-to-front, the z-buffer cannot reject non-visible pixels, causing significant overdraw and performance drops [S1].
*   **Division by Zero:** If a voxel has $z=0$, the calculation of $per\_z$ results in infinity [S1]. The source does not specify a guard for this, but it is a necessary implementation detail [G].

## Operating characteristics
*   **Time Complexity:** The double iteration loop makes the method computationally intensive [S1].
*   **Memory Complexity:** Two arrays of size `frame_buffer_width * frame_buffer_height` are required for the framebuffer and z-buffer [S1].
*   **Performance:** On a horse model (49,152 voxels), performance was 355 FPS [S1]. On a medkit model (1,548,288 voxels), performance dropped to 63 FPS without optimization [S1].
*   **Strengths:** Real-time performance for small voxel sets; maintains voxel destructibility; avoids GPU load of dense polygons [S1].
*   **Limitations:** Visual compromises including reduced shading and shadows; significant performance degradation with large voxel counts or back-to-front rendering order; requires careful tuning of `SIZE_FACTOR` [S1].
*   **When to use:** 2D computer games where 3D voxel units rotate or animate, requiring a 2D characteristic on screen but stored in 3D format [S1].

## Background
Square-based voxel rendering was introduced by Péter Mileff and Judit Dudra in their paper "Simplified voxel based visualization" [S1]. The method was developed to address the limitations of existing voxel rendering techniques in the context of 2D computer games that feature 3D voxel units [S1]. The authors noted that while cube-based approaches could work, very small cubes would create dense sets that were computationally expensive, and larger cubes would not fit the desired 2D aesthetic [S1]. The simplified square-based approach was proposed as a solution to efficiently render small models in real-time, particularly for interactive elements like pickable items or animated units [S1].

## Sources
[S1] Simplified voxel based visualization, https://ojs.uni-miskolc.hu/index.php/psaie/article/view/3824, fetched 2026-10-31

# Local Maximum Intensity Projection

Also called: LMIP Compositing, Local Maximum Importance Projection

## Overview
Local Maximum Intensity Projection (LMIP) is a volume rendering compositing technique that projects the first local intensity maximum along a viewing ray that exceeds a user-defined threshold, rather than the global maximum as in [Maximum Intensity Projection (MIP)](10702-maximum-intensity-projection-mip.md) [S1, unofficial][S3, unofficial]. It solves the depth ambiguity and occlusion problems of MIP by preserving spatial relationships, often making the projected local maximum correspond to the first surface hit of an object [S7, unofficial][S9, unofficial]. Unlike MIP, which can obscure foreground structures with high-intensity background voxels, LMIP allows less intense structures in front of more intense backgrounds to be depicted, producing a shading-like effect [S3, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A 3D volume dataset, a viewing ray defined by origin and direction, and a scalar `threshold` parameter [S3, unofficial][S5, unofficial].
- **Output:** A single color/intensity value for the pixel, representing the first local maximum above the threshold [S1, unofficial][S6, unofficial].

**Data Structures:**
For non-sequential processing (e.g., value-sorted voxel rendering), two per-pixel buffers are required [S3, unofficial]:
1.  `z_buf[pix]`: Stores the depth of the currently visible (closest) voxel [S3, unofficial].
2.  `zb_buf[pix]`: Stores a "back-clipping" distance for each pixel, used to skip voxels belonging to maxima behind the currently closest one [S3, unofficial].

**Algorithm Steps:**
1.  **Ray Setup:** Compute the entry ($t_{hit.x}$) and exit ($t_{hit.y}$) distances of the ray intersecting the volume bounds (typically normalized to a unit cube $[0,1]^3$) [S5, unofficial]. If entry > exit, discard the ray [S5, unofficial]. Clamp entry to $\ge 0.0$ [S5, unofficial].
2.  **Initialization:**
    -   Normalize the ray direction: `ray_dir = normalize(vray_dir)` [S5, unofficial][S6, unofficial].
    -   Initialize `max_val` to `-1e6` and `max_step` to `vec3(0)` [S5, unofficial].
    -   If using non-sequential processing, initialize `z_buf[pix]` to the maximum possible distance and `zb_buf[pix]` appropriately [S3, unofficial].
3.  **Coarse Marching:** Compute the step size `dt` based on the grid resolution [S5, unofficial]. Initialize current position `p` to `ray_origin + ray_dir * entry_distance` [S5, unofficial].
4.  **Sampling Loop:** March along the ray from `entry` to `exit` [S5, unofficial].
    -   Sample the volume at `p`.
    -   Track the highest value encountered (`max_val`) and its position (`max_step`) [S5, unofficial].
    -   *Optimization (Bitmask/LUT):* If using a threshold-based bitmask approach, assign one bit per voxel indicating if density > threshold [S4, unofficial]. Use a lookup table storing the position of the first non-zero bit for each byte combination, check bytes sequentially, address the LUT by the first non-zero byte, calculate the z-position from the byte offset, and read the value [S4, unofficial]. Investigate further samples sequentially until the first local maximum is found [S4, unofficial].
5.  **Refinement:** Once a candidate maximum is found, perform a refinement pass to improve precision [S5, unofficial]:
    -   Set `p` to `max_step - ray_dir * dt * 0.5` to center the refinement around the found maximum [S5, unofficial].
    -   Reduce step size: `dt = dt / REFINEMENT_STEPS` (typically 4) [S5, unofficial].
    -   Loop `REFINEMENT_STEPS` times (0 to 3): update `max_val = max(max_val, sample_volume(p))` and advance `p` by `ray_dir * dt` [S5, unofficial].
6.  **Threshold Check and Selection:**
    -   If a local maximum above the `threshold` is found, assign this value to the pixel [S1, unofficial][S6, unofficial].
    -   If no local maximum above the threshold is found along the ray, project the **global maximum** intensity value along the ray instead [S3, unofficial][S6, unofficial].
7.  **Non-Sequential Update Logic (if applicable):** When processing voxels in ascending value order, for each voxel with depth $z$ and value $v$, update the per-pixel buffers as follows [S3, unofficial]:
    ```python
    def update_pixel_buffer(pix, z, v):
        # z: depth of current voxel, v: intensity value
        # z_buf[pix]: depth of currently visible voxel
        # zb_buf[pix]: back-clipping distance
        # screen[pix]: output intensity buffer
        if z < z_buf[pix]:
            screen[pix] = v
            zb_buf[pix] = z_buf[pix]
            z_buf[pix] = z
        elif z < zb_buf[pix]:
            screen[pix] = v
            z_buf[pix] = z
    ```
8.  **Color Mapping:** Map the final `max_val` to color using a transfer function and output as `gl_FragColor` [S5, unofficial].

**Parameters:**
-   **Threshold:** A user-defined scalar value. High threshold values make LMIP behave like MIP [S3, unofficial]. Careful selection allows depiction of less intense foreground structures [S3, unofficial].
-   **REFINEMENT_STEPS:** Integer constant, typically 4, controlling the granularity of the secondary sampling pass [S5, unofficial].

**Edge Cases and Pitfalls:**
-   **Threshold Sensitivity:** LMIP is highly sensitive to the threshold setting; interactive tuning is recommended [S3, unofficial].
-   **Occlusion:** Like MIP, LMIP does not support translucent materials, leading to occlusion problems where background structures may hide foreground ones if the threshold is not set correctly [S6, unofficial].
-   **Precision:** Ray direction must be explicitly normalized after interpolation to avoid artifacts [S5, unofficial].

## Subtopics

### [Maximum Intensity Projection with Multidimensional Transfer Function](13902-maximum-intensity-projection-with-multidimensional-transfer-.md)
Maximum Intensity Projection with Multidimensional Transfer Function (MIP with 2D TF) extracts the maximum intensity value along each ray to create an X-ray-like projection of the data. While it incorporates multidimensional transfer functions that map additional attributes (such as gradient magnitude) to color or opacity, the fundamental MIP operation restricts the final pixel color to the value associated with the single highest-intensity voxel encountered along the ray. This method differs from standard Direct Volume Ray Casting by ignoring all non-maximum values, which fundamentally alters how multidimensional attributes influence the final image compared to alpha-blended rendering [G]. It builds on [Local Maximum Intensity Projection](6054-local-maximum-intensity-projection.md) and differs from [Depth-Enhanced Maximum Intensity Projection](14725-depth-enhanced-maximum-intensity-projection.md) by strictly projecting only the maximum intensity voxel's attributes [G].

### [Depth-Enhanced Maximum Intensity Projection](14725-depth-enhanced-maximum-intensity-projection.md)
Depth-Enhanced Maximum Intensity Projection (DEMIP) is a volume rendering technique that improves depth perception in Maximum Intensity Projection (MIP) by modifying intensity accumulation via depth weighting and applying a sphere-based color mapping to disambiguate the ordering of internal structures. Unlike standard MIP, which loses spatial context, DEMIP provides depth cues and occlusion visibility without requiring the complex transfer function definition of Direct Volume Ray Casting (DVR). It differs from isosurface-based depth methods by directly rendering the model using classical GPU raycasting.

### Cylindrical MImP
Cylindrical MImP is a Maximum Importance Projection variant that does not clearly show spatial relationships between focus and context objects [S10, unofficial]. The focus object appears in front of the context object, creating a visual artifact [S10, unofficial].

## Operating characteristics
-   **Time Complexity:** Usually faster than traditional MIP due to early ray termination when a local maximum above the threshold is found [S4, unofficial].
-   **Memory Complexity:** Requires $O(1)$ additional memory per pixel for the `z` and `zb` buffers if using non-sequential processing [S3, unofficial].
-   **Strengths:** Preserves spatial consistency because the local maximum often corresponds to the first hit of the ray with an object's surface, unlike standard MIP which may project a distant high-intensity voxel [S9, unofficial]. Provides shading-like effects and better depth cues than MIP [S3, unofficial].
-   **Limitations:** Cannot apply more precise density encoding than MIP in some implementations (e.g., bitmask approaches) [S4, unofficial]. Suffers from occlusion problems as it does not support translucent materials [S6, unofficial]. Highly sensitive to the threshold parameter [S3, unofficial].
-   **When to use:** When depth perception and spatial relationships are critical, and the data contains distinct high-intensity structures (e.g., vessels in angiography) where foreground/background separation is needed [S2, unofficial][S3, unofficial].
-   **When not to use:** When translucent volume visualization is required or when the threshold cannot be tuned interactively [S6, unofficial].

## Background
Local Maximum Intensity Projection was proposed by Y. Sato to avoid the depth information loss problem inherent in standard MIP [S7, unofficial]. It was introduced as a technique that overcomes MIP limitations without the need for extracting polygonal surfaces, by selecting local maximum values along viewing rays [S2, unofficial]. It is particularly useful in medical imaging, such as CT and MRI angiographies, to enhance contours and provide spatial relationships between vascular vessels [S2, unofficial].

## Sources
[S1] Volume Ray Casting Techniques, https://www.scribd.com/document/102700078/03-raycasting, fetched 2026-10-25 (unofficial)
[S2] Enhanced perception in volume visualization, https://doi.org/10.5821/dissertation-2117-94929, fetched 2026-10-26 (unofficial)
[S3] Real-Time Volume Visualization on Low-End Hardware, https://doi.org/10.2312/diss.20018143, fetched 2026-10-26 (unofficial)
[S4] Interactive Volume-Rendering Techniques for Medical Data Visualization, https://doi.org/10.2312/diss.20018138, fetched 2026-10-26 (unofficial)
[S5] Masdaofdisasda/Vis1_Direct_Volume_Rendering_2022W, https://github.com/Masdaofdisasda/Vis1_Direct_Volume_Rendering_2022W, fetched 2026-10-26 (unofficial)
[S6] Context-Preserving Volume Image Exploration Using A 3D Painting Metaphor, https://doi.org/10.32920/ryerson.14646888, fetched 2026-10-26 (unofficial)
[S7] Medical Volume Rendering Techniques, https://arxiv.org/pdf/1802.07710v1, fetched 2026-10-27 (unofficial)
[S8] GitHub - mlavik1/UnityVolumeRendering: Volume rendering, implemented in ..., https://github.com/mlavik1/UnityVolumeRendering, fetched 2026-10-28 (unofficial)
[S9] Implementation of Importance-Driven Volume Rendering, https://www.cg.tuwien.ac.at/research/publications/2005/Thurner-2005-IVR/Thurner-2005-IVR-paper.pdf, fetched 2026-10-29 (unofficial)
[S10] (PDF) Importance-Driven Volume Rendering, https://www.researchgate.net/publication/220943935_Importance-Driven_Volume_Rendering, fetched 2026-11-03 (unofficial)

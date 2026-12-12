# Probabilistic Culling

Also called: Approximate Intersection Culling, Approximate Tile-Wise Culling, Ibrahim et al, Probabilistic Culling for Particle Rendering

## Overview
Probabilistic culling is a rendering optimization that intentionally allows false-negatives in intersection tests to reduce duplicated fragments and rendering time, particularly in high-resolution or virtual reality contexts [S2]. It sets itself apart from conservative culling methods by trading strict geometric accuracy for performance gains, relying on the fact that the resulting visual artifacts are often imperceptible to the human eye [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of primitives (e.g., splats or particles) with tight bounding volumes, and a screen-space tile grid [S2].
*   **Output:** A subset of primitives passed to the rasterization stage, with some primitives incorrectly culled (false-negatives) but visually negligible [S2].

**Data Structures:**
*   **Tile Grid:** The screen is divided into tiles, each tracking coverage state [S2].
*   **Primitive Bounding Boxes:** Tight bounding boxes are computed for each primitive to facilitate faster intersection tests [S2].

**Steps:**
1.  **Tile Initialization:** Initialize the tile coverage buffer. All tiles start as "uncovered" or "partially covered" [G].
2.  **Approximate Intersection Test:** For each primitive, perform an intersection test against the current tile coverage state [S2]. Unlike conservative culling, this test may return "no intersection" even if the primitive geometrically overlaps the tile, based on a probabilistic model or heuristic that assumes the overlap will be covered by other primitives or is visually insignificant [S2]. This step justifies intersection tests with false-negatives to reduce duplicated fragments [S2].
3.  **Fragment Staging:** If the test passes (intersection detected), the primitive is added to the fragment list for that tile [G]. If it fails, the primitive is culled for that tile [G].
4.  **Rasterization:** Rasterize the staged fragments [G]. The probabilistic nature ensures that while some fragments are missed, the overall image quality remains high [S2].

**Formulas:**
*   **Image Difference Metrics:** To validate the visual impact, metrics such as PSNR, SSIM, FLIP, and LPIPS are computed [S2].
    *   $PSNR = 10 \cdot \log_{10} \left( \frac{MAX_I^2}{MSE} \right)$ [G]
    *   Where $MAX_I$ is the maximum possible pixel value and $MSE$ is the Mean Squared Error between the reference and approximate images [G].
    *   $Reduction = \frac{Fragments_{tight} - Fragments_{approx}}{Fragments_{tight}}$ [G]

**Parameters:**
*   **Tile Size:** Not given in the sources.
*   **Framebuffer Resolution:** Impact increases with framebuffer size [S2].

**Edge Cases and Pitfalls:**
*   **Visual Artifacts:** While metrics suggest imperceptibility, extreme cases (e.g., isolated primitives on empty backgrounds) might show visible errors [G]. The sources note that metrics like SSIM and LPIPS are extremely high/low, suggesting virtual indistinguishability [S2].
*   **Performance Trade-off:** At default framebuffer sizes (e.g., 1920x1080), the reduction in sorting/rasterization workload may be offset by a slight increase in fragment creation duration, making the impact less prominent [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def probabilistic_culling(primitives, tiles):
    staged_fragments = []
    for primitive in primitives:
        p_min, p_max = primitive.bbox_min, primitive.bbox_max
        for tile in tiles:
            t_min, t_max = tile.bbox_min, tile.bbox_max
            # Geometric overlap check
            if not (p_min[0] < t_max[0] and p_max[0] > t_min[0] and
                    p_min[1] < t_max[1] and p_max[1] > t_min[1]):
                continue
            # Approximate intersection test: probabilistically skip if tile is heavily covered [S2]
            if tile.coverage_ratio >= 0.85: # Threshold not given in sources [G]
                continue
            staged_fragments.append((tile.id, primitive))
            tile.coverage_ratio = min(1.0, tile.coverage_ratio + primitive.area / tile.area) # Update coverage [G]
    return staged_fragments
```

## Subtopics

### [Parameter Range Culling](5071-parameter-range-culling.md)
Parameter Range Culling is a runtime optimization that isolates particle subsets by culling particles whose simulation property values do not overlap a user-defined valid range. It solves the problem of visualizing specific behaviors within large particle datasets by avoiding unnecessary ray/sphere intersection tests for particles outside the range of interest. It sets itself apart from static culling methods by allowing the valid range to be changed interactively at runtime, providing flexibility for data analysis, albeit with some computational overhead compared to pre-cropped data.

## Operating characteristics
**Time and Memory Complexity:** Time complexity is linear with respect to the number of primitives and tiles, with culling reducing the constant factor [S2]. Memory complexity is not given in the sources.

**Measured Performance:**
*   **Berlin Scene (Desktop):** Fragments reduced from 6.3M to 5.9M; rendering time from 2.7ms to 2.6ms [S2].
*   **Berlin Scene (VR):** Fragments reduced from 12.8M to 9.8M; rendering time from 5.6ms to 5.2ms [S2].
*   **Image Quality:** PSNR of 41.83 dB, SSIM of 0.9996, FLIP of 0.0010, LPIPS of 0.0021 for the Berlin scene, indicating virtual indistinguishability [S2].

**Scaling:** Impact increases with framebuffer size and is especially prominent in VR rendering, where the pixel count is significantly higher [S2].

**Strengths and Limitations:**
*   **Strengths:** Significant reduction in fragment count and rendering time in VR and high-resolution displays; imperceptible visual quality loss [S2].
*   **Limitations:** Little impact at default framebuffer sizes (1920x1080) due to overhead in fragment creation stage offsetting gains [S2].

**When to Use:**
*   Use in VR or high-resolution rendering where performance is critical and minor visual artifacts are acceptable [S2].

## Background
Probabilistic culling was proposed by Ibrahim et al. [IRR*22] for efficient particle rendering using pipelines based on task and mesh shaders [S1]. It is part of the broader effort to optimize rendering for large-scale particle systems and Gaussian splats [S2]. The method is discussed in the context of "Splatshop: Efficiently Editing Large Gaussian Splat Models" [S2].

## Sources
[S1] Efficient Direct Isosurface Rasterization of Scalar Volumes, https://www.uni-weimar.de/en/media/chairs/computer-science-department/vr/research/real-time-rendering/efficient-direct-isosurface-rasterization-of-scalar-volumes/, fetched 2026-11-01
[S2] Splatshop: Efficiently Editing Large Gaussian Splat Models, https://doi.org/10.1111/cgf.70214, fetched 2026-10-31

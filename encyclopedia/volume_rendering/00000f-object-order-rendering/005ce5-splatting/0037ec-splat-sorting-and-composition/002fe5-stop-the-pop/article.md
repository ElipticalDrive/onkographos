# Stop-the-pop

Also called: STP

## Overview
Stop-the-pop (STP) is a hierarchical sorting and blending technique designed to mitigate temporal popping artifacts in volume splatting that arise from view-inconsistent depth ordering of Gaussians across frames [S1][S2, unofficial][S4, unofficial]. Unlike global per-tile sorting, which causes visual glitches when Gaussian depths shift relative to one another, STP groups splats into coarse depth bins and performs fine-grained sorting only within bins containing depth discontinuities, thereby eliminating popping without sacrificing rendering speed [S2, unofficial][S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of 3D Gaussians $\mathscr{G}$, each defined by a mean position $\mathbf{p}$, a covariance matrix $\Sigma$, an opacity $\alpha$, and a color $\mathbf{c}$ [G]. The camera position $\mathbf{c}_{cam}$ and projection matrix are also required [G].
*   **Output:** A correctly sorted list of splats per pixel (or tile) ready for back-to-front alpha blending, with popping artifacts removed [S1][S2, unofficial].

**Data Structures:**
*   **Gaussian Attributes:** Each Gaussian $i$ stores $\mathbf{p}_i \in \mathbb{R}^3$, $\Sigma_i \in \mathbb{R}^{3 \times 3}$, $\alpha_i \in [0, 1]$, and $\mathbf{c}_i \in \mathbb{R}^3$ [G].
*   **Depth Bins:** A hierarchical structure of coarse depth intervals used to group splats by proximity in depth space [S2, unofficial].

**Steps:**
1.  **Compute Depth:** Calculate the depth metric for each Gaussian as the Euclidean distance between the camera position and the splat's mean position in global space [G].
2.  **Assign to Coarse Bins:** Group Gaussians into coarse depth bins based on their computed depth value [S2, unofficial].
3.  **Identify Discontinuities:** Detect bins where depth discontinuities occur, meaning regions where the relative order of Gaussians changes across frames [S2, unofficial].
4.  **Hierarchical Sort:** For bins containing discontinuities, perform a fine-grained sort of the Gaussians within that bin based on their exact depth [S2, unofficial]. Bins without discontinuities retain their current order [G].
5.  **Compositing:** Render the sorted splats using standard back-to-front alpha blending [G].

**Formulas:**
The depth metric for a splat $k$ is:
$$ d_k = \| \mathbf{p}_k - \mathbf{c}_{cam} \| $$
The final color $C$ for a pixel is computed by alpha blending the set of contributing splats $\mathscr{N}$ in sorted order:
$$ C = \sum_{i \in \mathscr{N}} \mathbf{c}_i \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j) $$
Where:
*   $C$ is the final color of the pixel [G].
*   $\mathscr{N}$ is the set of splats contributing to the pixel [G].
*   $\mathbf{c}_i$ is the color of the $i$-th splat [G].
*   $\alpha_i$ is the opacity of the $i$-th splat at the pixel location, calculated as $\alpha_i = \alpha \cdot G(x)$, where $\alpha$ is the splat's intrinsic opacity attribute and $G(x)$ is the value of the projected 2D Gaussian's probability density function evaluated at the pixel center $x$ [G].
*   $\prod_{j=1}^{i-1} (1 - \alpha_j)$ is the accumulated transmittance from all previous (further) splats [G].

**Parameters:**
*   **Bin Granularity:** Not specified in the sources.

**Edge Cases and Pitfalls:**
*   **Mini-Splatting Compatibility:** Directly rendering a Mini-Splatting model with STP yields different results than intended due to differences in image formation, requiring fine-tuning [S5].
*   **Backward Processing:** If used in a context requiring backward processing, it must proceed from front to back to maintain consistency with forward rendering [S6].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def stop_the_pop(gaussians, camera_pos, pixel_centers, bins_with_discontinuities):
    """
    Hierarchical sorting and compositing for Stop-the-pop.
    gaussians: list of dicts with keys 'mean', 'proj_cov', 'proj_mean', 'alpha', 'color'
    camera_pos: (3,) array
    pixel_centers: dict mapping pixel_id to (2,) array
    bins_with_discontinuities: set of bin indices requiring fine-grained sorting
    """
    # Step 1: Compute depth metric (Euclidean distance to camera)
    for g in gaussians:
        dx = g['mean'][0] - camera_pos[0]
        dy = g['mean'][1] - camera_pos[1]
        dz = g['mean'][2] - camera_pos[2]
        g['depth'] = (dx**2 + dy**2 + dz**2)**0.5

    # Step 2: Assign to coarse depth bins
    bins = {}
    for g in gaussians:
        bin_idx = int(g['depth'])  # Coarse bin width not specified [G]
        if bin_idx not in bins:
            bins[bin_idx] = []
        bins[bin_idx].append(g)

    # Step 3 & 4: Hierarchical sort
    sorted_splats = []
    for bin_idx in sorted(bins.keys()):
        if bin_idx in bins_with_discontinuities:
            # Fine-grained sort within bin by depth [S2, unofficial]
            bins[bin_idx].sort(key=lambda x: x['depth'])
        # Bins without discontinuities retain existing order [G]
        sorted_splats.extend(bins[bin_idx])

    # Step 5: Compositing per pixel
    results = {}
    for pid, center in pixel_centers.items():
        accumulated_transmittance = 1.0
        final_color = [0.0, 0.0, 0.0]
        for s in sorted_splats:
            # Filter contributing splats (standard 2D Gaussian radius check) [G]
            dx = center[0] - s['proj_mean'][0]
            dy = center[1] - s['proj_mean'][1]
            if (dx**2 / s['proj_cov'][0][0] + dy**2 / s['proj_cov'][1][1]) > 4.0:
                continue

            # Evaluate 2D Gaussian PDF at pixel center [G]
            det_cov = s['proj_cov'][0][0] * s['proj_cov'][1][1]
            pdf_val = (1.0 / (2.0 * 3.14159 * (det_cov)**0.5)) * \
                      ((-0.5 * dx**2 / s['proj_cov'][0][0]) + (-0.5 * dy**2 / s['proj_cov'][1][1]))

            alpha_i = s['alpha'] * pdf_val
            alpha_i = max(alpha_i, 0.0)  # Guard against negative opacity [G]

            # Alpha blending
            for k in range(3):
                final_color[k] += s['color'][k] * alpha_i * accumulated_transmittance
            accumulated_transmittance *= (1.0 - alpha_i)

        results[pid] = final_color
    return results
```

## Subtopics

### Cache-Sorting
Cache-Sorting is a variant that maintains sorted order of DRK (Deformable Radial Kernel) splats in a cache chain based on depth, used to correct sorting disorders during rendering [S6]. It operates on a limited-size cache with a length evaluated at 8 [S6]. If the cache is empty and the new splat is invalid, it returns a finish code [S6]. If the cache is empty and the new splat is valid, it initializes the cache [S6]. If the new splat is invalid, it pops the splat from the head and returns its index [S6]. If the cache is full, it marks the head splat to be popped, determines the insertion position by scanning the cache guided by the new splat's depth, adjusts pointers to insert the new splat, and pops the oldest splat if necessary [S6]. Pre-sorting tile-kernel pairs based on nearest distance combined with Cache-Sorting achieves the highest accuracy, while Cache-Sorting alone is less effective [S6]. Backward processing must proceed from front to back to maintain consistency with forward rendering [S6].

## Operating characteristics
*   **Time Complexity:** The hierarchical approach reduces sorting complexity compared to global sorting by only sorting within bins that have discontinuities [S2, unofficial].
*   **Performance:** STP eliminates popping artifacts without sacrificing speed, making it suitable for real-time rendering [S3, unofficial].
*   **Strengths:** Effectively removes temporal popping artifacts; faster than global sorting [S2, unofficial][S3, unofficial].
*   **Limitations:** Requires careful implementation of bin boundaries and discontinuity detection; not directly compatible with Mini-Splatting without fine-tuning [S5].

## Background
Stop-the-pop was introduced by Radl et al. in SIGGRAPH 2024 [S1][S3, unofficial]. It addresses the issue of popping artifacts in 3D Gaussian Splatting caused by the sorting procedure of Gaussians along the ray [S1][S4, unofficial]. The method was developed to improve the visual quality of volume splatting by ensuring consistent depth ordering across frames [S2, unofficial].

## Sources
[S1] From Volume Rendering to 3D Gaussian Splatting: Theory and Applications, https://doi.org/10.1109/sibgrapi67909.2025.11223276, fetched 2026-10-26
[S2] 3D Gaussian Splatting Rasterization: A Survey, https://doi.org/10.20944/preprints202607.0776.v2, fetched 2026-10-26 (unofficial)
[S3] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S4] From Volume Rendering to 3D Gaussian Splatting, https://www.visgraf.impa.br/Data/RefBib/PS_PDF/tutorial-sib2025/tutorial-sib2025.pdf, fetched 2026-10-28 (unofficial)
[S5] Fast and Robust 3D Gaussian Splatting for Virtual Reality, https://doi.org/10.1145/3681756.3697947, fetched 2026-10-30
[S6] Deformable Radial Kernel Splatting, https://doi.org/10.1109/CVPR52734.2025.02004, fetched 2026-10-30

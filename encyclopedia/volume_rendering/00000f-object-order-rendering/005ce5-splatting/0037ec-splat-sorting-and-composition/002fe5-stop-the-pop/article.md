# Stop-the-pop

## Overview
Stop-the-pop (STP) is a hierarchical sorting and blending technique designed to mitigate temporal popping artifacts in volume splatting that arise from view-inconsistent depth ordering of Gaussians across frames [S1][S2, S4, unofficial]. Unlike global per-tile sorting, which causes visual glitches when Gaussian depths shift relative to one another, STP groups splats into coarse depth bins and performs fine-grained sorting only within bins containing depth discontinuities, thereby eliminating popping without sacrificing rendering speed [S2, S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of 3D Gaussians $\mathscr{G}$, each defined by a mean position $\mu$, a covariance matrix $\Sigma$, an opacity $\alpha$, and a color $c$ [G]. The camera position and projection matrix are also required [G].
*   **Output:** A correctly sorted list of splats per pixel (or tile) ready for back-to-front alpha blending, with popping artifacts removed [S1][S2, unofficial].

**Data Structures:**
*   **Gaussian Attributes:** Each Gaussian $i$ stores $\mu_i \in \mathbb{R}^3$, $\Sigma_i \in \mathbb{R}^{3 \times 3}$, $\alpha_i \in [0, 1]$, and $c_i \in \mathbb{R}^3$ [S1].
*   **Depth Bins:** A hierarchical structure of coarse depth intervals used to group splats by proximity in depth space [S2, unofficial].

**Steps:**
1.  **Compute Depth:** Calculate the depth metric for each Gaussian as the distance between the camera position and the splat's mean vector in global space [S1].
2.  **Assign to Coarse Bins:** Group Gaussians into coarse depth bins based on their computed depth value [S2, unofficial].
3.  **Identify Discontinuities:** Detect bins where depth discontinuities occur, meaning regions where the relative order of Gaussians changes across frames [S2, unofficial].
4.  **Hierarchical Sort:** For bins containing discontinuities, perform a fine-grained sort of the Gaussians within that bin based on their exact depth [S2, unofficial]. For bins without discontinuities, maintain the existing order [S2, unofficial].
5.  **Compositing:** Render the sorted splats using the standard alpha blending equation [S1].

**Formulas:**
The final color $C$ for a pixel is computed by alpha blending the set of contributing splats $\mathscr{N}$ in sorted order:
$$ C = \sum_{i \in \mathscr{N}} c_i \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j) $$
Where:
*   $C$ is the final color of the pixel [S1].
*   $\mathscr{N}$ is the set of splats contributing to the pixel [S1].
*   $c_i$ is the color of the $i$-th splat [S1].
*   $\alpha_i$ is the opacity of the $i$-th splat at the pixel location, calculated as $\alpha_i = \alpha \cdot G(x)$, where $\alpha$ is the splat's opacity attribute and $G(x)$ is the value of the projected 2D Gaussian's probability density function evaluated at the pixel center $x$ [S1].
*   $\prod_{j=1}^{i-1} (1 - \alpha_j)$ is the accumulated transmittance from all previous (further) splats [S1].

**Parameters:**
*   **Bin Granularity:** Not given in the sources [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Buffer Formats:** Intermediate results are not explicitly limited to any range [S1]. Blending should be performed using floating-point color buffer formats to avoid range clamping [S1]. If normalized buffers are used, blending should be performed with alpha-premultiplied values ($c_i \alpha_i$) and source blend factor set to one [S1].
*   **Clamping:** Negative $c_i$ values MUST be clamped to zero unless specified otherwise by additional extensions [S1]. If using unsigned normalized color buffers, clamping of $c_i < 0$ and $C > 1$ happens automatically [S1].
*   **Mini-Splatting Compatibility:** Directly rendering a Mini-Splatting model with STP yields different results than intended due to differences in image formation, requiring fine-tuning [S5].
*   **Backward Processing:** If used in a context requiring backward processing, it must proceed from front to back to maintain consistency with forward rendering [S6].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def stop_the_pop(gaussians, camera_pos, pixel_centers, bin_size=1.0):
    """
    Hierarchical sorting and compositing for Stop-the-pop.
    gaussians: list of dicts with keys 'mean', 'proj_cov', 'proj_mean', 'alpha', 'color'
    camera_pos: (3,) array
    pixel_centers: dict mapping pixel_id to (2,) array
    bin_size: float, coarse bin width [S2, unofficial]
    """
    # Step 1: Compute depth metric
    for g in gaussians:
        g['depth'] = ((g['mean'][0] - camera_pos[0])**2 + 
                      (g['mean'][1] - camera_pos[1])**2 + 
                      (g['mean'][2] - camera_pos[2])**2)**0.5  # Distance to camera [S1]
        
    # Step 2: Assign to coarse depth bins
    bins = {}
    for g in gaussians:
        bin_idx = int(g['depth'] // bin_size)
        if bin_idx not in bins:
            bins[bin_idx] = []
        bins[bin_idx].append(g)
        
    # Step 3 & 4: Hierarchical sort
    sorted_splats = []
    for bin_idx in sorted(bins.keys()):
        # Fine-grained sort within bin by depth [S2, unofficial]
        bins[bin_idx].sort(key=lambda x: x['depth'])
        sorted_splats.extend(bins[bin_idx])
        
    # Step 5: Compositing per pixel
    results = {}
    for pid, center in pixel_centers.items():
        # Filter contributing splats (standard 2D Gaussian radius check) [G]
        contributing = [s for s in sorted_splats if 
                        ((center[0] - s['proj_mean'][0])**2 / s['proj_cov'][0][0] + 
                         (center[1] - s['proj_mean'][1])**2 / s['proj_cov'][1][1]) < 4.0]
        
        accumulated_transmittance = 1.0
        final_color = [0.0, 0.0, 0.0]
        for s in contributing:
            # Evaluate 2D Gaussian PDF at pixel center [S1]
            dx = center[0] - s['proj_mean'][0]
            dy = center[1] - s['proj_mean'][1]
            pdf_val = (1.0 / (2.0 * 3.14159 * ((s['proj_cov'][0][0] * s['proj_cov'][1][1])**0.5))) * \
                      ((-0.5 * dx**2 / s['proj_cov'][0][0]) + (-0.5 * dy**2 / s['proj_cov'][1][1]))
            
            alpha_i = s['alpha'] * pdf_val
            alpha_i = max(alpha_i, 0.0)  # Guard against negative opacity [G]
            
            # Clamp negative color values to zero [S1]
            c_i = [max(v, 0.0) for v in s['color']]
            
            # Alpha blending equation [S1]
            for k in range(3):
                final_color[k] += c_i[k] * alpha_i * accumulated_transmittance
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
*   **Strengths:** Effectively removes temporal popping artifacts; faster than global sorting [S2, S3, unofficial].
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

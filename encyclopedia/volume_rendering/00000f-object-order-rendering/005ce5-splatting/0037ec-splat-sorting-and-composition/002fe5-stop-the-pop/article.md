# Stop-the-pop
## Overview
Stop-the-pop (STP) is a hierarchical sorting technique designed to mitigate temporal popping artifacts in volume splatting, specifically those caused by view-inconsistent depth ordering of Gaussians across frames [S1][S2, unofficial][S4, unofficial]. Unlike global per-tile sorting, which suffers from jitter when Gaussian depths shift relative to one another, STP groups primitives into coarse depth bins and performs sorting only within bins that contain depth discontinuities [S2, unofficial]. This approach eliminates visible popping without sacrificing the performance benefits of hardware-accelerated rasterization [S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of transformed Gaussian primitives projected onto a 2D image plane, organized into tiles [G].
*   **Output:** A correctly ordered list of splats per tile/pixel for front-to-back compositing, free from temporal popping artifacts [G].

**Data Structures:**
*   **Gaussian Primitives:** Each Gaussian $k$ is defined by its 3D mean, covariance, opacity, and color, consistent with standard 3D Gaussian Splatting representations [G].
*   **Depth Bins:** A hierarchical structure of coarse depth intervals used to group Gaussians based on their projected depth [S2, unofficial].
*   **Tile Data:** Each tile contains a list of Gaussians that intersect its screen-space footprint [G].

**Steps:**
1.  **Projection:** Transform each Gaussian from 3D world space to screen space and compute its 2D footprint [G].
2.  **Tile Assignment:** Assign each Gaussian to the tiles it overlaps based on its projected 2D footprint [G].
3.  **Depth Binning:** For each tile, group the assigned Gaussians into coarse depth bins based on their projected depth $z_k$ [S2, unofficial].
4.  **Discontinuity Detection:** Identify bins that contain depth discontinuities, which occur when the relative depth order of Gaussians changes between frames [S2, unofficial].
5.  **Hierarchical Sorting:** For bins without discontinuities, maintain the existing order or use a fast approximation (e.g., pre-sorting by nearest distance) [S2, unofficial][S6]. For bins with discontinuities, perform a precise sort of the Gaussians within that bin based on their depth [S2, unofficial].
6.  **Compositing:** Render the sorted Gaussians in front-to-back order using alpha blending [S1][S2, unofficial].

**Formulas:**
The method uses standard Gaussian splatting projection and front-to-back alpha blending equations defined in the parent article [G].

**Parameters:**
*   **Bin Granularity:** The sources specify "coarse" bins but do not give a specific threshold or number of bins [S2, unofficial][G].
*   **Discontinuity Criteria:** The criteria for identifying depth discontinuities are not explicitly quantified in the sources; standard implementations compare the current depth order against the previous frame's order [S2, unofficial][G].

**Edge Cases and Pitfalls:**
*   **Mini-Splatting Compatibility:** Directly rendering a Mini-Splatting model with STP yields different results than intended due to differences in image formation; fine-tuning is required [S5].
*   **Backward Processing:** When using cache-sorting variants, backward processing must proceed from front to back to maintain consistency with forward rendering [S6].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def stop_the_pop_sort(tiles, gaussians, prev_frame_order=None, num_bins=4):
    """
    Sorts Gaussians within tiles using hierarchical depth binning to prevent popping.
    
    Args:
        tiles: List of tile objects, each containing a list of overlapping Gaussians.
        gaussians: List of Gaussian primitives with projected depth z_k.
        prev_frame_order: List of Gaussian indices sorted by depth from the previous frame [G].
        num_bins: Number of coarse depth bins per tile. Not given in sources [G].
        
    Returns:
        Sorted list of Gaussians per tile.
    """
    sorted_tiles = []
    
    for tile in tiles:
        current_gaussians = tile.gaussians
        if not current_gaussians:
            sorted_tiles.append([])
            continue
            
        # Step 1: Group Gaussians into coarse depth bins
        min_z = min(g.z_k for g in current_gaussians)
        max_z = max(g.z_k for g in current_gaussians)
        bin_width = (max_z - min_z) / num_bins if max_z > min_z else 1.0
        bins = [[] for _ in range(num_bins)]
        
        for g in current_gaussians:
            idx = min(int((g.z_k - min_z) / bin_width), num_bins - 1)
            bins[idx].append(g)
        
        sorted_gaussians = []
        
        # Step 2 & 3: Check for discontinuities and sort
        for bin_gaussians in bins:
            if not bin_gaussians:
                continue
                
            # Discontinuity detection: compare current order with previous frame [G]
            has_discontinuity = False
            if prev_frame_order is not None:
                current_indices = [g.idx for g in bin_gaussians]
                prev_indices = [g.idx for g in prev_frame_order if g.idx in current_indices]
                # Check if relative order changed
                for i in range(len(prev_indices) - 1):
                    if current_indices.index(prev_indices[i]) > current_indices.index(prev_indices[i+1]):
                        has_discontinuity = True
                        break
            
            if has_discontinuity:
                # Precise sort within the bin
                bin_gaussians.sort(key=lambda g: g.z_k)
            else:
                # Maintain existing order or use fast approximation [S2, unofficial][S6]
                pass
            
            sorted_gaussians.extend(bin_gaussians)
        
        sorted_tiles.append(sorted_gaussians)
        
    return sorted_tiles
```

## Subtopics

### Cache-Sorting
Cache-Sorting is a variant that maintains the sorted order of DRK (Deformable Radial Kernel) splats in a cache chain based on depth, used to correct sorting disorders during rendering. It is less effective than pre-sorting but can correct most sorting disorders. The cache length is typically evaluated at 8. It requires backward processing to proceed from front to back to maintain consistency with forward rendering. Choose it when pre-sorting is insufficient or as a secondary correction pass. See Cache-Sorting.

## Operating characteristics
*   **Time Complexity:** The hierarchical sorting reduces the sorting complexity compared to global sorting, as sorting is only performed within small bins [S2, unofficial]. The exact complexity is not given, but it is designed to be faster than per-pixel sorting [S3, unofficial].
*   **Memory Complexity:** Requires additional memory for depth bins and cache structures [S2, unofficial][S6].
*   **Performance:** Eliminates popping artifacts without sacrificing speed, making it suitable for real-time rendering [S3, unofficial].
*   **Strengths:** Effective at removing temporal inconsistencies; compatible with hardware-accelerated rasterization [S2, unofficial][S5].
*   **Limitations:** Requires fine-tuning when used with Mini-Splatting [S5]; cache-sorting alone is less effective than pre-sorting [S6].
*   **When to Use:** When temporal popping artifacts are visible due to depth order changes in splatting [G].
*   **When Not to Use:** When using Mini-Splatting without fine-tuning, or when pre-sorting is available and sufficient [S6].

## Background
Stop-the-pop was introduced by Radl et al. in SIGGRAPH 2024 [S3, unofficial]. It addresses the issue of popping artifacts in 3D Gaussian Splatting, which are caused by the sorting procedure of Gaussians along the ray [S1][S4, unofficial]. The method was developed to improve the visual quality of real-time volume rendering by ensuring consistent depth ordering across frames [S2, unofficial].

## Sources
[S1] From Volume Rendering to 3D Gaussian Splatting: Theory and Applications, https://doi.org/10.1109/sibgrapi67909.2025.11223276, fetched 2026-10-26
[S2] 3D Gaussian Splatting Rasterization: A Survey, https://doi.org/10.20944/preprints202607.0776.v2, fetched 2026-10-26 (unofficial)
[S3] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S4] From Volume Rendering to 3D Gaussian Splatting, https://www.visgraf.impa.br/Data/RefBib/PS_PDF/tutorial-sib2025/tutorial-sib2025.pdf, fetched 2026-10-28 (unofficial)
[S5] Fast and Robust 3D Gaussian Splatting for Virtual Reality, https://doi.org/10.1145/3681756.3697947, fetched 2026-10-30
[S6] Deformable Radial Kernel Splatting, https://doi.org/10.1109/CVPR52734.2025.02004, fetched 2026-10-30

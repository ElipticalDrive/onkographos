# Hybrid Grids

Also called: Hybrid kd-tree/Uniform Grid with Global Macro Cell Grid

## Overview
Hybrid Grids is a ray-traversal acceleration strategy for sparse volume rendering that combines a shallow k-d tree for coarse traversal with a global uniform grid of macro cells for fine-grained empty space skipping [S1, unofficial]. It solves the trade-off between the high construction cost of deep k-d trees and the limited empty-space skipping granularity of shallow trees [S1, unofficial]. Unlike the standard outer-loop approach (which renders blocks via separate shader calls) or pure deep k-d trees, Hybrid Grids performs full ray traversal to a leaf node and then uses the global grid to skip empty regions within that leaf, offering better rendering performance for large datasets or volumes with internal empty holes [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Sparse volume data; k-d tree construction parameters (originally using $32^3$ macro cells).
*   **Output:** A hybrid data structure consisting of a shallow k-d tree and a global uniform grid; rendered image.

**Data Structures:**
1.  **Shallow k-d Tree:** Built using Spatial Volume Traversal (SVT) nodes. Each SVT acts as a macro cell storing occupancy information for its volumetric region. The tree is kept shallow to minimize construction time [S1, unofficial].
2.  **Global Grid:** A uniform grid derived from the SVT occupancy data. It is resampled to a fixed macro cell size of $16^3$ [S1, unofficial]. The grid stores binary occupancy flags (empty/non-empty) for each cell. Construction overhead is negligible as it derives directly from SVT data [S1, unofficial].

**Steps:**
1.  **Construction:**
    1.  Build a shallow k-d tree using the standard SVT algorithm with an initial macro cell size of $32^3$ [S1, unofficial].
    2.  Extract occupancy information from the SVT nodes.
    3.  Resample this occupancy data into a global uniform grid with a macro cell size of $16^3$ [S1, unofficial]. This resampling is performed in constant time relative to the number of SVTs [S1, unofficial].
2.  **Ray Traversal (Per Ray):**
    1.  Initialize ray parameters $(origin, direction, t_{min}, t_{max})$ [G].
    2.  Traverse the shallow k-d tree using standard ray-triangle or ray-node intersection tests.
    3.  Continue traversal until a k-d tree leaf node is reached [S1, unofficial].
    4.  Upon reaching the leaf, switch to the global grid for empty space skipping:
        a.  Calculate the ray's entry and exit points within the leaf's bounding volume.
        b.  Iterate through the global grid cells intersected by the ray segment within the leaf.
        c.  For each cell, check the occupancy flag.
        d.  If the cell is empty, skip to the next cell intersection point.
        e.  If the cell is non-empty, perform detailed volume rendering (e.g., ray marching) within that cell [S1, unofficial].

**Parameters:**
*   **Global Grid Macro Cell Size:** $16^3$ [S1, unofficial]. This was found to outperform the original $32^3$ size used in k-d tree construction [S1, unofficial].
*   **k-d Tree Depth:** Shallow (number of leaves is small) [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** The transition from k-d tree traversal to grid-based skipping must handle boundary cases where the ray exits a k-d tree node exactly at a grid cell boundary.
*   **Memory:** The global grid adds memory overhead proportional to the volume extent divided by $(16^3)$, which is manageable for datasets near texture memory limits [S1, unofficial].

## Subtopics

### [Core Space Renderer](21087-core-space-renderer.md)
A hierarchical method for biological compartments using a coarse uniform core grid for culling and fine structures for molecular data. It differs by focusing on proxy geometry unions of prisms rather than sparse volume data.

### [Shell Space Renderer](link-to-shell-space)
(Not provided in source, but mentioned as sibling in Subtopics note). Uses triangular prisms for exterior rendering [S1, unofficial].

## Operating characteristics
*   **Time Complexity:**
    *   **Construction:** Same as shallow k-d trees [S1, unofficial]. Significantly faster than deep k-d trees [S1, unofficial].
    *   **Rendering:** Full ray traversal to leaf + grid skipping. Outperforms outer-loop approaches for deep trees and large datasets [S1, unofficial].
*   **Memory Complexity:** Low overhead for the global grid as it is derived from SVT data [S1, unofficial].
*   **Performance:** Benchmarked on NVIDIA Titan V with 12 GB GDDR memory [S1, unofficial].
*   **Strengths:** Effective for large datasets (near texture memory limits) and volumes with internal empty spaces [S1, unofficial].
*   **Limitations:** Higher construction time than shallow trees alone (though same as shallow k-d trees, the grid adds negligible cost) [S1, unofficial]. Not as effective as deep trees for simple empty-space skipping without the grid refinement.

## Background
The method was proposed in [ZML19] (cited in [S1, unofficial]) as an alternative to the outer-loop block rendering approach and deep k-d trees. It was implemented in the Virvo volume rendering library [SWWL01] and tested using the Visionaray library [ZWL17] [S1, unofficial]. The test system used an Intel Xeon Gold 5122 CPU and NVIDIA Titan V GPU [S1, unofficial].

## Sources
[S1] Comparing Hierarchical Data Structures for Sparse Volume Rendering with Empty Space Skipping, https://doi.org/10.36227/techrxiv.11416422.v1, fetched 2026-10-24 (unofficial)

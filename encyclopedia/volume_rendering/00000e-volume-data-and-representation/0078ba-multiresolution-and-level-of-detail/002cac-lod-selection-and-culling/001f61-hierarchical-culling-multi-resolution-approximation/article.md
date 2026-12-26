# Hierarchical Culling & Multi-resolution Approximation

Also called: Multi-resolution volume hierarchy, Visibility hierarchy

## Overview
This method accelerates volume rendering by organizing data into a spatial hierarchy and utilizing two key optimizations: frustum culling to discard invisible subregions and multi-resolution approximation to render visible areas at varying fidelity [S1][S2, unofficial]. It builds on the shared principles of [LOD Selection and Culling](5338-lod-selection-and-culling.md) by explicitly coupling visibility testing with resolution selection to balance interactive exploration speed against final image quality [G].

## How it works
**Inputs and Outputs:**
*   **Input:** A volumetric dataset, a view frustum defined by the camera position and orientation, and a scale factor $s$ controlling the zoom level [S1].
*   **Output:** A rendered image, either high-quality (full resolution) or approximated (multi-resolution) depending on the selected LOD [S1].

**Data Structures:**
The method relies on a hierarchical structure partitioning the volume domain [S1]. While the specific implementation (octree vs. bricks) varies, the structure must support bounding volume tests for subregions [S1][S2, unofficial] and access to multiple resolution levels for each region [S1]. Exact bit-packing or field layout of the hierarchy nodes is not given in the sources.

**Algorithm Steps:**
1.  **Build Hierarchy:** Construct a hierarchy of the volume data by partitioning the space into subregions and generating coarser approximations for each region [S1].
2.  **Frustum Test:** For each subregion in the hierarchy, test its bounding volume against the view frustum [S1][S2, unofficial].
3.  **Cull Invisible:** If a subregion is fully outside the view frustum, discard it entirely to prevent memory transfer and generation for invisible data [S1][S2, unofficial].
4.  **Select Resolution:** If the subregion is visible, determine the appropriate resolution level [S1]. Use full resolution for final image rendering, or an approximated version via hardware-assisted cell projection for exploration [S1].
5.  **Render:** Render the visible subregions using the selected resolution, applying the scanline algorithm for high-quality rendering of individual cells or hardware-assisted projection for approximation [S1].

**Formulas and Parameters:**
*   **Scale Factor ($s$):** Controls the zoom level [S1]. Typical tested range: $1.0$ to $5.16$ [S1]. Scales of $256$ and larger are required to view these volumes effectively [S1]. At $s=1$, the hierarchy is slightly slower than non-hierarchical rendering; at $s=256$, rendering is approximately twice as fast [S1].
*   **Resolution Scaling:** The new resolution $N_{\text{new}}$ relates to the previous resolution $N_{\text{prev}}$ by $N_{\text{new}} = s \times N_{\text{prev}}$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_hierarchical_volume(volume_hierarchy, camera, scale_factor, is_exploration):
    # Step 1: Hierarchy is assumed pre-built [S1]
    # Step 2 & 3: Frustum Culling
    visible_regions = []
    for region in volume_hierarchy:
        if region.bounding_volume.intersects(camera.frustum):
            visible_regions.append(region)
        # Else: discard region entirely [S1]

    # Step 4 & 5: Resolution Selection and Rendering
    image = initialize_image_buffer()

    for region in visible_regions:
        if is_exploration:
            resolution_data = region.coarse_approximation
            hardware_assisted_cell_projection(image, region, resolution_data)
        else:
            resolution_data = region.full_resolution
            scanline_algorithm(image, region, resolution_data)

    return image

def initialize_image_buffer():
    # Allocate and zero-initialize the output image buffer [G]
    return []

def hardware_assisted_cell_projection(image, region, resolution_data):
    # Project cells to screen coordinates and blend into image buffer [G]
    # Sources do not provide implementation details for this step [G].
    pass

def scanline_algorithm(image, region, resolution_data):
    # Trace rays through cells at full resolution and accumulate color [G]
    # Sources do not provide implementation details for this step [G].
    pass
```

**Edge Cases and Pitfalls:**
*   **Low Scale Performance:** At low zoom levels (e.g., scale 1), the overhead of the hierarchy may make it slightly slower than non-hierarchical rendering [S1].
*   **Occlusion:** Frustum culling only removes elements outside the view volume and does not handle occlusion by closer voxels, which remains a difficult problem in volumetric rendering [S2, unofficial].

## Subtopics

### [Coarse Floor Rendering](5760-coarse-floor-rendering.md)
Coarse Floor Rendering prevents scene flicker during chunk plan swaps in hierarchical volume rendering by rendering the coarsest pyramid level as a continuous whole-volume floor behind the active octree. Unlike previous implementations where unmatched bricks were synchronously destroyed and revealed the scene background, this method ensures no brick draws nothing while waiting for re-stream, providing continuous coverage.

### [Projected Size LOD with Frustum Culling](6995-projected-size-lod-with-frustum-culling.md)
This method selects the Level of Detail (LOD) for hierarchical volume data by combining view frustum culling with a projected size threshold to limit geometric complexity. It solves the problem of excessive triangle counts at leaf levels of a cell hierarchy by pruning cells that are either outside the view frustum or too small to contribute meaningfully to the screen image. It sets itself apart from its siblings, such as [Coarse Floor Rendering](5760-coarse-floor-rendering.md), by dynamically adjusting the minimum projected size threshold based on frame timing to maintain a target framerate, rather than relying on a static user-defined constant.

### Frustum Culling for Volumetric Data
Frustum culling eliminates elements outside the view frustum to save memory transfer and generation, performed hierarchically on the data structure before data generation and transfer [S2, unofficial]. Unlike surface rendering where culling is for rendering economy, here it is crucial for memory transfer and space savings because volumetric data sizes are very large (e.g., $256^3$ voxels at 32-bit is 65MB, $512^3$ is 500MB) [S2, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
*   **Time:** The hierarchy provides significant speedups only when zoomed in considerably [S1]. For example, on the Lockheed fighter dataset, rendering every cell with the scanline algorithm took over 3 minutes, while using the hierarchy to draw an approximated version took less than 3 seconds [S1].
*   **Scaling:** At a scale of 256, the hierarchical method is about twice as fast as non-hierarchical rendering. At scale 1, it is slightly slower [S1].

**Strengths and Limitations:**
*   **Strengths:** Significant performance gains for interactive exploration of large volumes; effective reduction of memory transfer for invisible data [S1][S2, unofficial].
*   **Limitations:** Overhead at low zoom levels; frustum culling does not handle occlusion by closer voxels [S1][S2, unofficial].

**When to Use:**
*   Use for interactive exploration of large volumetric datasets where frame rate is critical [S1].
*   Use when memory bandwidth is a bottleneck, as frustum culling reduces data transfer [S2, unofficial].

**When Not to Use:**
*   Avoid for final high-quality rendering at low zoom levels where the hierarchy overhead may degrade performance [S1].
*   Avoid when occlusion culling is required, as frustum culling only removes elements outside the view volume and does not handle occlusion by closer voxels [S2, unofficial].

## Background
This method originates from early work on hierarchical and parallelizable direct volume rendering for irregular and multiple grids [S1]. It was developed to address the computational costs of rendering large volumetric datasets, leveraging spatial hierarchies to enable multi-resolution approximation and visibility culling [S1]. The approach has been further discussed in the context of interactive exploration of extended procedural volumes, emphasizing the importance of hierarchical frustum culling for memory management [S2, unofficial].

## Sources
[S1] Hierarchical and parallelizable direct volume rendering for irregular and multiple grids, https://doi.org/10.1109/visual.1996.567606, fetched 2026-10-24
[S2] Représentation et algorithmes pour l'exploration interactive de volumes procéduraux étendus et détaillés, https://inria.hal.science/inria-00598406v1, fetched 2026-10-26 (unofficial)

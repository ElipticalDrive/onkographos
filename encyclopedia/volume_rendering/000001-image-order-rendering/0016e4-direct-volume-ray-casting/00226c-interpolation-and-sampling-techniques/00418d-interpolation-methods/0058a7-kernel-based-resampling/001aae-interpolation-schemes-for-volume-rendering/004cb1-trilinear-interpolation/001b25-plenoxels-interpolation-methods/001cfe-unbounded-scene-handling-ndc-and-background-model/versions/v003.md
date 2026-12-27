# Unbounded Scene Handling (NDC and Background Model)
Also called: Background Spheres, NDC and Background Model

## Overview
This method extends Plenoxels to real, unbounded scenes, both forward-facing and 360° [S1][S2, unofficial]. For forward-facing scenes, it uses normalized device coordinates (NDC) for the sparse voxel grid structure [S1][S2, unofficial]. For 360° scenes, it augments the sparse voxel grid foreground with a multisphere image (MSI) background model to represent distant geometry [S1][S2, unofficial].

## How it works
The method adapts the discrete voxel representation based on the scene type.

### Inputs and Outputs
*   **Inputs:** Camera poses, image observations, and scene classification (forward-facing or 360°) [S1][S2, unofficial].
*   **Outputs:** Radiance and density fields reconstructed from a sparse voxel grid (foreground) and, for 360° scenes, multisphere layers (background) [S1][S2, unofficial].

### Data Structures
1.  **Foreground Voxel Grid:** A sparse 3D grid storing learned voxel colors and opacities [S1] or densities [S2, unofficial].
    *   **Forward-facing:** Coordinates are mapped to NDC space [S1][S2, unofficial].
    *   **360°:** Coordinates remain in standard Euclidean space, with the background handled separately [S1][S2, unofficial].
2.  **Multisphere Image (MSI) Layers (360° only):**
    *   Consists of 64 concentric spheres [S1][S2, unofficial].
    *   Each sphere stores a 2D voxel grid indexed by spherical angles $\theta$ and $\phi$ via equirectangular projection [S1][S2, unofficial].
    *   **Storage:** Only RGB channels (zero-order SH) are stored to conserve memory [S1][S2, unofficial].
    *   **Sparsity:** Layers are stored sparsely using opacity thresholding [S1] or density thresholding [S2, unofficial].

### Steps
1.  **Scene Classification:** Determine if the scene is forward-facing or 360° [S1][S2, unofficial].
2.  **Coordinate Transformation:**
    *   **If Forward-Facing:** Use normalized device coordinates (NDC) for the sparse voxel grid structure, as defined in the original NeRF paper [S1][S2, unofficial].
    *   **If 360°:** Keep coordinates in standard Euclidean space for the foreground [S1][S2, unofficial].
3.  **Background Model Construction (360° only):**
    *   Pre-scale the inner scene so it is approximately contained within the unit sphere [S1][S2, unofficial].
    *   Place 64 spheres linearly in inverse radius from $r=1$ to $r=\infty$ [S1][S2, unofficial].
    *   For each sphere, voxels are indexed by spherical angles $\theta$ and $\phi$ using an equirectangular projection [S1][S2, unofficial].
    *   Learn voxel colors (RGB) and opacities for each sphere layer using trilinear interpolation within and between spheres [S1][S2, unofficial].
4.  **Rendering:**
    *   For each pixel, cast a ray [G].
    *   If the ray intersects the foreground voxel grid, sample radiance and density using trilinear interpolation [S1][S2, unofficial].
    *   For 360° scenes, the background model augments the foreground representation [S1][S2, unofficial].
    *   Voxels are warped into spheres using equirectangular projection, indexing over angles $\theta$ and $\phi$ [S1][S2, unofficial].
    *   Trilinear interpolation is applied within and between spheres to reconstruct the continuous radiance field [S1][S2, unofficial].

### Parameters
*   **Number of Background Spheres:** 64 [S1][S2, unofficial].
*   **Radius Distribution:** Linear in inverse radius from 1 to $\infty$ [S1][S2, unofficial].
*   **Color Representation:** RGB only (zero-order SH) [S1][S2, unofficial].
*   **Sparsity Threshold:** Opacity thresholding [S1] or density thresholding [S2, unofficial] is used to prune empty background layers.

### Edge Cases and Pitfalls
*   **Precision:** The inner scene is pre-scaled to be approximately contained in the unit sphere to align with the background sphere placement starting at radius 1 [S1][S2, unofficial].
*   **Memory:** Storing 64 spheres is memory-intensive, requiring sparsity pruning and zero-order SH storage to remain feasible [S1][S2, unofficial].
*   **Coordinate System:** NDC coordinates are used exclusively for forward-facing scenes [S1][S2, unofficial].

## Subtopics

### Plenoxel Unbounded Scene Handling
Handles unbounded scenes by distinguishing between forward-facing and 360° configurations [S1][S2, unofficial]. Forward-facing scenes use NDC coordinates for the sparse voxel grid [S1][S2, unofficial]. 360° scenes augment the foreground with a multisphere image (MSI) background model using 64 spheres linearly spaced in inverse radius from 1 to $\infty$, with voxels warped via equirectangular projection [S1][S2, unofficial]. Colors are stored as RGB (zero-order SH) and layers are pruned using opacity thresholding [S1] or density thresholding [S2, unofficial].

## Operating characteristics
*   **Memory:** Memory consumption is mitigated by storing only RGB channels (zero-order SH) and pruning layers via opacity thresholding [S1] or density thresholding [S2, unofficial].
*   **Strengths:** Enables training on real, unbounded scenes, both forward-facing and 360°, without requiring manual bounding box estimation [S1][S2, unofficial].
*   **Configuration Requirement:** The method requires explicit scene classification to select between NDC (forward-facing) and MSI (360°) coordinate systems [S1][S2, unofficial].

## Background
Introduced in the Plenoxels paper (Fridovich-Keil et al., 2022) to extend radiance fields without neural networks to real, unbounded scenes [S1][S2, unofficial]. It adapts the NDC coordinate system from the original NeRF paper [S1][S2, unofficial] and employs a multisphere background model similar to NeRF++ [S1].

## Sources
[S1] Plenoxels: Radiance Fields without Neural Networks, https://doi.org/10.1109/cvpr52688.2022.00542, fetched 2026-10-26
[S2] CVPR 2022 Open Access Repository, https://openaccess.thecvf.com/content/CVPR2022/html/Fridovich-Keil_Plenoxels_Radiance_Fields_Without_Neural_Networks_CVPR_2022_paper.html, fetched 2026-10-27 (unofficial)

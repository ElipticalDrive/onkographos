# Spatially Encoded Radiance Fields

Also called: Sparse Radiance Fields, Voxel-based NeRF

## Overview
Spatially Encoded Radiance Fields (SERF) simplify the implicit radiance function by spatially decomposing it into smaller functions to reduce the computational complexity load on the Multi-Layer Perceptron (MLP) [S1]. By storing feature vectors in a 3D voxel grid, the method divides volumetric model information into local batches, allowing equal or higher rendering quality than coordinate-based NeRF with a smaller or faster-decoding MLP [S1]. It sets itself apart from standard NeRF by replacing the heavy coordinate-to-color mapping with a lookup-and-decode pipeline, and from sibling sparse methods by explicitly defining the grid-based feature storage mechanism that enables this acceleration [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** 3D voxel grids for density and features, plus a decoder network [S1, S2].
*   **Output:** Rendered color values $\mathbf{c}$ for sampled points along camera rays [S2].

**Data Structures:**
1.  **Density Volume Grid ($\mathbf{V}_\sigma$):** A 3D tensor $\mathbb{R}^{H \times W \times D}$ storing volume density $\sigma$ [S2].
2.  **Feature Volume Grid ($\mathbf{V}_a$):** A 3D tensor storing latent feature vectors $f$ [S2].
3.  **Decoder Network ($S_\Theta$):** A small MLP that takes the interpolated feature vector as input and outputs the final color $\mathbf{c}$ [S2].

**Steps:**
1.  **Grid Initialization:** Initialize $\mathbf{V}_\sigma$ and $\mathbf{V}_a$ with learnable parameters [G].
2.  **Query Point Sampling:** For a ray passing through the scene, sample points $\mathbf{x}$ along the ray [S1].
3.  **Feature Interpolation:** Retrieve the feature vector $f$ and density $\sigma$ at $\mathbf{x}$ from the grids using the interpolation function $\text{interp}$ [S2].
4.  **Color Decoding:** Pass the interpolated feature vector through the decoder MLP $S_\Theta$ to predict the view-dependent color $\mathbf{c}$ [S2].
5.  **Volume Rendering:** Combine $\sigma(\mathbf{x})$ and $\mathbf{c}(\mathbf{x})$ via standard volume rendering integration to synthesize pixel colors [S1, S2].
6.  **Optimization:** The grids and decoder are trained jointly to optimize the scene representation [S1, S2].

**Formulas:**
*   Feature query: $f(\mathbf{x}) = \text{interp}(\mathbf{x}, \mathbf{V}_a)$ [S2].
*   Density query: $\sigma(\mathbf{x}) = \text{interp}(\mathbf{x}, \mathbf{V}_\sigma)$ [S2].
*   Color decoding: $\mathbf{c}(\mathbf{x}) = S_\Theta(\text{interp}(\mathbf{x}, \mathbf{V}_a))$ [S2].
*   All symbols: $\mathbf{x}$ is the 3D query coordinate, $\mathbf{V}_\sigma$ and $\mathbf{V}_a$ are the density and feature grids, $S_\Theta$ is the decoder MLP, and $\text{interp}$ is the differentiable interpolation operator [S2].

**Parameters:**
*   Grid Resolution ($H, W, D$): Not given in the sources [G].
*   Feature Dimension ($F$): Not given in the sources [G].
*   Decoder Size: Typically smaller than standard NeRF MLPs due to the pre-computed features [S1].

**Edge Cases and Pitfalls:**
*   **Boundary Conditions:** Points outside the grid bounds must be handled (e.g., clamping or treating as transparent) [G].

## Subtopics

### [Coarse-Fine Dynamic Radiance Field](21720-coarse-fine-dynamic-radiance-field.md)
A method for novel view synthesis of dynamic human heads that combines a discrete 3D voxel grid for efficient geometry estimation with a continuous MLP for high-frequency radiance modeling. It differs from standard NeRF by conditioning the continuous scene function on spatially-varying local animation codes retrieved from the voxel grid, and from Neural Volumes by using a hybrid coarse-fine representation to avoid the cubic memory complexity of a single high-resolution warped voxel grid. Choose this for dynamic human head synthesis. [Coarse-Fine Dynamic Radiance Field](21720-coarse-fine-dynamic-radiance-field.md)

### Efficient EndoNeRF scene representation
A voxel-grids-based scene representation that replaces coordinate-based MLPs with explicit density and feature volume grids to accelerate optimization, combined with a canonical field and time-dependent deformation field for dynamic surgical scenes [S2]. The dynamic scene at time $t$ is modeled by warping a canonical radiance field (represented by $\mathbf{V}_\sigma$ and $\mathbf{V}_a$) with a time-dependent deformation field [S2]. The deformation field is modeled using decomposed 4D motion fields and a 3-layer MLP that maps a spatial-temporal coordinate $(\mathbf{x}, t)$ to a deformation offset $\Delta \mathbf{x}$ [S2]. Choose this for dynamic endoscopic/surgical video reconstruction [S2].

## Operating characteristics
*   **Time Complexity:** Faster inference and optimization than coordinate-based NeRF because the MLP is smaller and operates on lower-dimensional feature vectors rather than raw coordinates [S1, S2].
*   **Memory Complexity:** Scales with the number of voxels. Dense grids are $O(H \times W \times D)$ [G]. Feature vectors can be stored in sparse voxel grids [S1].
*   **Strengths:** Reduced MLP complexity; faster optimization and rendering [S1, S2].
*   **Limitations:** Memory intensive for high-resolution dense grids [G]. Interpolation may smooth out fine details compared to pure MLP representations [G].
*   **When to use:** When training speed and inference latency are critical, and the scene can be adequately represented by a voxel grid [S1].
*   **When not to use:** For scenes with extremely high-frequency details that cannot be captured by the grid resolution [G].

## Background
The concept of spatially decomposing the radiance function to reduce MLP complexity was demonstrated by Yu et al. [S1]. Müller et al. developed Instant-NeRF, a multi-resolution feature voxel grid implementation [S1]. The approach addresses the slow inference speed of standard NeRF MLPs [S1]. Efficient EndoNeRF extends this to dynamic surgical scenes using canonical fields and deformation fields [S2].

## Sources
[S1] ADVANCEMENTS IN RADIANCE FIELD TECHNIQUES FOR VOLUMETRIC VIDEO GENERATION: A TECHNICAL OVERVIEW, https://hal.science/hal-05049100v1, fetched 2026-10-26
[S2] Efficient EndoNeRF reconstruction and its application for data-driven surgical simulation., https://doi.org/10.1007/s11548-024-03114-1, fetched 2026-10-26

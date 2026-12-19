# Volume Encoding Gaussians
Also called: Transfer Function-Agnostic 3D Gaussians for Volume Rendering

## Overview
Volume Encoding Gaussians adapts 3D Gaussian Splatting for volume data visualization by decoupling geometric representation from material appearance [S1, unofficial]. It removes the standard view-dependent color and opacity attributes, training only scalar density values to enable interactive, transfer-function-agnostic rendering post-training [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of $M$ 3D Gaussians $\mathcal{G} = \{G_i\}_{i=1}^M$ with position $\mathbf{p}_i$, rotation $\mathbf{R}_i$, and scale $\mathbf{S}_i$ [G]. Training images and camera poses [S1, unofficial].
*   **Output:** A rendered scalar volume image and a set of scalar density values $\{\alpha_i\}_{i=1}^M$ associated with each Gaussian [S1, unofficial].

**Data Structures:**
*   Each Gaussian $G_i$ stores a single scalar attribute: density $\alpha_i \in \mathbb{R}$ [S1, unofficial].
*   Standard color $\mathbf{c}_i$ and opacity $\sigma_i$ attributes are removed or ignored [S1, unofficial].

**Steps:**
1.  **Initialization:** Initialize Gaussians using the same strategy as [3D Gaussian Splatting](2812-3d-gaussian-splatting.md) (e.g., from point clouds or NeRF initialization) [G]. Set initial density $\alpha_i$ to a small positive value [G].
2.  **Projection:** Compute the projected 2D covariance $\mathbf{\hat{\Sigma}}_i$ for each Gaussian in screen space using the Jacobian $J$ and extrinsic rotation $W$:
    $$ \mathbf{\hat{\Sigma}}_i = J W \mathbf{\Sigma}_i W^T J^T $$
    [G]
3.  **Rasterization:** Sort Gaussians by depth [G]. For each pixel, accumulate contributions from overlapping Gaussians [G]. Unlike standard alpha blending which uses per-Gaussian opacity $\sigma_i$, this method accumulates scalar density values [S1, unofficial]. The contribution of Gaussian $i$ to a pixel is weighted by its 2D Gaussian probability density function evaluated at the pixel center, scaled by its density $\alpha_i$ [G].
4.  **Rendering:** The final pixel color is not computed directly from $\alpha_i$ [S1, unofficial]. Instead, the accumulated density field is rendered as a grayscale or scalar volume [S1, unofficial].
5.  **Transfer Function Application:** After training, a user-defined transfer function $T(\cdot)$ maps the accumulated scalar density values to RGBA colors for display [S1, unofficial]. This step is performed interactively and is not part of the training loss [S1, unofficial].
6.  **Optimization:** The loss function typically compares the rendered scalar volume (or a derived visualization) against ground truth volume slices or projections [G]. The gradients update $\mathbf{p}_i, \mathbf{R}_i, \mathbf{S}_i$ and $\alpha_i$ [G].

**Parameters:**
*   Density learning rate: Not given in the sources.
*   Transfer Function: User-defined, applied post-training [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Degenerate Input:** If the input data has no density variation, Gaussians may collapse [G]. Ensure initial density values are non-zero and distinct where data exists [G].
*   **Precision:** Scalar accumulation may suffer from precision loss if density values vary widely [G]. Normalize densities if necessary [G].

## Subtopics

### [GVGEN](8091-gvgen.md)
GVGEN is a method for 3D generation that operates in 3D space using a 3D Gaussian volume representation. It is distinguished from sibling methods like GaussianCube, which converts a constant number of Gaussians into a voxelized representation via optimal transport, by maintaining a direct 3D Gaussian volume structure.

## Operating characteristics
*   **Time Complexity:** Similar to [3D Gaussian Splatting](2812-3d-gaussian-splatting.md) for rasterization, $O(M)$ per pixel where $M$ is the number of overlapping Gaussians [G].
*   **Memory Complexity:** Reduced compared to standard 3DGS as color and opacity attributes are removed, storing only scalar density [G].
*   **Strengths:** Enables interactive transfer function application without retraining [S1, unofficial]. Efficient for volume visualization [S1, unofficial].
*   **Limitations:** Cannot represent view-dependent effects (e.g., subsurface scattering) directly in the Gaussian attributes [G]. Requires post-processing for colorization [S1, unofficial].
*   **When to use:** Volume data visualization where material properties are defined by transfer functions rather than intrinsic Gaussian colors [S1, unofficial].
*   **When not to use:** Scenes requiring view-dependent appearance or complex lighting interactions within the Gaussian primitives [G].

## Background
Originated from the implementation "VEG: Transfer Function-Agnostic 3D Gaussians for Volume Rendering" [S1, unofficial]. It extends the 3D Gaussian Splatting framework to handle volumetric data by focusing on scalar density representation [S1, unofficial].

## Sources
[S1] ldyken53/VEG, https://github.com/ldyken53/VEG, fetched 2026-10-26 (unofficial)

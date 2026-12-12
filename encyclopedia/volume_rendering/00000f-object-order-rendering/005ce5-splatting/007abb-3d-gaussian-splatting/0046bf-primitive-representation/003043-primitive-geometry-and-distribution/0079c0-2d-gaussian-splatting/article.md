# 2D Gaussian Splatting

Also called: 2D Gaussian Splatting for Geometrically Accurate Radiance Fields, 2D-GS, 2DGS Scene Representation

## Overview
2D Gaussian Splatting (2DGS) is a surface reconstruction technique that replaces the volumetric 3D Gaussian primitives of [3D Gaussian Splatting](6068-3d-gaussian-splatting.md) with oriented 2D planar disks (surfels) to improve spatial localization and recover high-resolution normal maps [S1, S4][S10, unofficial]. It solves the conflict between volumetric radiance representation and thin surfaces, addressing the lack of native surface normals and multi-view depth inconsistency inherent in 3DGS [S4][S12, unofficial]. Unlike 3DGS, which evaluates Gaussian values at the intersection of a pixel ray and a 3D blob leading to inconsistent depth, 2DGS utilizes explicit ray-splat intersection resulting in perspective-correct splatting and view-consistent geometry [S4, S9].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of $N$ calibrated images with known camera poses, and an initial point cloud (e.g., from SfM) providing initial positions for the primitives [S2, unofficial][S4].
*   **Output:** A rendered color image, depth map, and normal map for a target viewpoint, and a set of optimized 2D Gaussian primitives [S4][S11].

**Data Structures:**
Each 2D Gaussian primitive $i$ is defined by the following learnable parameters:
*   **Center:** $\mathbf{p}_k \in \mathbb{R}^3$ (world space position) [S4].
*   **Orientation:** Defined by two orthogonal tangential vectors $\mathbf{t}_u, \mathbf{t}_v \in \mathbb{R}^3$. The primitive normal is $\mathbf{t}_w = \mathbf{t}_u \times \mathbf{t}_v$ [S4]. The rotation matrix is $\mathbf{R} = [\mathbf{t}_u, \mathbf{t}_v, \mathbf{t}_w]$ [S4].
*   **Scale:** A 2D scaling vector $\mathbf{S} = (s_u, s_v) \in \mathbb{R}^2$ controlling the variance along the tangent directions [S4].
*   **Opacity:** A scalar $\alpha_i \in \mathbb{R}$ [S2, unofficial][S4].
*   **Appearance:** View-dependent color $c_i$ parameterized by Spherical Harmonics (SH) coefficients, identical to 3DGS [S4].

The homogeneous transformation matrix $\mathbf{H} \in \mathbb{R}^{4 \times 4}$ maps local coordinates $(u, v)$ to world space:
$$
\mathbf{H} = \begin{bmatrix} s_u \mathbf{t}_u & s_v \mathbf{t}_v & \mathbf{0} & \mathbf{p}_k \\ 0 & 0 & 0 & 1 \end{bmatrix} = \begin{bmatrix} \mathbf{R}\mathbf{S} & \mathbf{p}_k \\ \mathbf{0} & 1 \end{bmatrix}
$$
where the last column of $\mathbf{R}\mathbf{S}$ is zero because the primitive has zero thickness [S4].

**Rendering Pipeline:**

1.  **Bounding Box and Sorting:** Compute the screen-space bounding box for each 2D Gaussian primitive [S4]. Sort all primitives by the depth of their center $\mathbf{p}_k$ and organize them into tiles based on their bounding boxes [S4].
2.  **Ray-Splat Intersection:** For each pixel $(x, y)$ in a tile, determine the intersection with each 2D Gaussian primitive in sorted order [S3][S4].
    *   Define the combined world-to-screen transformation matrix $\mathbf{W} \in \mathbb{R}^{4 \times 4}$ [S4].
    *   Parameterize the ray passing through pixel $(x, y)$ as the intersection of two orthogonal planes in homogeneous coordinates:
        $$ \mathbf{h}_x = (-1, 0, 0, x)^T, \quad \mathbf{h}_y = (0, -1, 0, y)^T $$
    *   Transform these planes into the local $uv$-coordinate system of the primitive using the transpose of the transformation matrix $\mathbf{M} = (\mathbf{W}\mathbf{H})^{-1}$ to avoid explicit matrix inversion [S4]:
        $$ \mathbf{h}_u = (\mathbf{W}\mathbf{H})^T \mathbf{h}_x, \quad \mathbf{h}_v = (\mathbf{W}\mathbf{H})^T \mathbf{h}_y $$
    *   Solve for the local coordinates $(u, v)$ where the ray intersects the primitive plane $(u, v, 1, 1)^T$ [S4]. The solution is:
        $$ u(\mathbf{x}) = \frac{\mathbf{h}_u^2 \mathbf{h}_v^4 - \mathbf{h}_u^4 \mathbf{h}_v^2}{\mathbf{h}_u^1 \mathbf{h}_v^2 - \mathbf{h}_u^2 \mathbf{h}_v^1}, \quad v(\mathbf{x}) = \frac{\mathbf{h}_u^4 \mathbf{h}_v^1 - \mathbf{h}_u^1 \mathbf{h}_v^4}{\mathbf{h}_u^1 \mathbf{h}_v^2 - \mathbf{h}_u^2 \mathbf{h}_v^1} $$
        where $\mathbf{h}_u^i, \mathbf{h}_v^i$ are the $i$-th components of the 4D plane vectors [S4]. Note that the 3rd components are always zero [S4].
    *   Calculate the intersection depth $z$ using the projection equation:
        $$ \mathbf{x} = \mathbf{W}\mathbf{H}(u, v, 1, 1)^T $$
        Specifically, $z$ is derived from the homogeneous coordinates of $\mathbf{x}$ [S4].
3.  **Gaussian Evaluation and Degeneracy Handling:**
    *   Evaluate the 2D Gaussian value at the intersection point:
        $$ \mathcal{G}(\mathbf{u}) = \exp\left(-\frac{u^2 + v^2}{2}\right) $$
    *   **Pitfall (Degeneracy):** When viewed from a slanted angle, the 2D Gaussian may degenerate to a line in screen space and be missed [S4]. To stabilize optimization, apply an object-space low-pass filter [S4]:
        $$ \hat{\mathcal{G}}(\mathbf{x}) = \max \left\{ \mathcal{G}(\mathbf{u}(\mathbf{x})), \mathcal{G}\left(\frac{\mathbf{x} - \mathbf{c}}{\sigma}\right) \right\} $$
        where $\mathbf{c}$ is the projection of the center $\mathbf{p}_k$ onto the screen, and $\sigma = \sqrt{2}/2$ is a fixed radius [S4].
4.  **Alpha Compositing:**
    *   Compute the effective opacity for the primitive: $\alpha'_i = \alpha_i \hat{\mathcal{G}}_i(\mathbf{u}(\mathbf{x}))$ [S2, unofficial][S4].
    *   Perform front-to-back volumetric alpha blending:
        $$ c(\mathbf{x}) = \sum_{i=1}^{\infty} c_i \alpha'_i \prod_{j=1}^{i-1} (1 - \alpha'_j) $$
    *   Terminate the summation when accumulated opacity reaches saturation [S4].

**Training Losses:**
*   **Depth Distortion Loss:** Concentrates primitives along the ray to mimic surface rendering [S4]. Let $\omega_i = \alpha'_i \prod_{j=1}^{i-1} (1 - \alpha'_j)$ be the blending weight and $z_i$ be the intersection depth:
    $$ \mathcal{L}_d = \sum_{i,j} \omega_i \omega_j |z_i - z_j| $$
    [S4].
*   **Normal Consistency Loss:** Aligns the splat normal $\mathbf{n}_i$ with the gradient of the rendered depth map $\mathbf{N}$ at the median intersection point (where accumulated opacity is 0.5) [S4]:
    $$ \mathcal{L}_n = \sum_i \omega_i (1 - \mathbf{n}_i^T \mathbf{N}) $$
    [S4].

## Subtopics

### [Flattened Gaussian Ellipsoid Rendering](1667-flattened-gaussian-ellipsoid-rendering.md)
Flattened Gaussian Ellipsoid Rendering (VoGE) is a technique that approximates 2D Gaussian ellipses (surface-like representations) by flattening 3D Gaussian ellipsoids. It allows rendering surface-like representations in a stable manner compared to other methods.

### [3D Surface Splatting](4524-3d-surface-splatting.md)
3D Surface Splatting (3DSS) is a differentiable surface splatting renderer for physically-based inverse rendering that jointly recovers geometry, materials, and illumination from multi-view images by optimizing an unstructured set of oriented surfel primitives. It solves the problem of multi-layer surface separation and visibility discontinuity in surface splatting by formulating surface grouping as an interval-merging algorithm over sorted primitives, replacing binary/ternary depth tests with a smooth, coverage-based compositing model where per-layer opacity arises directly from accumulated Elliptical Weighted Average (EWA) reconstruction weights. It sets itself apart from its parent [2D Gaussian Splatting](6068-2d-gaussian-splatting.md) by using a surface rendering model rather than a volumetric one (surfels carry no learnable opacity), and from [Flattened Gaussian Ellipsoid Rendering](1667-flattened-gaussian-ellipsoid-rendering.md) by explicitly handling multiple surface layers per pixel through depth-interval merging rather than single-layer rasterization.

### [Spatially Varying Gaussian Splatting (SVGS)](8729-spatially-varying-gaussian-splatting-svgs.md)
SVGS is a rendering technique that enhances the representational power of Gaussian primitives by defining color and opacity as spatially varying functions of the intersection point, rather than constant values per primitive. It addresses the non-compactness of vanilla Gaussian Splatting (3DGS) and 2D Gaussian Splatting (2DGS), where a single primitive can only hold one view-dependent color and opacity, leading to ineffective representation for complex textures. Unlike its siblings, SVGS allows different rays intersecting the same primitive to yield different colors based on their intersection location. It builds on [2D Gaussian Splatting](6068-2d-gaussian-splatting.md) by utilizing 2D Gaussian surfels as the base primitive representation.

### [Learning View-Dependent Splatting Kernels](9548-learning-view-dependent-splatting-kernels.md)
Learning View-Dependent Splatting Kernels is a differentiable framework that automatically learns view-dependent 2D splatting kernels as an implicit representation of volumetric primitives, improving reconstruction quality and representation efficiency for novel 3D view synthesis. Unlike [2D Gaussian Splatting](6068-2d-gaussian-splatting.md) and vanilla 3DGS where the kernel shape is a fixed, view-independent function of the Mahalanobis distance, this method introduces learned view-dependency to serve as a form of data-driven consistency, allowing the kernel profile to vary with the camera view. It avoids the computation of line integrals over general 3D primitives by explicitly modeling the integral results via a neural projection and decoder.

### [4D Scale-adaptive Filter](9868-4d-scale-adaptive-filter.md)
The 4D Scale-adaptive Filter is a filtering technique for 4D Gaussian Splatting that prevents the distortion of Gaussian anisotropy and eliminates the rendering of invisible primitives during dynamic scene reconstruction. It distinguishes itself from fixed-scale smoothing filters by adaptively adjusting the dilation coefficient based on the primitive's current scale and visibility, thereby preserving high-frequency details while avoiding aliasing artifacts caused by over-dilation.

## Operating characteristics
*   **Time Complexity:** Similar to 3DGS, dominated by the sorting and rasterization steps [G]. The ray-splat intersection calculation is slightly more complex than the affine projection in 3DGS but remains efficient per pixel [S4].
*   **Memory Complexity:** Each primitive stores $\mathbf{p}_k$ (3), $\mathbf{t}_u, \mathbf{t}_v$ (6, or 4 if derived from quaternion), $s_u, s_v$ (2), $\alpha$ (1), and SH coefficients [S4]. This is comparable to 3DGS, though the elimination of the third scale dimension ($s_w$) reduces per-primitive memory slightly [G].
*   **Performance:** Achieves state-of-the-art geometry reconstruction and novel view synthesis (NVS) results compared to other explicit representations [S4]. It maintains real-time rendering speeds [S4].
*   **Strengths:** Provides view-consistent geometry, accurate surface normals, and clean mesh extraction [S4][S12, unofficial]. It models hard surfaces and sharp edges better than 3D Gaussians [S5].
*   **Limitations:** Requires careful handling of degenerate cases (slanted views) via low-pass filtering [S4]. The explicit ray-splat intersection is computationally heavier than the simple affine projection of 3DGS [S4].
*   **When to use:** When geometric accuracy, normal maps, and mesh extraction are priorities over pure volumetric appearance [S4][S12, unofficial].
*   **When not to use:** When the scene is purely volumetric (e.g., smoke, fog) without distinct surfaces, or when maximum rendering speed is required and geometric fidelity is secondary [G].

## Background
2D Gaussian Splatting was introduced by Huang et al. in 2024 [S4]. It addresses the limitations of 3D Gaussian Splatting (3DGS) [Kerbl et al. 2023], which uses volumetric blobs that lack native surface normals and suffer from multi-view depth inconsistency [S4][S12, unofficial]. By collapsing the 3D volume into 2D oriented planar Gaussian disks, 2DGS enables direct surface regularization and accurate geometry reconstruction [S4]. It is distinct from SuGaR, which approximates 2D Gaussians with 3D Gaussians, and NeuSG, which uses an implicit SDF network [S4].

## Sources
[S1] From Volume Rendering to 3D Gaussian Splatting: Theory and Applications, https://doi.org/10.1109/sibgrapi67909.2025.11223276, fetched 2026-10-26
[S2] SparSplat: Fast Multi-View Reconstruction with Generalizable 2D Gaussian Splatting, https://doi.org/10.48550/arXiv.2505.02175, fetched 2026-10-26 (unofficial)
[S3] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S4] 2D Gaussian Splatting for Geometrically Accurate Radiance Fields, https://doi.org/10.1145/3641519.3657428, fetched 2026-10-27
[S5] Recent Advances and Trends in Learning‐Based 3D Representations, https://doi.org/10.1111/cgf.70530, fetched 2026-10-26
[S6] When Gaussian Meets Surfel: Ultra-fast High-fidelity Radiance Field Rendering, https://doi.org/10.1145/3730925, fetched 2026-10-26
[S7] Neural Rendering — Technologies & Tricks, https://www.chengjianglong.com/ml/3D-Neural_Rendering_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S8] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S9] 2DGH: 2D Gaussian-Hermite Splatting for High-Quality Rendering and Better Geometry Features, https://doi.org/10.1109/tvcg.2025.3622157, fetched 2026-10-27
[S10] From Volume Rendering to 3D Gaussian Splatting, https://www.visgraf.impa.br/Data/RefBib/PS_PDF/tutorial-sib2025/tutorial-sib2025.pdf, fetched 2026-10-28 (unofficial)
[S11] GAINS: Gaussian-Based Inverse Rendering from Sparse Multi-view Captures, https://doi.org/10.1007/978-3-032-37602-2_18, fetched 2026-10-29
[S12] Gaussian Splats Part 2: From Photos to a Trained Model, https://alphapixeldev.com/gaussian-splats-part-2-creating-gaussian-splats/, fetched 2026-10-29 (unofficial)

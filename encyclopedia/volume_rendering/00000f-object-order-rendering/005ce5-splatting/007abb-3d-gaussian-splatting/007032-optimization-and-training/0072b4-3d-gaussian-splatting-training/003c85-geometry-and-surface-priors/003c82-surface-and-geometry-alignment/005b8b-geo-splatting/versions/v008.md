# Geo-Splatting


## Overview
Geo-Splatting is a physically-based inverse rendering method that augments 3D Gaussian Splatting (3DGS) with explicit geometric guidance to improve normal estimation and light transport modeling [S2]. Unlike existing 3DGS-based inverse methods that rely on approximated Gaussian normals and semi-transparent primitives, Geo-Splatting differentiably constructs surface-aligned Gaussian points from an optimizable explicit mesh [S2]. This approach leverages well-defined mesh normals and an opaque mesh surface to enable accurate material decomposition and relighting, particularly under strong shadow effects and reflective conditions [S2].

## How it works
**Inputs:** Multi-view RGB images of a scene.
**Outputs:** Optimized 3D Gaussian attributes (centers, covariances, opacities, spherical harmonics coefficients), an explicit triangular mesh, and material properties (albedo, roughness, normal).

**Data Structures:**
1.  **3D Gaussians:** Standard 3DGS representation. Each Gaussian $i$ is defined by center $\mathbf{c}_i$, covariance matrix $\Sigma_i$ (decomposed into scaling $S_i$ and rotation $R_i$), opacity $\alpha_i$, and spherical harmonics coefficients $\mathbf{c}_{SH,i}$ [S2].
2.  **Explicit Mesh:** A triangular mesh $\mathcal{M}$ extracted from learnable isovalue grids using FlexiCubes [S2].
3.  **Material Properties:** Per-Gaussian or per-mesh attributes for physically-based rendering (PBR), including albedo, roughness, and normal maps [S2].

**Steps:**

1.  **Geometry Extraction:**
    Initialize learnable isovalue grids. Use FlexiCubes [41] to extract a triangular mesh $\mathcal{M}$ from these grids. This mesh serves as the explicit geometric proxy [S2].

2.  **Gaussian Generation (MGadapter):**
    Use the Mesh-to-Gaussian adaptor (MGadapter) to generate 3D Gaussian points on the mesh surface in a differentiable manner [S2].
    *   For each triangle in $\mathcal{M}$, sample points on the surface.
    *   Assign Gaussian centers $\mathbf{c}_i$ to these sampled points.
    *   Align the Gaussian orientation with the mesh surface normal $\mathbf{n}_{mesh}$. The Gaussian normal $\mathbf{n}_{gs,i}$ is derived from the principal axis of its covariance matrix $\Sigma_i$ (eigenvector corresponding to the smallest eigenvalue) [S2].
    *   The MGadapter ensures that the Gaussians are grounded on the mesh geometry, allowing gradients to flow from the rendering loss back to the mesh parameters [S2].

3.  **Light Transport Evaluation:**
    Perform BVH-accelerated ray tracing on the extracted mesh $\mathcal{M}$ to evaluate light transport [S2].
    *   Unlike split-sum approximations which lack self-occlusion modeling, this step uses Monte Carlo sampling to evaluate the rendering equation [19] [S2].
    *   The explicit mesh acts as a proxy for accurate shadow and inter-reflection calculations [S2].

4.  **Shading:**
    Compute per-Gaussian PBR colors by evaluating the rendering equation using the shaded results from the ray tracing step and the Gaussian's material properties [S2].

5.  **Rendering:**
    Composite the shaded Gaussian points into final images using the standard 3DGS rasterization algorithm [S2].

**Loss Function:**
The total loss combines photometric fidelity and geometric consistency. While the specific geometric loss terms are inherited from the parent family [Surface and Geometry Alignment](9267-surface-and-geometry-alignment.md), Geo-Splatting specifically adds a normal consistency loss between the Gaussian normals and a monocular depth estimator [S1, unofficial].
$$ \mathcal{L}_{total} = \mathcal{L}_{rgb} + \lambda_{geo} \mathcal{L}_{geo} + \lambda_{norm} \mathcal{L}_{norm} $$
where $\mathcal{L}_{rgb}$ is the photometric loss, $\mathcal{L}_{geo}$ is the positional consistency loss, and $\mathcal{L}_{norm}$ is the normal consistency loss [S1, unofficial][S2].

**Parameters:**
*   FlexiCubes [41]: Used for isosurface extraction.
*   MGadapter: Differentiable module for mesh-to-Gaussian conversion.
*   $\lambda_{geo}, \lambda_{norm}$: Hyperparameters balancing geometric constraints [G].

**Edge Cases and Pitfalls:**
*   **Approximated Normals:** Existing methods suffer from inaccurate normal estimation due to approximated normals and semi-transparent Gaussians, leading to noisy material decomposition [S2]. Geo-Splatting mitigates this by using explicit mesh normals.
*   **Self-occlusion:** Split-sum approximations fail under strong shadows. Geo-Splatting uses ray tracing on the mesh to handle self-occlusion [S2].
*   **Reflective Surfaces:** Spherical Gaussian (SG) approximations struggle with reflective cases. Geo-Splatting uses Monte Carlo sampling with ray tracing to handle reflections [S2].

## Operating characteristics
*   **Training Time:** 9 minutes (compared to 13 minutes for GS-IR and 56 minutes for R3DG) [S2].
*   **Relighting PSNR:** 29.5dB (compared to 26.6dB for R3DG and 20.4dB for GS-IR) [S2].
*   **Strengths:** Superior decomposition and relighting quality; efficient training; accurate light transport modeling; handles self-occlusion and reflective surfaces [S2].
*   **Limitations:** Requires explicit mesh extraction and ray tracing, which may be more complex to implement than pure rasterization methods [S2].

## Background
Geo-Splatting was proposed by Wenzheng Chen, Guanbin Li, et al. from Sun Yat-sen University and Peking University [S2]. It addresses the limitations of existing 3DGS-based inverse rendering methods like R3DG and GS-IR, which rely on implicit geometric constraints and approximated normals [S2]. The method was published in ICCV 2025 [S2].

## Sources
[S1] 3D Gaussian Splatting Rasterization: A Survey, https://doi.org/10.20944/preprints202607.0776.v2, fetched 2026-10-26 (unofficial)
[S2] GeoSplatting: Towards Geometry Guided Gaussian Splatting for Physically-Based Inverse Rendering, https://doi.org/10.1109/ICCV51701.2025.02692, fetched 2026-10-30

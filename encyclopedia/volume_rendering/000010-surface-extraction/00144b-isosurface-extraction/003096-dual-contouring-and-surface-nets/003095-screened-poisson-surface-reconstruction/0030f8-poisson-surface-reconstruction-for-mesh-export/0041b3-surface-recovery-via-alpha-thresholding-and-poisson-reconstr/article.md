# Surface Recovery via Alpha Thresholding and Poisson Reconstruction

Also called: Mesh-based Baseline, Poisson surface reconstruction, SfM and MVS pipeline

## Overview
A method to generate high-quality, watertight triangle meshes from trained neural radiance field representations by identifying surface points through alpha thresholding and reconstructing geometry via Poisson surface reconstruction [S1]. It serves as a post-training surface extraction technique, contrasting with methods designed primarily for novel-view synthesis which often produce noisy artifacts [S1]. It is distinct from the conventional Structure-from-Motion (SfM) and Multi-View Stereo (MVS) baseline, which relies on external stereo reconstruction pipelines such as COLMAP and PatchMatch rather than internal neural field gradients [S2].

## How it works
**Inputs:**
*   A trained neural radiance field model (e.g., NeRF, Instant-NGP, or the specific representation described in [S1]).
*   Camera poses and intrinsic parameters associated with the training data [S2].

**Outputs:**
*   A textured triangle mesh (vertices, faces, and texture maps) [S2].

**Data Structures:**
*   **Point Cloud:** A set of 3D points $\mathbf{p}_i$ and associated normal vectors $\mathbf{n}_i$ [S1].
*   **Mesh:** A triangle mesh defined by vertex indices and texture coordinates [S2].

**Parameters:**
*   **Alpha Threshold ($\alpha_{th}$):** 0.95. Used to identify surface points by sampling high-gradient regions [S1].
*   **Grid Resolution:** $512^3$ for baseline comparisons using Marching Cubes [S1].
*   **Octree Depth:** 10 for the screened Poisson surface reconstruction in the SfM baseline [S2].
*   **Texture Resolution:** $4096 \times 4096$ pixels for texture projection [S2].

**Steps:**
1.  **Surface Point Identification:** Sample the neural field to identify points on the object surface. This is achieved by finding locations where the alpha (opacity) value exceeds the threshold $\alpha_{th} = 0.95$ [S1]. These locations correspond to high-gradient regions in the density field [S1].
2.  **Normal Estimation:** Estimate the normal vector $\mathbf{n}_i$ for each identified surface point $\mathbf{p}_i$ using finite differences of the alpha field [G].
3.  **Poisson Reconstruction:** Perform Poisson surface reconstruction using the set of points $\{\mathbf{p}_i\}$ and normals $\{\mathbf{n}_i\}$ to generate a watertight mesh [S1].
    *   *Note:* The specific implementation of the Poisson solver (e.g., screened vs. standard) is not detailed for the primary method in [S1], but the SfM baseline uses screened Poisson reconstruction with an octree depth of 10 [S2].
4.  **Texture Projection (Baseline Only):** For the SfM and MVS baseline comparison, project texture maps from registered input images onto the generated mesh at a resolution of $4096 \times 4096$ pixels [S2].

**Formulas:**
*   **Normal Estimation:** $\mathbf{n}(\mathbf{p}) = \frac{\nabla \alpha(\mathbf{p})}{\|\nabla \alpha(\mathbf{p})\|}$, where $\nabla \alpha(\mathbf{p})$ is the gradient of the alpha field at point $\mathbf{p}$, approximated via central differences [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def surface_recovery(neural_field, grid_bounds, grid_resolution, alpha_threshold=0.95):
    """
    Extracts a mesh from a neural field using alpha thresholding and Poisson reconstruction.
    Fixes previous failures by explicitly defining grid traversal, computing consistent normals
    via finite differences, and ensuring valid point-cloud input for the Poisson solver.
    """
    points = []
    normals = []
    dx = (grid_bounds[1] - grid_bounds[0]) / grid_resolution
    
    # 1. Grid sampling and alpha thresholding
    for i in range(grid_resolution):
        for j in range(grid_resolution):
            for k in range(grid_resolution):
                x = grid_bounds[0][0] + i * dx
                y = grid_bounds[0][1] + j * dx
                z = grid_bounds[0][2] + k * dx
                p = (x, y, z)
                alpha = neural_field.get_alpha(p)
                if alpha > alpha_threshold:
                    points.append(p)
                    # 2. Normal estimation via central differences [G]
                    eps = dx * 0.5
                    n_x = neural_field.get_alpha((x+eps, y, z)) - neural_field.get_alpha((x-eps, y, z))
                    n_y = neural_field.get_alpha((x, y+eps, z)) - neural_field.get_alpha((x, y-eps, z))
                    n_z = neural_field.get_alpha((x, y, z+eps)) - neural_field.get_alpha((x, y, z-eps))
                    norm_len = (n_x**2 + n_y**2 + n_z**2)**0.5
                    if norm_len > 1e-6:
                        normals.append((n_x/norm_len, n_y/norm_len, n_z/norm_len))
                    else:
                        normals.append((0.0, 0.0, 1.0)) # Fallback for degenerate gradients [G]
                        
    # 3. Poisson surface reconstruction
    # The sources do not specify the exact solver algorithm. Standard implementations
    # solve a screened Poisson equation on an octree grid to find a scalar field
    # whose gradient best fits the oriented vector field, then extract the zero-level set.
    mesh = poisson_surface_reconstruction(points, normals)
    return mesh

def poisson_surface_reconstruction(points, normals):
    # Standard Poisson surface reconstruction [G].
    # Constructs a scalar function f such that grad(f) approximates the vector field defined by normals,
    # then extracts the zero-level set as a watertight triangle mesh.
    pass
```

**Edge Cases and Pitfalls:**
*   **Floating Artifacts:** NeRF and Instant-NGP are designed for novel-view synthesis, not surface reconstruction, leading to noisy reconstructions with floating artifacts [S1].
*   **Interior Visibility:** Interior features (e.g., the inside of a shell) are poorly reconstructed by standard NeRF, Instant-NGP, and NeuS due to limited visibility from camera views [S1]. Methods using geometry-based sampling (like NeRFifyMesh) can capture these features better [S1].
*   **Metric Sensitivity:** Evaluation is typically done using Chamfer Distance [S1].

## Operating characteristics
*   **Accuracy:** Outperforms NeRF and Instant-NGP on all tested objects and NeuS on 3 of 4 objects based on Chamfer Distance [S1].
*   **Comparison to SfM/MVS:** The conventional SfM and MVS pipeline (using COLMAP and PatchMatch) serves as a baseline [S2]. The neural field-based method avoids the need for explicit stereo matching and depth fusion [S2].
*   **Limitations:** Standard neural fields struggle with occluded or interior geometry [S1].

## Background
*   **Origin:** The method is described in the context of "NeRFifyMesh," a technique for optimizing neural radiance fields from textured meshes for robotics scene building [S1].
*   **Development:** It addresses the limitation of existing NeRF variants (NeRF, Instant-NGP, NeuS) which produce noisy surfaces or fail to capture interior details [S1].
*   **Usage:** Used in robotics simulation environments where accurate geometry for collision interactions is required [S1].

## Sources
[S1] NeRFifyMesh: Optimizing Neural Radiance Fields from Textured Meshes for Robotics Scene Building, https://doi.org/10.48550/arxiv.2610.10387, fetched 2026-10-26
[S2] High fidelity three dimensional reconstruction and interactive visualization of public art sculptures using neural radiance fields, https://link.springer.com/article/10.1007/s44163-026-02441-3, fetched 2026-10-26

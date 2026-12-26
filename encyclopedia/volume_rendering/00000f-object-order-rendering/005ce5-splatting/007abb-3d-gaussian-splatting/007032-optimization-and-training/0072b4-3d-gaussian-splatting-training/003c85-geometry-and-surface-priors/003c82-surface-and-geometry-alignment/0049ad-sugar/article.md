# SuGaR

Also called: SuGaR: Surface-Aligned Gaussian Splatting for Realistic Head Avatar Reconstruction, Surface-Aligned Gaussian Splatting

## Overview
SuGaR is a post-hoc surface alignment method that converts the discrete 3D Gaussian Splatting (3DGS) representation into a continuous surface mesh [S1, S2]. It solves the problem that vanilla 3DGS produces floating ellipsoids with no explicit geometry, making mesh extraction difficult for downstream applications [S2]. Unlike methods that integrate geometric priors during training (e.g., [NeuSG](9172-neusg.md) or [GSDF](9205-gsdf.md)), SuGaR operates on a pre-trained 3DGS model [S1]. It uses a self-regularization loss to flatten and align Gaussians to the underlying surface before extracting a mesh via Poisson reconstruction [S1][S3, unofficial]. The method builds on the shared principles of [Surface and Geometry Alignment](9267-surface-and-geometry-alignment.md).

## How it works
SuGaR consists of two phases: (1) Surface-aligned Gaussian optimization, and (2) Mesh extraction [S2][S3, unofficial].

### Inputs and Outputs
*   **Input:** A pre-trained 3D Gaussian Splatting model (centers $\mathbf{c}_i$, covariances $\Sigma_i$, opacities $\alpha_i$, spherical harmonics coefficients) and a set of multi-view images with known camera poses [S2].
*   **Output:** A triangular mesh representing the surface, and a modified set of Gaussians pinned to this surface [S2].

### Data Structures
The method relies on the original 3DGS representation [S2]. For each Gaussian $i$:
*   $\mathbf{c}_i \in \mathbb{R}^3$: Center position.
*   $\Sigma_i \in \mathbb{R}^{3 \times 3}$: Covariance matrix. In SuGaR, this is constrained to be flat (one eigenvalue approaches zero) [S3, unofficial].
*   $\alpha_i \in [0, 1]$: Opacity.
*   $\mathbf{n}_{gs,i} \in \mathbb{R}^3$: Normal vector, derived from the eigenvector of $\Sigma_i$ corresponding to the smallest eigenvalue [G].

### Steps

1.  **Render Depth and Opacity:**
    Render the depth map $D_{render}$ and opacity map $\alpha_{render}$ from the current Gaussian set using standard 3DGS rasterization [S1].

2.  **Compute Self-Regularization Loss ($\mathcal{L}_{self}$):**
    This loss encourages the Gaussians to lie on the surface by aligning the rendered depth with the ground-truth depth $D_{gt}$ [S1].
    $$ \mathcal{L}_{self} = \sum_{p} | D_{render}(p) - D_{gt}(p) | $$
    where $p$ iterates over pixels [S1]. This term ensures the closest Gaussian to the camera aligns with the true surface depth [S1].

3.  **Compute Flattening and Alignment Loss ($\mathcal{L}_{flat}$):**
    To extract a clean mesh, Gaussians must be flattened onto the surface [S2]. This is achieved by applying a penalty term to make Gaussians flat and aligned [S3, unofficial].
    *   **Flattening:** Minimize the smallest eigenvalue $\lambda_{min}$ of $\Sigma_i$.
        $$ \mathcal{L}_{flat} = \sum_i \lambda_{min}(\Sigma_i) $$
    *   **Alignment:** Align the Gaussian normal $\mathbf{n}_{gs,i}$ with the surface normal $\mathbf{n}_{surf,i}$ derived from the geometry [S3, unofficial].
        $$ \mathcal{L}_{align} = \sum_i (1 - \mathbf{n}_{gs,i} \cdot \mathbf{n}_{surf,i}) $$

4.  **Total Loss and Optimization:**
    Optimize the Gaussian parameters (positions, covariances, opacities) using the combined loss:
    $$ \mathcal{L}_{total} = \mathcal{L}_{rgb} + \lambda_{self} \mathcal{L}_{self} + \lambda_{flat} \mathcal{L}_{flat} + \lambda_{align} \mathcal{L}_{align} $$
    where $\mathcal{L}_{rgb}$ is the standard photometric loss [G]. Typical values for $\lambda$ are not explicitly given in the sources [G].

5.  **Mesh Extraction:**
    After optimization, the Gaussians are pinned to the surface [S2]. The centers $\mathbf{c}_i$ and normals $\mathbf{n}_{gs,i}$ are used as input points for Poisson surface reconstruction [S2][S3, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sugar_optimization(gaussians, images, poses, gt_depths, lambda_self, lambda_flat, lambda_align, num_epochs, lr):
    """
    Optimizes 3D Gaussians for surface alignment.
    """
    for epoch in range(num_epochs):
        for image, pose, gt_depth in zip(images, poses, gt_depths):
            # 1. Render current Gaussians using standard 3DGS rasterization
            depth_map, alpha_map, color_map = render_3dgs(gaussians, pose)
            
            # 2. Compute Photometric Loss (standard L1)
            loss_rgb = sum(abs(color_map - image))
            
            # 3. Compute Self-Regularization Loss (Depth Consistency)
            valid_mask = gt_depth > 0
            loss_self = sum(abs(depth_map[valid_mask] - gt_depth[valid_mask]))
            
            # 4. Compute Flattening and Alignment Loss
            loss_flat = 0.0
            loss_align = 0.0
            for i in range(len(gaussians)):
                g = gaussians[i]
                
                # Flatten: minimize smallest eigenvalue of covariance
                eigenvalues = compute_eigenvalues(g.covariance)
                loss_flat += min(eigenvalues)
                
                # Alignment: align Gaussian normal with surface normal
                proj_center = project_to_image(g.center, pose)
                surf_normal = estimate_normal_from_depth(gt_depth, proj_center)
                gs_normal = get_gaussian_normal(g.covariance)
                loss_align += (1.0 - dot(gs_normal, surf_normal))
            
            # 5. Combine Losses
            loss = loss_rgb + lambda_self * loss_self + lambda_flat * loss_flat + lambda_align * loss_align
            
            # 6. Backpropagate and Update Gaussians
            for param in gaussians.parameters():
                param -= lr * param.grad
        # Standard 3DGS densification and pruning logic
        densify_and_prune(gaussians)
    return gaussians

def extract_mesh(gaussians):
    """
    Extracts mesh from aligned Gaussians using Poisson Reconstruction.
    """
    points = [g.center for g in gaussians]
    normals = [get_gaussian_normal(g.covariance) for g in gaussians]
    # Poisson surface reconstruction algorithm
    mesh = poisson_reconstruction(points, normals)
    return mesh

# Helper definitions
def render_3dgs(gaussians, pose):
    # Not given in the sources.
    pass

def compute_eigenvalues(covariance_matrix):
    # Computes eigenvalues of a 3x3 symmetric matrix using standard linear algebra
    return eigvals_3x3(covariance_matrix)

def project_to_image(center, pose):
    # Not given in the sources.
    pass

def estimate_normal_from_depth(depth_map, proj_center):
    # Not given in the sources.
    pass

def get_gaussian_normal(covariance_matrix):
    # Eigenvector corresponding to the smallest eigenvalue
    eigenvalues, eigenvectors = eigsh_3x3(covariance_matrix)
    return eigenvectors[:, argmin(eigenvalues)]

def densify_and_prune(gaussians):
    # Not given in the sources.
    pass

def poisson_reconstruction(points, normals):
    # Not given in the sources.
    pass

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def eigvals_3x3(M):
    # Standard characteristic polynomial solver for 3x3 symmetric matrices
    # Returns array of 3 eigenvalues
    pass

def eigsh_3x3(M):
    # Standard symmetric eigendecomposition for 3x3 matrices
    # Returns (eigenvalues, eigenvectors)
    pass
```

### Edge Cases and Pitfalls
*   **Degenerate Gaussians:** If Gaussians become too flat, numerical instability may occur in covariance inversion. A small epsilon floor should be added to eigenvalues [G].
*   **Depth Noise:** The self-regularization loss relies on accurate ground-truth depth [G]. Noisy depth estimates can lead to misaligned Gaussians [G].
*   **Volumetric Regions:** SuGaR is designed for surfaces [G]. It performs poorly on fuzzy or volumetric materials (e.g., smoke, fire) because it forces Gaussians to align with a single surface, reducing rendering quality for non-surface elements [S2].

## Operating characteristics
*   **Time Complexity:** The optimization phase is comparable to standard 3DGS training but requires additional depth rendering and normal estimation steps [G]. Mesh extraction via Poisson reconstruction is $O(N \log N)$ where $N$ is the number of Gaussians [G].
*   **Memory Complexity:** Requires storing the pre-trained 3DGS model and the depth maps [G]. Not given in the sources.
*   **Strengths:** Produces high-quality meshes suitable for DCC pipelines and animation [S2].
*   **Limitations:** Cannot reconstruct volumetric effects. Performance may degrade compared to vanilla 3DGS for complex lighting or transparent objects due to the flattening constraint [S2]. Geometry quality is generally comparable to or worse than implicit methods (NeRF-based) for complex scenes [S1].

## Background
SuGaR was introduced by Guédon and Lepetit in 2023 [S2]. It was one of the pioneering works to address the lack of explicit geometry in 3D Gaussian Splatting [S1]. The method builds on the observation that while 3DGS excels at rendering, its discrete nature makes it unsuitable for tasks requiring a mesh [S2]. By introducing a self-regularization loss and flattening constraints, it bridges the gap between neural rendering and traditional mesh-based representation [S1, S2].

## Sources
[S1] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S2] Gaussian Frosting: Editable Complex Radiance Fields with Real-Time Rendering, https://doi.org/10.1007/978-3-031-73650-6_24, fetched 2026-10-26
[S3] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)

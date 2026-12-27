# Normal and Depth Consistency Loss


## Overview
A loss term that enforces consistency between the rendered surface normal and the normal estimated from the rendered depth map, stabilizing field geometry [S1]. It differs from [Normal Supervision Loss](19107-normal-supervision-loss.md) by deriving the reference normal from the scene's own rendered depth rather than an external monocular prior, ensuring internal geometric coherence [S1][S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Rendered depth map $D$ and rendered normals, either as a per-pixel normal map $\tilde{\mathbf{N}}$ for field renderings or as per-Gaussian normals $\mathbf{n}_i$ for Gaussian splats [S1][S2, unofficial].
- Output: Scalar loss value $\mathcal{L}_{ND}$ [S1].

**Data Structures:**
- Depth map $D$: 2D array of float values, $D(i)$ is the depth at pixel $i$ [S1].
- Normal map $\tilde{\mathbf{N}}$: 2D array of 3D vectors, $\tilde{\mathbf{N}}(i)$ is the rendered normal at pixel $i$ [S1].
- Gaussian normals $\mathbf{n}_i$: 3D vectors for each Gaussian $i$ along a ray [S2, unofficial].
- Alpha-compositing weights $\omega_i$: Scalar weights for each Gaussian, computed as $\omega_i = \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j)$ [S2, unofficial].

**Steps:**
1. Estimate the surface normal from the rendered depth map $D$ via finite differences, denoted as $\mathbf{N}_D(i)$, following [Huang et al. 2024] [S1].
2. For Gaussian splats, compute a reference normal $\tilde{\mathbf{n}}$ at each pixel by applying finite differences to the depth map [S2, unofficial].
3. For Gaussian splats, penalize the angular deviation between $\tilde{\mathbf{n}}$ and each Gaussian normal $\mathbf{n}_i$ along the ray using the weighted loss [S2, unofficial].
4. For field renderings, compute the loss directly between the rendered normal map $\tilde{\mathbf{N}}(i)$ and the depth-derived normal $\mathbf{N}_D(i)$ [S1].

**Formulas:**
- Field rendering: $\mathcal{L}_{\text{ND}} = \sum_i (1 - \tilde{\mathbf{N}}(i) \cdot \mathbf{N}_D(i))$, where the sum iterates over all valid pixels $i$ [S1].
- Gaussian splats: $\mathcal{L}_n = \sum_i \omega_i (1 - \mathbf{n}_i^\top \tilde{\mathbf{n}})$, where $\omega_i = \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j)$ is the alpha-compositing weight of the $i$-th Gaussian [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_depth_normal(depth_map, epsilon=1e-8):
    """Estimate surface normal from depth map using central finite differences."""
    h, w = len(depth_map), len(depth_map[0])
    normals = [[(0.0, 0.0, 0.0) for _ in range(w)] for _ in range(h)]
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            dz_dx = (depth_map[y][x + 1] - depth_map[y][x - 1]) / 2.0
            dz_dy = (depth_map[y + 1][x] - depth_map[y - 1][x]) / 2.0
            nx, ny, nz = -dz_dx, -dz_dy, 1.0
            norm = (nx**2 + ny**2 + nz**2)**0.5
            inv_norm = 1.0 / max(norm, epsilon)
            normals[y][x] = (nx * inv_norm, ny * inv_norm, nz * inv_norm)
    return normals

def normal_and_depth_consistency_loss(rendered_normals, depth_normals):
    """Compute L_ND for field renderings: sum over pixels of (1 - dot product)."""
    loss = 0.0
    for y in range(len(rendered_normals)):
        for x in range(len(rendered_normals[0])):
            n1 = rendered_normals[y][x]
            n2 = depth_normals[y][x]
            dot = n1[0] * n2[0] + n1[1] * n2[1] + n1[2] * n2[2]
            loss += 1.0 - dot
    return loss

def gaussian_normal_and_depth_loss(ray_gaussians, depth_normals):
    """Compute L_n for Gaussian splats: weighted sum over sorted Gaussians per ray."""
    loss = 0.0
    transmittance = 1.0
    for g in ray_gaussians:
        weight = g.alpha * transmittance
        transmittance *= (1.0 - g.alpha)
        n_gauss = g.normal
        n_depth = depth_normals[g.pixel_y][g.pixel_x]
        dot = n_gauss[0] * n_depth[0] + n_gauss[1] * n_depth[1] + n_gauss[2] * n_depth[2]
        loss += weight * (1.0 - dot)
    return loss
```

**Parameters:**
- $\lambda_{ND}$: Weight for the normal and depth consistency loss. Typical values are not given in the sources [G].
- $N$: Number of tetrahedral vertices used for averaging the field loss terms [S1].

**Edge Cases and Pitfalls:**
- Degenerate Input: If depth is constant, the normal is undefined. Add a small epsilon to the denominator to avoid division by zero [G].
- Boundaries: Edge pixels lack neighbors for finite differences. Pad the depth map or clamp gradients at boundaries [G].

## Subtopics

### Field Loss Combination
Combines Normal and Depth Consistency Loss with Eikonal and Curvature losses for SDF regularization [S1]. The combined field loss is $\mathcal{L}_{\text{field}} = \lambda_{\text{ND}} \mathcal{L}_{\text{ND}} + \lambda_{\text{eik}} \mathcal{L}_{\text{eik}} + \lambda_{\text{curv}} \mathcal{L}_{\text{curv}}$ [S1]. It is used when regularizing hash-encoded fields where higher-order autodiff is noisy or unstable, making finite differences a robust alternative for gradient estimation [S1].

## Operating characteristics
- Time Complexity: Not given in the sources [G].
- Memory Complexity: Not given in the sources [G].
- Strengths: Stabilizes geometry by enforcing consistency between differentiable render outputs [S1].
- Limitations: Depends on the quality of the rendered depth map; noisy depth propagates to noisy normals [S1].
- When to use: When optimizing implicit fields or Gaussian splats where geometric consistency is crucial [S1][S2, unofficial].
- When not to use: Not given in the sources [G].

## Background
The concept of using depth-derived normals for regularization follows [Huang et al. 2024] [S1]. The specific formulation for Gaussian splats is introduced in [Geometry-Grounded Gaussian Splatting] [S2, unofficial]. The field-based formulation is applied in [Distance Field Rasterization for End-to-End Mesh Reconstruction] [S1].

## Sources
[S1] Distance Field Rasterization for End-to-End Mesh Reconstruction, https://doi.org/10.1145/3799902.3811155, fetched 2026-10-26
[S2] Geometry-Grounded Gaussian Splatting, https://arxiv.org/abs/2601.17835v2, fetched 2026-10-26 (unofficial)

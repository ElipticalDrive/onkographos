# Gaussian Piling

Also called: Focus Gaussian, GaussianPile, Slice-based Volumetric Reconstruction

## Overview
Gaussian Piling is a slice-based volumetric reconstruction method that unifies 3D Gaussian Splatting with an imaging system-aware focus model to compress aggressively while preserving internal structure [S1, unofficial]. Unlike standard 3D Gaussian Splatting, which discards internal volumetric information and produces incoherent 3D structures with floating artifacts for slice-based modalities, Gaussian Piling models the finite focal zone to preserve high-frequency internal volumetric detail [S1, unofficial]. It achieves this by enforcing 3D-to-2D consistency through axial re-parameterization and opacity modulation, preventing ghosting artifacts across slices [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $N$ 3D Gaussian primitives $\{G_i\}_{i=1}^N$ defined in world space, each with center $\boldsymbol{\mu}$, covariance $\boldsymbol{\Sigma}$, opacity $\alpha$, and scale/orientation parameters [S1, unofficial]. The imaging system's axial resolution $\sigma_z$ (standard deviation of the point spread function in the elevational direction) [S1, unofficial].
*   **Outputs:** Rendered 2D slice images $I(p)$ and/or a 3D voxel volume $\sigma(\mathbf{x})$ [S1, unofficial].

**Data Structures:**
Each Gaussian primitive $i$ stores:
*   Position $\boldsymbol{\mu}_i \in \mathbb{R}^3$ (world space) [S1, unofficial].
*   Scale $s_{i,x}, s_{i,y}, s_{i,z} \in \mathbb{R}^+$ and Rotation $q_i$ (unit quaternion), combined to form covariance $\boldsymbol{\Sigma}_i = \mathbf{R}_i \mathbf{S}_i \mathbf{S}_i^\top \mathbf{R}_i^\top$ [S1, unofficial].
*   Opacity $\alpha_i \in [0, 1]$ [S1, unofficial].
*   Spherical Harmonics coefficients are discarded, reducing parameters per primitive by approximately 40% [S1, unofficial].

**Rendering Pipeline (Slice-based):**
The rendering process consists of three stages for a given slice at camera depth $z_c=0$:
1.  **Scan:** Project Gaussians onto the slice plane [S1, unofficial].
2.  **Axial Re-parameterization and Opacity Modulation:** Transform the camera-space Gaussian into a "Focus Gaussian" that accounts for the finite slice thickness and attenuate opacity for out-of-focus primitives [S1, unofficial].
3.  **Screen-space Projection and Additive Rasterization:** Compute 2D marginal distributions and accumulate contributions additively [S1, unofficial].

**Step-by-Step Derivation:**

1.  **Coordinate Transformation:** Convert world-space parameters to camera space $(\cdot)_c$ using the camera extrinsics [G]. Let $\boldsymbol{\mu}_c$ and $\boldsymbol{\Sigma}_c$ be the position and covariance in camera coordinates [G].

2.  **Axial Re-parameterization:**
    Compute the effective inverse covariance matrix $\boldsymbol{\Sigma}_e^{-1}$ by adding the axial resolution term to the camera-space inverse covariance [S1, unofficial]:
    $$ \boldsymbol{\Sigma}_e^{-1} = \boldsymbol{\Sigma}_c^{-1} + \frac{\mathbf{e}_3 \mathbf{e}_3^\top}{\sigma_z^2} $$
    where $\mathbf{e}_3 = [0, 0, 1]^\top$ and $\sigma_z$ is the axial resolution (PSF standard deviation) [S1, unofficial].
    Compute the effective mean $\boldsymbol{\mu}_e$:
    $$ \boldsymbol{\mu}_e = \boldsymbol{\Sigma}_e \boldsymbol{\Sigma}_c^{-1} \boldsymbol{\mu}_c $$
    This operation shrinks the axial support without disturbing the lateral structure, producing an effective Gaussian $G_e \sim \mathcal{G}(\boldsymbol{\mu}_e, \boldsymbol{\Sigma}_e)$ [S1, unofficial].

3.  **Opacity Modulation:**
    Calculate the rendered opacity factor $\text{opacity}_r$ based on the change in Mahalanobis distance between the original and effective Gaussians [S1, unofficial]:
    $$ \text{opacity}_r = \exp\left(-\frac{1}{2}(\boldsymbol{\mu}_c^\top \boldsymbol{\Sigma}_c^{-1} \boldsymbol{\mu}_c - \boldsymbol{\mu}_e^\top \boldsymbol{\Sigma}_e^{-1} \boldsymbol{\mu}_e)\right) $$
    This factor downweights primitives far from the focal vicinity, preventing ghosting artifacts [S1, unofficial]. Primitives with $\text{opacity}_r < \tau$ (default $\tau=0.02$) are culled [S1, unofficial].

4.  **Screen-space Projection:**
    Extract the 2D covariance $\boldsymbol{\Sigma}_{2d}$ and mean $\boldsymbol{\mu}_{2d}$ from the effective Gaussian by marginalizing over the $(x_c, y_c)$ plane [S1, unofficial]:
    $$ \boldsymbol{\Sigma}_{2d} = \begin{bmatrix} \Sigma_e[0,0] & \Sigma_e[1,0] \\ \Sigma_e[1,0] & \Sigma_e[1,1] \end{bmatrix}, \quad \boldsymbol{\mu}_{2d} = [\mu_e[0], \mu_e[1]]^\top $$
    Normalize the final rendered intensity $\tilde{\alpha}$ using the determinant of the 2D covariance to preserve total energy [S1, unofficial]:
    $$ \tilde{\alpha} = \alpha \cdot \text{opacity}_r / \sqrt{\det(\boldsymbol{\Sigma}_{2d})} $$

5.  **Additive Rasterization:**
    For each pixel $p$, sum the contributions of overlapping Gaussians $i \in \mathcal{N}(p)$ [S1, unofficial]:
    $$ I(p) = \sum_{i \in \mathcal{N}(p)} \tilde{\alpha}_i \exp\left(-\frac{1}{2}\mathbf{d}_i^\top \boldsymbol{\Sigma}_{2d,i}^{-1} \mathbf{d}_i\right) $$
    where $\mathbf{d}_i = p - \boldsymbol{\mu}_{2d,i}$ is the vector from the 2D Gaussian center to the pixel [S1, unofficial]. Standard alpha blending is replaced by additive accumulation because slice imaging intensity originates from the integral of opacities along the projection line without occlusion [S1, unofficial].

**Differentiable Voxelization (Optional 3D Output):**
To generate a 3D volume, a differentiable voxelizer partitions space into uniform $8^3$ tiles [S1, unofficial]. It culls Gaussians per tile, retaining only those whose spatial support (3-$\sigma$ ellipsoid) intersects the tile [S1, unofficial]. Unlike the 2D slice renderer, voxel intensity $\sigma(\mathbf{x})$ is computed by summing the original world-space Gaussians [S1, unofficial]:
$$ \sigma(\mathbf{x}) = \sum_{i=1}^M g_i^3(\mathbf{x}; \boldsymbol{\mu}_i, \boldsymbol{\Sigma}_i) $$
where $g_i^3$ is the original unnormalized Gaussian function [S1, unofficial]:
$$ p(\mathbf{x}) = \exp\left(-\frac{1}{2}(\mathbf{x} - \boldsymbol{\mu})^\top \boldsymbol{\Sigma}^{-1}(\mathbf{x} - \boldsymbol{\mu})\right) $$

**Optimization:**
*   **Loss Function:** $\mathcal{L} = \mathcal{L}_1 + \lambda \mathcal{L}_{ssim}$, where $\mathcal{L}_1$ is L1 loss and $\mathcal{L}_{ssim}$ is D-SSIM loss [S1, unofficial].
*   **Gradients:** Full gradient propagation is implemented in CUDA [S1, unofficial]. The gradient w.r.t. opacity $\alpha$ is:
    $$ \frac{\partial \mathcal{L}}{\partial \alpha} = \frac{\partial \mathcal{L}}{\partial \tilde{\alpha}} \cdot \frac{\text{opacity}_r}{\sqrt{\det(\boldsymbol{\Sigma}_{2d})}} $$
    The gradient w.r.t. effective covariance $\boldsymbol{\Sigma}_e$ couples the determinant term and the conic term [S1, unofficial].
*   **Densification/Pruning:** Uses tile-wise focus radii and opacity scores [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def _quat_to_rot(q):
    """Convert unit quaternion [x,y,z,w] to 3x3 rotation matrix."""
    x, y, z, w = q
    return [
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]
    ]

def _diag(v):
    """Return 3x3 diagonal matrix from vector."""
    return [[v[0], 0, 0], [0, v[1], 0], [0, 0, v[2]]]

def _mat_mul(A, B):
    return [[sum(A[r][k]*B[k][c] for k in range(3)) for c in range(3)] for r in range(3)]

def _mat_vec(M, v):
    return [sum(M[r][c]*v[c] for c in range(3)) for r in range(3)]

def _inv_3x3(M):
    """Invert 3x3 matrix using cofactor method."""
    det = (M[0][0]*(M[1][1]*M[2][2]-M[1][2]*M[2][1]) -
           M[0][1]*(M[1][0]*M[2][2]-M[1][2]*M[2][0]) +
           M[0][2]*(M[1][0]*M[2][1]-M[1][1]*M[2][0]))
    inv_det = 1.0 / det
    return [
        [(M[1][1]*M[2][2]-M[1][2]*M[2][1])*inv_det, (M[0][2]*M[2][1]-M[0][1]*M[2][2])*inv_det, (M[0][1]*M[1][2]-M[0][2]*M[1][1])*inv_det],
        [(M[1][2]*M[2][0]-M[1][0]*M[2][2])*inv_det, (M[0][0]*M[2][2]-M[0][2]*M[2][0])*inv_det, (M[0][2]*M[1][0]-M[0][0]*M[1][2])*inv_det],
        [(M[1][0]*M[2][1]-M[1][1]*M[2][0])*inv_det, (M[0][1]*M[2][0]-M[0][0]*M[2][1])*inv_det, (M[0][0]*M[1][1]-M[0][1]*M[1][0])*inv_det]
    ]

def _inv_2x2(M):
    det = M[0][0]*M[1][1] - M[0][1]*M[1][0]
    return [[M[1][1]/det, -M[0][1]/det], [-M[1][0]/det, M[0][0]/det]]

def gaussian_piling_render(gaussians, camera_to_world, sigma_z, image_width, image_height):
    """
    Renders 2D slices using Gaussian Piling.
    Args:
        gaussians: List of dicts with 'mu' (3,), 'scale' (3,), 'rot' (4,), 'alpha' (float).
        camera_to_world: 4x4 matrix.
        sigma_z: float, axial resolution.
        image_width, image_height: int.
    Returns:
        image: 2D list of floats.
    """
    focus_gaussians = []
    for g in gaussians:
        mu_w = g['mu']
        scale = g['scale']
        rot = g['rot']
        alpha = g['alpha']

        # 1. Coordinate Transformation to Camera Space [G]
        mu_c = _mat_vec(camera_to_world[:3][:3].T, [mu_w[0]-camera_to_world[0][3], mu_w[1]-camera_to_world[1][3], mu_w[2]-camera_to_world[2][3]])
        R_w = _quat_to_rot(rot)
        S = _diag(scale)
        Sigma_w = _mat_mul(_mat_mul(R_w, S), _mat_mul(S, R_w))
        R_cw = camera_to_world[:3][:3]
        Sigma_c = _mat_mul(_mat_mul(R_cw.T, Sigma_w), R_cw)

        # 2. Axial Re-parameterization [S1, unofficial]
        Sigma_c_inv = _inv_3x3(Sigma_c)
        e3 = [0.0, 0.0, 1.0]
        axial_term = [[0.0]*3 for _ in range(3)]
        for r in range(3):
            for c in range(3):
                axial_term[r][c] = (e3[r] * e3[c]) / (sigma_z ** 2)
        Sigma_e_inv = [[Sigma_c_inv[r][c] + axial_term[r][c] for c in range(3)] for r in range(3)]
        Sigma_e = _inv_3x3(Sigma_e_inv)
        mu_e = _mat_vec(Sigma_e, _mat_vec(Sigma_c_inv, mu_c))

        # 3. Opacity Modulation [S1, unofficial]
        mahal_c = sum(mu_c[r]*_mat_vec(Sigma_c_inv, mu_c)[r] for r in range(3))
        mahal_e = sum(mu_e[r]*_mat_vec(Sigma_e_inv, mu_e)[r] for r in range(3))
        opacity_r = math.exp(-0.5 * (mahal_c - mahal_e))

        if opacity_r < 0.02: # Default tau [S1, unofficial]
            continue

        # 4. Screen-space Projection [S1, unofficial]
        Sigma_2d = [[Sigma_e[0][0], Sigma_e[1][0]], [Sigma_e[1][0], Sigma_e[1][1]]]
        mu_2d = [mu_e[0], mu_e[1]]
        det_2d = Sigma_2d[0][0] * Sigma_2d[1][1] - Sigma_2d[0][1] * Sigma_2d[1][0]
        if det_2d <= 0:
            continue
        alpha_tilde = alpha * opacity_r / math.sqrt(det_2d)

        focus_gaussians.append({'mu_2d': mu_2d, 'Sigma_2d': Sigma_2d, 'alpha_tilde': alpha_tilde})

    # 5. Additive Rasterization [S1, unofficial]
    image = [[0.0] * image_width for _ in range(image_height)]
    for g in focus_gaussians:
        mu_2d = g['mu_2d']
        Sigma_2d = g['Sigma_2d']
        alpha_tilde = g['alpha_tilde']

        # Bounding box approximation [G]
        max_extent = 3.0 * max(math.sqrt(Sigma_2d[0][0]), math.sqrt(Sigma_2d[1][1]))
        min_x = max(0, int(mu_2d[0] - max_extent))
        max_x = min(image_width, int(mu_2d[0] + max_extent))
        min_y = max(0, int(mu_2d[1] - max_extent))
        max_y = min(image_height, int(mu_2d[1] + max_extent))

        Sigma_2d_inv = _inv_2x2(Sigma_2d)
        for y in range(min_y, max_y):
            for x in range(min_x, max_x):
                d = [x - mu_2d[0], y - mu_2d[1]]
                inv_d = _mat_vec(Sigma_2d_inv, d)
                exponent = -0.5 * (d[0] * inv_d[0] + d[1] * inv_d[1])
                image[y][x] += alpha_tilde * math.exp(exponent)
    return image
```

**Parameters:**
*   $\sigma_z$: Axial resolution. Estimated theoretically, numerically, or via experimental calibration. If unknown, assumed equal to scanning step $\delta_z$ satisfying Nyquist criterion ($\sigma_z \approx \delta_z$) [S1, unofficial].
*   $\tau$: Opacity minimal threshold for culling. Default: 0.02 [S1, unofficial].
*   $\lambda$: Weight balancing perceptual (SSIM) and pixel-wise (L1) fidelity. Default: 0.2 [S1, unofficial].
*   $M$: Initial number of Gaussians. Default: 1000k [S1, unofficial].

**Pitfalls:**
*   **Ghosting Artifacts:** Standard 3DGS produces floating artifacts across slices because it discards internal volumetric information. Gaussian Piling prevents this by downweighting primitives far from the focal vicinity via opacity modulation [S1, unofficial].
*   **Degenerate Covariance:** If $\det(\boldsymbol{\Sigma}_{2d}) \le 0$, the Gaussian is degenerate and should be skipped to avoid division by zero or invalid projections [G].
*   **Boundary Conditions:** Ensure bounding box calculations for rasterization respect image boundaries to avoid out-of-bounds memory access [G].

## Operating characteristics
*   **Time Complexity:** The method delivers high-quality results in as few as 3 minutes, up to 11× faster than NeRF-based approaches [S1, unofficial]. The differentiable voxelizer achieves > 100 FPS for real-time query performance [S1, unofficial].
*   **Memory Complexity:** Quantization and compression achieve a 16× reduction over voxel-based storage while retaining full 2D rendering fidelity and volumetric consistency [S1, unofficial].
*   **Strengths:** Preserves high-frequency internal volumetric detail; enforces 3D-to-2D consistency; discards spherical harmonics to reduce parameters per primitive by ~40% and improve geometric fidelity [S1, unofficial].
*   **Limitations:** Designed specifically for slice-based volumetric imaging (e.g., microscopy, ultrasound); not directly applicable to standard multi-view surface reconstruction without modification [S1, unofficial].
*   **When to use:** When reconstructing slice-based volumetric datasets (medical imaging, microscopy) where internal structure preservation and compression are critical [S1, unofficial].
*   **When not to use:** For standard surface rendering from multi-view images where internal volume is irrelevant [S1, unofficial].

## Background
Gaussian Piling (GaussianPile) was introduced to bridge the gap between the high compression ratio of Implicit Neural Representations (INRs) and the fast fitting of 3D Gaussian Splatting (3DGS) for slice-based volumetric imaging [S1, unofficial]. Standard 3DGS is fundamentally designed to model surface appearance from multi-view images and discards internal volumetric information, making it unsuitable for scientific and medical imaging where complete internal structure is paramount [S1, unofficial]. The method unifies 3D Gaussian splatting with an imaging system-aware focus model, incorporating the physical properties of the imaging system (specifically the point spread function) into the rendering pipeline [S1, unofficial]. It is implemented in CUDA and trained with gradient-based optimization [S1, unofficial].

## Sources
[S1] GaussianPile: A Unified Sparse Gaussian Splatting Framework for Slice-based Volumetric Reconstruction, https://doi.org/10.48550/arXiv.2603.20611, fetched 2026-10-27 (unofficial)

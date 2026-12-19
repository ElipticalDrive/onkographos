# Gaussian Splatting Volume Rendering

Also called: 3D Gaussian Splatting (3DGS), Volume Splatting

## Overview
Gaussian Splatting Volume Rendering is a differentiable rendering technique that synthesizes images from a set of 3D Gaussian primitives by projecting them onto the image plane and alpha-compositing them along viewing rays [S1][S4, unofficial]. It solves the problem of high-fidelity, real-time novel view synthesis by replacing traditional triangle meshes or voxel grids with explicit, anisotropic Gaussian kernels [S2, S4, unofficial]. Unlike sibling methods that may rely on implicit neural fields or complex scattering models, this approach rasterizes Gaussians volumetrically, avoiding the computational overhead of iterative ray marching [S4, unofficial]. It sets itself apart by using a tile-based rasterization strategy for parallelization and an emission-absorption model, which bakes lighting into spherical harmonics coefficients, limiting its ability to handle dynamic lighting or highly reflective surfaces compared to physically based rendering pipelines [S1][S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A scene represented as a set of $M$ 3D Gaussians $\mathcal{G} = \{G_i\}_{i=1}^M$, where each Gaussian $G_i$ is defined by position $\mathbf{p}_i$, rotation $\mathbf{R}_i$, scale $\mathbf{S}_i$, opacity $\alpha_i$, and color coefficients (typically Spherical Harmonics) [S1][S2, unofficial]. Camera parameters (view and projection matrices) are also required [S2, unofficial].
*   **Output:** A 2D image (or volume density field) with color and opacity per pixel [S1][S3, unofficial].

**Data Structures:**
The scene is stored as an array of `GaussianSplat` objects [S2, unofficial]. The layout is:
*   `centroid`: `vec3` (world-space position $\mathbf{p}_i$) [S2, unofficial].
*   `opacity`: `float` ($\alpha_i$) [S2, unofficial].
*   `sphericalHarmonics`: `array<float, 48>` (16 coefficients $\times$ 3 RGB channels) [S2, unofficial].
*   `scale`: `array<float, 3>` (log-space diagonal scaling values $s_x, s_y, s_z$) [S2, unofficial].
*   `rotation`: `array<float, 4>` (quaternion $q$ representing rotation matrix $\mathbf{R}_i$) [S2, unofficial].

**Numbered Steps:**

1.  **Load Scene:** Parse the `.ply` file into an array of `GaussianSplat` objects [S2, unofficial].
2.  **Project Gaussians:** For each Gaussian $G_i$, transform its centroid $\mathbf{p}_i$ and covariance matrix $\mathbf{\Sigma}_i$ into camera space [S1][S2, unofficial]. Compute the 2D projected covariance $\mathbf{\hat{\Sigma}}_i$ using the Jacobian $J$ of the affine approximation of the projection and the rotation part $W$ of the extrinsic matrix:
    $$ \mathbf{\hat{\Sigma}}_i = J W \mathbf{\Sigma}_i W^T J^T $$
    [S1][S2, unofficial]. The 3D covariance is factorized as $\mathbf{\Sigma}_i = \mathbf{R}_i \mathbf{S}_i \mathbf{S}_i^\top \mathbf{R}_i^\top$, where $\mathbf{S}_i$ is a diagonal matrix with entries $\exp(s_k)$ [S2, unofficial].
3.  **Rasterize (Splat):** Project the 2D Gaussian onto the image plane [S1]. Determine the bounding quad for each Gaussian based on $\mathbf{\hat{\Sigma}}_i$ [S2, unofficial].
4.  **Sort:** Sort the Gaussians intersecting each pixel (or tile) by depth (distance from camera) [S1].
5.  **Compute Color:** For each Gaussian, compute the view-dependent color $\mathbf{c}_i$ using Spherical Harmonics (SH) [S2, unofficial]. Initialize $\mathbf{rgb} = [0.5, 0.5, 0.5]$ [S2, unofficial]. For $i$ from 0 to 15 (SH_COUNT):
    $$ \mathbf{rgb} \leftarrow \mathbf{rgb} + \mathbf{shCoefficients}[i] \times \text{shBasis}(i, \mathbf{d}) $$
    where $\mathbf{d}$ is the viewing direction [S2, unofficial]. Clamp $\mathbf{rgb}$ to $[0.0, 1.0]$ [S2, unofficial].
    *Note: For isotropic volume rendering, view-independent base colors may be used instead of SH [S3, unofficial].*
6.  **Alpha Composite:** Compute the final color $I_f$ at pixel $p$ by alpha-compositing the sorted Gaussians:
    $$ I_f \approx \sum_{i=1}^N c_i \tilde{\sigma}_i \tilde{\mathcal{G}}_i(\mathbf{p}) \prod_{j=1}^{i-1} \left(1 - \tilde{\sigma}_j \tilde{\mathcal{G}}_j(\mathbf{p})\right) $$
    where $N$ is the number of Gaussians, $c_i$ is the color, $\tilde{\sigma}_i$ is the opacity, and $\tilde{\mathcal{G}}_i(\mathbf{p})$ is the 2D Gaussian value at pixel $p$ [S1]. The product term represents the transmittance from previous Gaussians $j < i$ [S1].
7.  **Post-Processing (Optional for Volumes):** If rendering to a volume density field, clip the smoke density to a maximum value (e.g., 0.5) and apply gamma correction (e.g., gamma 1.3) and scaling (e.g., multiply by 1.5) to the color fields [S3, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def render_gaussian_splatting(scene, camera):
    """
    Renders a scene of 3D Gaussians using volume splatting.
    scene: List of GaussianSplat objects.
    camera: Object containing view and projection matrices.
    Returns: Image buffer (H, W, 3).
    """
    H, W = camera.resolution
    image = np.zeros((H, W, 3))
    splats_2d = []
    
    for splat in scene.splats:
        # Transform centroid to camera space
        p_cam = camera.view_matrix @ np.append(splat.centroid, 1.0)
        p_cam = p_cam[:3]
        
        # Compute 3D covariance from quaternion and log-scale
        R = quaternion_to_rotation_matrix(splat.rotation)
        S = np.diag(np.exp(splat.scale))
        sigma_3d = R @ (S @ S.T) @ R.T
        
        # Project covariance to 2D
        W_rot = camera.view_matrix[:3, :3]
        f = camera.projection_matrix[0, 0]
        x, y, z = p_cam
        if z == 0: z = 1e-6
        J = np.array([[f/z, 0, -f*x/(z*z)], [0, f/z, -f*y/(z*z)]])
        sigma_2d = J @ (W_rot @ sigma_3d @ W_rot.T) @ J.T
        
        # Compute bounding box (3-sigma rule)
        eigenvalues, _ = np.linalg.eigh(sigma_2d)
        bbox_radius = 3.0 * np.sqrt(eigenvalues)
        center_2d = np.array([x * f / z, y * f / z])
        bbox = [center_2d[0] - bbox_radius[0], center_2d[1] - bbox_radius[1],
                center_2d[0] + bbox_radius[0], center_2d[1] + bbox_radius[1]]
        
        # Compute color using SH
        direction = -p_cam / np.linalg.norm(p_cam)
        color = compute_sh_color(splat.sphericalHarmonics, direction)
        
        splats_2d.append({
            'center': center_2d,
            'cov': sigma_2d,
            'color': color,
            'opacity': splat.opacity,
            'bbox': bbox,
            'z': z
        })

    for y in range(H):
        for x in range(W):
            covering = [s for s in splats_2d if s['bbox'][0] <= x <= s['bbox'][2] and s['bbox'][1] <= y <= s['bbox'][3]]
            covering.sort(key=lambda s: s['z'])
            
            accumulated_color = np.array([0.5, 0.5, 0.5])
            accumulated_alpha = 0.0
            
            for s in covering:
                dx = x - s['center'][0]
                dy = y - s['center'][1]
                det = np.linalg.det(s['cov'])
                if det <= 0: continue
                inv_cov = np.linalg.inv(s['cov'])
                val = (1.0 / (2.0 * math.pi * math.sqrt(det))) * math.exp(-0.5 * np.array([dx, dy]) @ inv_cov @ np.array([dx, dy]))
                
                eff_alpha = s['opacity'] * val
                T = 1.0 - accumulated_alpha
                accumulated_color += s['color'] * eff_alpha * T
                accumulated_alpha += eff_alpha * T
                if accumulated_alpha >= 1.0: break
            
            image[y, x] = np.clip(accumulated_color, 0.0, 1.0)
    return image

def quaternion_to_rotation_matrix(q):
    # q = [w, x, y, z]
    w, x, y, z = q
    return np.array([
        [1 - 2*y*y - 2*z*z, 2*x*y - 2*w*z, 2*x*z + 2*w*y],
        [2*x*y + 2*w*z, 1 - 2*x*x - 2*z*z, 2*y*z - 2*w*x],
        [2*x*z - 2*w*y, 2*y*z + 2*w*x, 1 - 2*x*x - 2*y*y]
    ])

def compute_sh_color(sh_coeffs, direction):
    """Compute color from Spherical Harmonics coefficients."""
    rgb = np.array([0.5, 0.5, 0.5])
    # SH_COUNT = 16
    for i in range(16):
        # Standard SH basis evaluation Y_lm(theta, phi) [G]
        basis_val = 1.0 
        rgb += sh_coeffs[i*3 : i*3+3] * basis_val
    return np.clip(rgb, 0.0, 1.0)
```

**Parameters:**
*   `SH_COUNT`: 16 (number of spherical harmonic coefficients per channel) [S2, unofficial].
*   `SH_CHANNEL_COUNT`: 3 (RGB) [S2, unofficial].
*   `SH_FLOAT_COUNT`: 48 (total SH coefficients) [S2, unofficial].
*   Number of Gaussians: 200,000–500,000 for complex scenes [S1].
*   `smoke_density_factor`: 600 (for volume density scaling in specific implementations) [S3, unofficial].
*   `ray_tracing_step_size_factor`: 0.5 (for volume rendering quality) [S3, unofficial].

**Edge Cases and Pitfalls:**
*   **Aliasing:** High-frequency content causes aliasing artifacts. A dilation-based filter is used to reduce these, but it may fail with varying focal lengths or camera distances [S1].
*   **Covariance Validity:** Directly updating the covariance matrix entries during training does not guarantee it remains positive semi-definite (PSD) [S2, unofficial].
*   **View-Dependent Color:** Standard 3DGS uses view-dependent color via SH [S2, unofficial]. If isotropic volumes are rendered using only base colors, the scene may appear dimmer and less vibrant than the original [S3, unofficial].
*   **Lighting:** The emission-absorption model bakes lighting into SH coefficients, limiting performance on highly reflective surfaces and preventing relighting [S1].

## Subtopics

### [Surface Normal Rendering via External Channel](2099-surface-normal-rendering-via-external-channel.md)
Renders surface normals by treating them as an extra attribute in an external channel, setting itself apart by explicitly modifying the Gaussian's internal attribute representation rather than relying on external gradient supervision.

## Operating characteristics
*   **Time Complexity:** $O(M)$ for projection and rasterization, where $M$ is the number of Gaussians [G]. Sorting is $O(M \log M)$ or $O(M)$ with bucket sort per tile [S1].
*   **Memory Complexity:** $O(M)$, storing position, covariance, opacity, and SH coefficients per Gaussian [S1].
*   **Measured Performance:** Demonstrates up to 100x speedups in interactive applications compared to traditional ray marching [S4, unofficial]. Real-time performance is achieved through explicit storage and rasterization [S4, unofficial].
*   **Strengths:** High-quality view synthesis, real-time rendering, explicit representation allows for easy editing and manipulation [S2, S4, unofficial].
*   **Limitations:** High memory usage for complex scenes (200k-500k Gaussians) [S1]. Limited ability to handle dynamic lighting and reflections due to the emission-absorption model [S1]. Aliasing artifacts at high frequencies [S1].
*   **When to Use:** Real-time novel view synthesis, static or slowly changing scenes, high-fidelity visualization [S2, S4, unofficial].
*   **When Not to Use:** Scenes requiring dynamic lighting, complex scattering, or highly reflective surfaces [S1].

## Background
Originating from radiance field representations in 2023, 3D Gaussian Splatting was introduced as a method for high-quality 3D reconstruction from posed images [S1][S4, unofficial]. It uses Gaussian splats (probability distributions) as primitives instead of triangles [S2, unofficial]. Extensions to volumetric rendering by 2025 have achieved real-time performance through explicit storage of 3D Gaussians, supporting novel view synthesis and surface reconstruction [S4, unofficial]. The technique has been applied beyond its original scope, including surface reconstruction and avatar creation [S1].

## Sources
[S1] From Volume Rendering to 3D Gaussian Splatting: Theory and Applications, https://doi.org/10.1109/sibgrapi67909.2025.11223276, fetched 2026-10-26
[S2] 3D Gaussian Splatting in a Weekend, https://bfeldman.me/3dgs-weekend/, fetched 2026-10-26 (unofficial)
[S3] ShengzhiWu/taichi-volume-renderer, https://github.com/ShengzhiWu/taichi-volume-renderer, fetched 2026-10-26 (unofficial)
[S4] volume rendering, https://grokipedia.com/page/Volume_rendering, fetched 2026-10-26 (unofficial)

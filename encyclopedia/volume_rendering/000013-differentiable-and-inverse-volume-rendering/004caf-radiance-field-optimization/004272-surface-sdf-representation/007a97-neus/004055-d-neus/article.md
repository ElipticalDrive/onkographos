# D-NeuS

Also called: Details recovering Neural implicit Surface reconstruction

## Overview
D-NeuS is a volume rendering-based neural implicit surface reconstruction method that recovers fine-level geometric details by extending NeuS with two additional loss functions: a geometry bias loss and a multi-view feature consistency loss [S1, unofficial]. It addresses the ambiguity in geometry and appearance representation inherent in volume rendering by ensuring consistency between the rendered surface points (derived from alpha compositing) and the underlying signed distance field (SDF) zero-crossings [S1, unofficial]. Unlike its parent NeuS, which suffers from geometry bias due to the non-linear transformation of SDF to density, D-NeuS explicitly penalizes this bias and enforces feature consistency on surface points rather than all sampled points, distinguishing it from siblings like HAME-NeRF and NeuS2 [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of multi-view images of a static scene [S1, unofficial].
*   **Outputs:** A trained implicit neural network representing the scene geometry (SDF) and appearance (radiance), from which a mesh can be extracted [S1, unofficial].

**Data Structures and Network Layout:**
1.  **Geometry Network ($f$):** An MLP mapping $\mathbb{R}^3 \to \mathbb{R}$ [S1, unofficial].
    *   Architecture: 8 hidden layers, each with 256 units [S1, unofficial].
    *   Skip connections: From input to the output of the 4th hidden layer [S1, unofficial].
    *   Initialization: Weights initialized to approximate the SDF field of a unit sphere [S1, unofficial].
2.  **Radiance Network ($g$ or $c$):** An MLP mapping spatial position, view direction, normal, and feature vector to color $\mathbb{R}^3$ [S1, unofficial].
    *   Architecture: 4 hidden layers, each with 256 units [S1, unofficial].
    *   Inputs: Spatial point $\mathbf{x}$, view direction $\mathbf{v}$, normal $\mathbf{n}$, and feature vector $\mathbf{z}$ [S1, unofficial].
3.  **Position Encoding:**
    *   Spatial coordinates $\mathbf{x}$: 6 frequencies [S1, unofficial].
    *   View direction $\mathbf{v}$: 4 frequencies [S1, unofficial].
4.  **Feature Consistency:**
    *   Feature channels: $N_c = 32$ [S1, unofficial].
    *   Neighboring views: $N_v = 2$ source views compared against each reference view [S1, unofficial].

**Mathematical Formulation:**
The surface $\mathcal{S}$ is defined as the zero-level set of the SDF $f$:
$$ \mathcal{S} = \{ \mathbf{x} \in \mathbb{R}^3 \mid f(\mathbf{x}) = 0 \} \quad (1) $$

A 3D point on a ray from camera center $\mathbf{o}$ with direction $\mathbf{v}$ is:
$$ \mathbf{x}(t) = \mathbf{o} + t\mathbf{v}, \quad t \ge 0 \quad (2) $$

The normal $\mathbf{n}$ is computed via automatic differentiation of the SDF:
$$ \mathbf{n} = \nabla f(\mathbf{x}) $$

The opaque density $\sigma(t)$ is derived from the SDF using a sigmoid function $\Phi_s$:
$$ \sigma(t) = \max \left( -\frac{d\Phi_s}{dt}(f(\mathbf{x}(t))), 0 \right) \quad (5) $$
where $\Phi_s(x) = (1 + e^{-sx})^{-1}$ and $s^{-1}$ is a trainable standard deviation [S1, unofficial].

**Numbered Steps:**

1.  **Sampling:** For each iteration, sample 512 rays. For each ray, generate 64 coarse points, 64 fine points, and 32 additional points outside the unit sphere (following NeRF++ strategy) [S1, unofficial].
2.  **SDF Evaluation:** Query the geometry network $f$ for all sampled points to obtain SDF values $f(\mathbf{x}(t))$ [S1, unofficial].
3.  **Density and Alpha Compositing:** Compute density $\sigma(t)$ using Eq. (5). Perform volume rendering to accumulate color $C_r$ and alpha weights $w(t)$ [S1, unofficial].
4.  **Surface Point Interpolation:** Find the first zero-crossing of the SDF along the ray. Instead of recursive ray tracing, use locally differentiable linear interpolation between adjacent sampled points where the SDF sign changes to estimate the surface point $\mathbf{x}_s$ [S1, unofficial].
5.  **Feature Extraction:** Extract feature vectors $\mathbf{z}$ from the geometry network $f$ at the surface point $\mathbf{x}_s$ [S1, unofficial].
6.  **Loss Calculation:**
    *   **Photometric Loss:** Standard difference between rendered color and ground truth [S1, unofficial].
    *   **Eikonal Loss:** Regularizes the gradient of the SDF to be unit length [S1, unofficial]. Weight $\alpha = 0.1$ [S1, unofficial].
    *   **Geometry Bias Loss:** Generate additional distance maps during rendering [S1, unofficial]. Back-project these distances to 3D points [S1, unofficial]. Penalize the absolute SDF values predicted by $f$ at these points to encourage consistency between the rendered surface and the implicit surface [S1, unofficial]. Weight $\beta$ varies by stage [S1, unofficial].
    *   **Multi-view Feature Consistency Loss:** Compare feature vectors $\mathbf{z}$ of the surface point $\mathbf{x}_s$ from the reference view with those from $N_v=2$ neighboring source views [S1, unofficial]. Use CNNs for robust feature representation [S1, unofficial]. Weight $\gamma$ varies by stage [S1, unofficial].
7.  **Optimization:** Update network weights using the Adam optimizer [S1, unofficial].
8.  **Mesh Extraction:** After training, apply Marching Cubes to the SDF field $f$ in a bounding box of size $512^3$ voxels [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def mlp_forward(params, x):
    """Forward pass for an MLP with ReLU activations and a skip connection after layer 4."""
    h = x
    for i, (W, b) in enumerate(params):
        h = h @ W.T + b
        if i < len(params) - 1:
            h = np.maximum(h, 0)  # ReLU
            if i == 3:            # Skip connection from input to output of 4th layer
                h = h + x
    return h

def sigmoid_density(sdf, s):
    """Compute density from SDF using the derivative of the logistic CDF."""
    exp_term = np.exp(-s * sdf)
    pdf = s * exp_term / (1 + exp_term)**2
    return np.maximum(pdf, 0.0)

def find_zero_crossing(t_vals, sdf_vals):
    """Find the first zero-crossing along a ray via linear interpolation."""
    signs = np.sign(sdf_vals)
    changes = (signs[:-1] * signs[1:]) < 0
    if not np.any(changes):
        return None
    idx = np.argmax(changes)
    t0, t1 = t_vals[idx], t_vals[idx+1]
    s0, s1 = sdf_vals[idx], sdf_vals[idx+1]
    t_s = t0 - s0 * (t1 - t0) / (s1 - s0)
    return t_s

def compute_normal(params, x):
    """Compute normal via central finite differences."""
    eps = 1e-4
    grad = np.zeros(3)
    for dim in range(3):
        x_plus = x.copy(); x_plus[dim] += eps
        x_minus = x.copy(); x_minus[dim] -= eps
        grad[dim] = (mlp_forward(params, x_plus) - mlp_forward(params, x_minus)) / (2 * eps)
    return grad

def volume_render(rays_o, rays_d, t_vals, geometry_params, radiance_params, s):
    """Perform volume rendering to compute color and weights."""
    # x_all: (num_rays, num_samples, 3)
    x_all = rays_o[:, None, :] + t_vals[None, :, None] * rays_d[:, None, :]
    
    # Evaluate SDF at all points
    sdf_all = np.array([mlp_forward(geometry_params, x) for x in x_all.reshape(-1, 3)]).reshape(x_all.shape[:-1])
    sigma = sigmoid_density(sdf_all, s)
    
    # Compute transmittance and weights
    dt = np.diff(t_vals, axis=0)
    dt = dt[None, :, None]
    alpha = 1.0 - np.exp(-sigma[:, :-1] * dt)
    T = np.cumprod(1.0 - alpha + 1e-10, axis=1)[:, :-1]
    weights = T * alpha
    
    # Compute normals and features
    normals_all = np.array([compute_normal(geometry_params, x) for x in x_all.reshape(-1, 3)]).reshape(x_all.shape[:-1])
    z_all = sdf_all  # Feature vector z from geometry network
    
    # Radiance network: concat(z, v, n) -> color
    def radiance_forward(params, z, v, n):
        input_vec = np.concatenate([z, v, n], axis=-1)
        return mlp_forward(params, input_vec)
        
    c_all = np.array([radiance_forward(radiance_params, z, v, n) 
                      for z, v, n in zip(z_all.reshape(-1, 1), 
                                         rays_d[:, None, :].repeat(x_all.shape[1], axis=1).reshape(-1, 3), 
                                         normals_all.reshape(-1, 3))]).reshape(x_all.shape[:-1] + (3,))
    
    C_r = np.sum(weights * c_all, axis=1)
    return C_r, weights, x_all, sdf_all, normals_all, z_all

def train_step(geometry_params, radiance_params, s, rays_o, rays_d, gt_images, t_coarse, t_fine, t_out, beta, gamma, alpha_eikonal):
    """Single training step computing all losses."""
    t_all = np.concatenate([t_coarse, t_fine, t_out])
    C_r, weights, x_all, sdf_all, normals_all, z_all = volume_render(rays_o, rays_d, t_all, geometry_params, radiance_params, s)
    
    # Photometric loss
    loss_photo = np.mean((C_r - gt_images)**2)
    
    # Eikonal loss
    grad_norms = np.linalg.norm(normals_all, axis=-1)
    loss_eikonal = np.mean((grad_norms - 1)**2)
    
    # Geometry bias loss: penalize absolute SDF at back-projected points
    # Exact back-projection from distance maps not detailed in sources [S1, unofficial]
    bias_points = x_all[:, :len(t_coarse), :]
    loss_bias = np.mean(np.abs(mlp_forward(geometry_params, bias_points.reshape(-1, 3)).reshape(bias_points.shape[:-1])))
    
    # Multi-view feature consistency loss
    t_s = np.array([find_zero_crossing(t_coarse, sdf_all[i, :len(t_coarse)]) for i in range(len(rays_o))])
    valid_mask = t_s is not None
    x_s = rays_o[valid_mask] + t_s[valid_mask, None] * rays_d[valid_mask]
    z_s = mlp_forward(geometry_params, x_s.reshape(-1, 3)).reshape(x_s.shape)
    
    # Placeholder for neighboring view features (in practice, features from Nv=2 source views)
    z_src = z_s 
    loss_feature = np.mean((z_s - z_src)**2)
    
    total_loss = loss_photo + alpha_eikonal * loss_eikonal + beta * loss_bias + gamma * loss_feature
    return total_loss

def extract_mesh(geometry_params, resolution=512):
    """Extract mesh from trained SDF field using Marching Cubes."""
    coords = np.linspace(-1, 1, resolution)
    xx, yy, zz = np.meshgrid(coords, coords, coords)
    grid_coords = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
    sdf_grid = mlp_forward(geometry_params, grid_coords).reshape(resolution, resolution, resolution)
    # Marching Cubes is a standard algorithm, not detailed in sources [S1, unofficial]
    vertices, faces = marching_cubes(sdf_grid, level=0)
    return vertices, faces
```

**Parameters and Typical Values:**
*   **$s$ (Trainable standard deviation inverse):** Initialized to 0.3 [S1, unofficial].
*   **Learning Rate:** $5 \times 10^{-4}$ with warm-up of 5k iterations, cosine decay to $2.5 \times 10^{-5}$ [S1, unofficial].
*   **Optimizer:** Adam [S1, unofficial].
*   **Iterations:** 300k [S1, unofficial].
*   **Eikonal Weight ($\alpha$):** 0.1 (fixed) [S1, unofficial].
*   **Geometry Bias Weight ($\beta$):** 0.01 (0-50k), 0.1 (50k-150k), 0.01 (150k-300k) [S1, unofficial].
*   **Feature Consistency Weight ($\gamma$):** 0.0 (0-50k), 0.5 (50k-150k), 0.05 (150k-300k) [S1, unofficial].
*   **Feature Channels ($N_c$):** 32 [S1, unofficial].
*   **Neighboring Views ($N_v$):** 2 [S1, unofficial].
*   **Mesh Extraction Resolution:** $512^3$ voxels [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** The linear interpolation for zero-crossing must be locally differentiable to allow backpropagation through the surface point selection [S1, unofficial].
*   **Boundaries:** The inclusion of 32 points outside the unit sphere helps handle boundaries and occlusions [S1, unofficial].
*   **Degenerate Input:** Not given in the sources.

## Subtopics

### [MS-NeuS](11716-ms-neus.md)
MS-NeuS integrates the Multi-Space (MS) module into the NeuS framework to address multi-view inconsistency, specifically improving novel view synthesis and the reconstruction of mirror surfaces. It distinguishes itself from its parent [D-NeuS](10217-d-neus.md) by focusing on view-dependent appearance consistency via sub-space decomposition rather than explicit geometric bias or feature consistency losses.

## Operating characteristics
*   **Time Complexity:** Training takes approximately 19 hours on a single NVIDIA Titan RTX for 300k iterations [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Measured Performance:** Rendering an image of resolution $1200 \times 1600$ takes approximately 7 minutes on the described hardware [S1, unofficial]. Mesh extraction takes about 57 seconds [S1, unofficial].
*   **Scaling:** Training takes 19 hours on a single NVIDIA Titan RTX for 300k iterations [S1, unofficial]. Inference for a $1200 \times 1600$ image takes approximately 7 minutes [S1, unofficial].
*   **Strengths:** Recovers high-accuracy surface geometry, especially fine details and complex scenes. On the DTU dataset, D-NeuS achieves a mean Chamfer distance of 32.22, compared to 31.97 for NeuS, and achieves higher PSNR than state-of-the-art methods when evaluated only on pixels inside object masks [S1, unofficial].
*   **Limitations:** Computationally expensive training and inference (7 mins per image). Relies on multi-view consistency which may struggle with highly reflective or textureless surfaces without additional priors (though MS-NeuS addresses this) [S1, unofficial].
*   **When to use:** When high-fidelity geometric reconstruction is required from multi-view images, particularly for complex scenes with fine details [S1, unofficial].
*   **When not:** When real-time rendering is required or when only a small number of views are available (though it uses neighboring views, sparse views may degrade performance) [S1, unofficial].

## Background
D-NeuS builds upon the NeuS method, which itself was designed to improve geometric reconstruction quality by using a signed distance field (SDF) representation [S1, unofficial]. The key insight of D-NeuS is the analysis of geometry bias arising from the transformation of SDF to density for volume rendering, and the proposal of a novel constraint to regularize this bias [S1, unofficial]. It also incorporates multi-view feature consistency using CNNs, inspired by MVSDF, to recover fine local geometric details [S1, unofficial]. The method was evaluated on the DTU and BlendedMVS datasets [S1, unofficial].

## Sources
[S1] WACV 2023 Open Access Repository, https://openaccess.thecvf.com/content/WACV2023/html/Chen_Recovering_Fine_Details_for_Neural_Implicit_Surface_Reconstruction_WACV_2023_paper.html, fetched 2026-10-29 (unofficial)

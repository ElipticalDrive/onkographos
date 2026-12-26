# 3D Gaussian Splatting for CT

Also called: 3D Gaussian Representation-based CT reconstruction, 3DGR-CT, Sparse-view CT reconstruction with a 3D Gaussian representation

## Overview
3D Gaussian Splatting for CT (3DGR-CT) is a sparse-view Computed Tomography (CT) reconstruction method that represents the volumetric density field as a set of learnable 3D Gaussians, optimized via a differentiable CT projector [S1]. It solves the artifacts and noise inherent in sparse-view acquisitions by replacing implicit neural representations (INRs) with an explicit Gaussian basis, enabling precise recovery of physical CT values required for clinical applications like dose calculation [S1]. Unlike standard 3D Gaussian Splatting which uses 2D splatting for novel view synthesis, this method employs NeRF-style volumetric rendering to align with X-ray physics, and unlike INRs, it avoids spectral bias to better reconstruct sharp boundaries [S1].

## How it works
**Inputs:** Sparse-view projection data $P$ [S1].
**Outputs:** A set of 3D Gaussians $\{G_i\}$ defined by parameters $\{\mu_i, \Sigma_i, t_i\}$, representing the reconstructed CT volume [S1].

**Data Structures:**
Each Gaussian $i$ is defined by:
* $\mu_i \in \mathbb{R}^3$: Center coordinate, normalized to $[0,1]$ by dividing by the maximum range [S1].
* $\Sigma_i \in \mathbb{R}^{3 \times 3}$: Covariance matrix, decomposed into scaling vector $s_i \in \mathbb{R}^3$ and rotation quaternion $q_i \in \mathbb{R}^4$ such that $\Sigma_i = R(q_i) S(s_i) S(s_i)^T R(q_i)^T$ [S1].
* $t_i \in \mathbb{R}$: Intensity (CT value), normalized to $[0,1]$ [S1].
* Note: Opacity and Spherical Harmonic coefficients are omitted [S1].

**Numbered Steps:**

1. **FBP-Image-Guided Initialization:**
   * Compute the Filtered Backprojection (FBP) reconstruction $I_{FBP}$ from projection data $P$ [S1].
   * Apply a threshold $\tau$ to exclude empty space: $\bar{I}_{FBP}(X) = I_{FBP}(X) \cdot \pi[I_{FBP}(X) > \tau]$, where $\pi[\cdot]$ is the indicator function [S1].
   * Compute the gradient $\nabla \bar{I}_{FBP}$ of each voxel and rank coordinates by gradient magnitude $\|\nabla \bar{I}_{FBP}(V_i)\|$ [S1].
   * Select voxel coordinates $V_i$ with medium gradient magnitude as initial Gaussian centers, avoiding voxels with very large gradients affected by streaking artifacts [S1].
   * For each initialized center $C_j$, calculate the number of neighbors $N(C_j, r)$ within a radius $r$ [S1].
   * Initialize intensity $t_j$ proportional to the FBP intensity at $C_j$: $t_j = k_t \bar{I}_{FBP}(C_j)$, where $k_t$ is a coefficient [S1].
   * Initialize scaling $\sigma_j$ based on neighbor density: $\sigma_j = k_\sigma \frac{1}{N(C_j, r)}$, where $k_\sigma$ is a coefficient [S1].
   * Set initial scaling vector $s_j = [\sigma_j, \sigma_j, \sigma_j]$ (isotropic) and rotation quaternion $q_j = [1, 0, 0, 0]$ (identity) [S1].
   * Normalize center coordinates $\mu_j$ to $[0,1]$ and intensity $t_j$ to $[0,1]$ [S1].

2. **Differentiable CT Projector (Volumetric Rendering):**
   * Discretize the volume into a voxel grid [S1].
   * Restrict computation to voxels within the 99% (μ ± 3σ) confidence interval of each Gaussian to reduce computational load [S1].
   * The intensity at point $X$ is the sum of contributions from relevant Gaussians:
     $$ I(X | \{G_i\}) = \sum_{i \in \text{neighbors}} t_i \exp \left( -\frac{1}{2} (X - \mu_i)^T \Sigma_i^{-1} (X - \mu_i) \right) $$
     [S1].
   * Project the 3D volume onto 2D detector planes using the known CT geometry (source and detector positions) to generate rendered projections [S1].

3. **Two-Stage Optimization:**
   * **Stage 1 (Low-Resolution):** Sample a grid at $1/2 \times 1/2 \times 1/2$ of the original volume resolution [S1].
   * **Stage 2 (Full-Resolution):** Sample the full voxel grid [S1].
   * **Loss Function:** Minimize discrepancy between rendered projections and ground truth projections using projection loss [S1].
   * **Activation Functions:** Apply sigmoid activation to intensity $t$ to keep values in $[0,1]$ [S1]. Apply exponential activation to scaling $s$ to ensure positive values [S1].
   * **Adaptive Density Control:** During optimization, add or remove Gaussians based on view-space positional gradients and an opacity threshold [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def initialize_gaussians(projection_data, threshold_tau, k_sigma, k_t, neighbor_radius):
    """
    Step 1: FBP-image-guided Gaussian initialization.
    """
    # Standard FBP reconstruction (external step)
    I_fbp = apply_standard_fbp(projection_data)
    
    # Threshold to remove empty space
    mask = (I_fbp > threshold_tau).float()
    I_bar_fbp = I_fbp * mask
    
    # Compute gradients using finite differences
    grad_x = torch.diff(I_bar_fbp, dim=0, prepend=I_bar_fbp[:1])
    grad_y = torch.diff(I_bar_fbp, dim=1, prepend=I_bar_fbp[:, :1])
    grad_z = torch.diff(I_bar_fbp, dim=2, prepend=I_bar_fbp[:, :, :1])
    grad_mag = torch.sqrt(grad_x**2 + grad_y**2 + grad_z**2)
    
    # Flatten and sort voxels by gradient magnitude
    flat_grad = grad_mag.flatten()
    sorted_indices = torch.argsort(flat_grad)
    
    # Select medium gradient voxels (percentiles 20-80)
    num_voxels = len(sorted_indices)
    start_idx = int(num_voxels * 0.2)
    end_idx = int(num_voxels * 0.8)
    selected_flat_indices = sorted_indices[start_idx:end_idx]
    
    # Convert flat indices to 3D coordinates
    voxel_coords_3d = torch.stack(torch.meshgrid(
        torch.arange(I_fbp.shape[0]),
        torch.arange(I_fbp.shape[1]),
        torch.arange(I_fbp.shape[2]),
        indexing='ij'
    ), dim=-1).flatten(0, -2)
    centers = voxel_coords_3d[selected_flat_indices].float()
    
    # Normalize centers to [0, 1]
    max_range = torch.max(centers, dim=0)[0]
    centers_normalized = centers / max_range
    
    # Calculate neighbor count for each center to determine sigma
    dists = torch.cdist(centers_normalized, centers_normalized)
    neighbor_counts = (dists <= neighbor_radius).sum(dim=1)
    
    sigmas = k_sigma / neighbor_counts
    scales = torch.stack([sigmas, sigmas, sigmas], dim=-1) # Isotropic
    rotations = torch.ones((len(centers), 4)) # Identity quaternion [1, 0, 0, 0]
    
    # Initialize intensity
    intensities_raw = I_bar_fbp[centers[:, 0].long(), centers[:, 1].long(), centers[:, 2].long()]
    intensities = k_t * intensities_raw
    
    # Normalize intensity to [0, 1]
    max_intensity = torch.max(intensities)
    if max_intensity > 0:
        intensities_normalized = intensities / max_intensity
    else:
        intensities_normalized = intensities
        
    return {
        'mu': centers_normalized,
        's': scales,
        'q': rotations,
        't': intensities_normalized
    }

def render_projection(gaussians, camera_params, volume_grid_shape):
    """
    Step 2: Differentiable CT Projector (Volumetric Rendering).
    """
    mu = gaussians['mu']
    s = gaussians['s']
    q = gaussians['q']
    t = gaussians['t']
    
    # Decompose covariance: Sigma = R S S^T R^T
    R = quaternion_to_rotation_matrix(q)
    S = torch.diag_embed(s)
    Sigma = R @ S @ S.transpose(-2, -1) @ R.transpose(-2, -1)
    Sigma_inv = torch.inverse(Sigma)
    
    # Create voxel grid coordinates
    grid_coords = torch.stack(torch.meshgrid(
        torch.arange(volume_grid_shape[0]),
        torch.arange(volume_grid_shape[1]),
        torch.arange(volume_grid_shape[2]),
        indexing='ij'
    ), dim=-1).float()
    grid_flat = grid_coords.view(-1, 3)
    
    # Initialize volume intensity
    volume_intensity = torch.zeros(grid_flat.shape[0], device=mu.device)
    
    # Iterate over Gaussians
    for i in range(len(mu)):
        center = mu[i]
        cov_inv = Sigma_inv[i]
        intensity_val = t[i]
        
        diff = grid_flat - center
        dist_sq = torch.sum(diff @ cov_inv * diff, dim=1)
        
        # Restrict computation to 99% (μ ± 3σ) confidence interval
        sigma_val = s[i, 0]
        mask = torch.norm(diff, dim=1) <= (3.0 * sigma_val)
        
        exponent = -0.5 * dist_sq
        gaussian_vals = torch.exp(exponent)
        
        volume_intensity[mask] += intensity_val * gaussian_vals[mask]
        
    volume_3d = volume_intensity.view(volume_grid_shape)
    
    # Project to 2D using CT geometry (standard differentiable ray-casting)
    projection = apply_differentiable_ct_projector(volume_3d, camera_params)
    
    return projection

def optimize(gaussians, projection_data, original_volume_shape, num_iterations_per_stage, camera_params):
    """
    Step 3: Two-Stage Optimization.
    """
    optimizer = torch.optim.Adam(gaussians.values(), lr=0.01)
    
    for stage in range(2):
        if stage == 0:
            grid_shape = tuple(s // 2 for s in original_volume_shape)
        else:
            grid_shape = original_volume_shape
            
        for iteration in range(num_iterations_per_stage):
            optimizer.zero_grad()
            
            rendered_proj = render_projection(gaussians, camera_params, grid_shape)
            
            loss = torch.nn.functional.mse_loss(rendered_proj, projection_data)
            
            loss.backward()
            optimizer.step()
            
            gaussians['t'] = torch.sigmoid(gaussians['t'])
            gaussians['s'] = torch.exp(gaussians['s'])
            
            gaussians = apply_adaptive_density_control(gaussians)
            
    return gaussians

# Standard FBP algorithm (external step)
def apply_standard_fbp(projection_data):
    # Not given in the sources.
    pass

# Differentiable ray-casting / Siddons algorithm (external step)
def apply_differentiable_ct_projector(volume_3d, camera_params):
    # Not given in the sources.
    pass

# Adaptive density control based on gradients (external step)
def apply_adaptive_density_control(gaussians):
    # Not given in the sources.
    pass

def quaternion_to_rotation_matrix(q):
    # Converts quaternion [w, x, y, z] to 3x3 rotation matrix
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = torch.zeros((q.shape[0], 3, 3), device=q.device)
    R[:, 0, 0] = 1 - 2 * (y**2 + z**2)
    R[:, 0, 1] = 2 * (x*y - w*z)
    R[:, 0, 2] = 2 * (x*z + w*y)
    R[:, 1, 0] = 2 * (x*y + w*z)
    R[:, 1, 1] = 1 - 2 * (x**2 + z**2)
    R[:, 1, 2] = 2 * (y*z - w*x)
    R[:, 2, 0] = 2 * (x*z - w*y)
    R[:, 2, 1] = 2 * (y*z + w*x)
    R[:, 2, 2] = 1 - 2 * (x**2 + y**2)
    return R
```

**Parameters:**
* $\tau$: Threshold for FBP image void exclusion. Value not given in the sources.
* $k_t, k_\sigma$: Coefficients for intensity and scaling initialization. Value not given in the sources.
* $r$: Neighbor radius for density estimation. Value not given in the sources.
* Resolution: Original volume size (e.g., $256 \times 256 \times 256$). Low-res stage uses $1/2 \times 1/2 \times 1/2$ [S1].

**Edge Cases and Pitfalls:**
* **Affine Approximation Error:** Standard 3D Gaussian Splatting uses an affine approximation to project 3D Gaussians to 2D, which introduces errors unacceptable for precise CT value recovery [S1]. This method avoids this by using volumetric rendering [S1].
* **PyTorch Slicing Limitations:** Standard PyTorch slicing requires patches of common size, which is inefficient for varying $3\sigma$ confidence intervals. A customized CUDA kernel is required for acceleration [S1].
* **Spectral Bias:** Unlike INRs, this method does not suffer from spectral bias, allowing better reconstruction of sharp boundaries [S1].

## Operating characteristics
* **Time Complexity:** Faster than Instant-NGP/INR methods. The customized CUDA kernel achieves a 10x speedup and order-of-magnitude memory reduction compared to standard PyTorch slicing for Gaussian contributions [S1].
* **Memory Complexity:** Reduced by an order of magnitude compared to naive PyTorch implementations due to the $3\sigma$ bounding box optimization [S1].
* **Performance:** Outperforms state-of-the-art INR-based methods in reconstruction accuracy and convergence speed on diverse datasets (chest, abdomen, foot, jaw, head, vertebrae) [S1].
* **Strengths:** Precise CT value recovery (critical for dose calculation), real-time physical simulation capability, robustness to sparse-view artifacts, no spectral bias [S1].
* **Limitations:** Requires a differentiable CT projector implementation; volumetric rendering is inherently slower than 2D splatting (mitigated by CUDA optimization) [S1].
* **When to use:** Sparse-view CT reconstruction where radiation dose must be minimized, and precise quantitative CT values are required for clinical applications [S1].

## Background
* **Origin:** Proposed by Yingtai Li et al. in "3DGR-CT: Sparse-view CT reconstruction with a 3D Gaussian representation" [S1].
* **History:** Inspired by the success of 3D Gaussian Splatting in novel view synthesis (Kerbl et al., 2023) [S1]. It addresses limitations of Implicit Neural Representations (INRs) in CT, such as spectral bias and high computational costs, and adapts 3D Gaussians for volumetric physics rather than 2D appearance [S1].
* **Usage:** Sparse-view CT reconstruction, enabling real-time physical simulation, surgical planning, and personalized treatment strategies [S1].

## Sources
[S1] 3DGR-CT: Sparse-view CT reconstruction with a 3D Gaussian representation, https://doi.org/10.1016/j.media.2025.103585, fetched 2026-10-26

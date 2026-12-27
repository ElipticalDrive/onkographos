# Polynomial Motion Field

Also called: Hierarchical motion model, Parametric Motion Field, Polynomial warp field

## Overview
The Polynomial Motion Field parametrizes temporal deformation in dynamic volume rendering by representing voxel displacement as a polynomial function of time [S1]. It solves the problem of reconstructing dynamic scenes from sparse or limited angular views by warping a static canonical volume to specific time instances, enabling differentiable optimization of motion parameters alongside scene geometry [S1]. It differs from sibling methods by using explicit global polynomial coefficients rather than learned neural networks or piecewise splines [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of sinogram measurements at $N$ time points; a canonical density field $\hat{\sigma}$ (often initialized via a static reconstruction or neural implicit representation); a base resolution $\alpha$ for the motion field [S1].
*   **Output:** A motion coefficient tensor $C$ and the rendered dynamic volume $\sigma(\mathbf{x}, t)$ for any $t \in [0, 1]$ [S1].

**Data Structures:**
*   **Motion Coefficient Tensor $C$:** Dimensions $\mathbb{R}^{\beta^3 \times k \times 3}$ [S1].
    *   $\beta^3$: Number of voxels in the target resolution volume [S1].
    *   $k$: Polynomial order (degree) [S1].
    *   $3$: Spatial dimensions ($x, y, z$) [S1].
    *   Layout: $C_{i,j,l}$ stores the $j$-th polynomial coefficient for the $l$-th spatial dimension at voxel index $i$ [S1].

**Numbered Steps:**

1.  **Time Sampling:** Define $N$ time samples $t_i$ linearly spaced within $[0, 1]$, where $N$ is the number of angular measurements or training frames [S1].
2.  **Hierarchical Initialization:** Initialize the motion field at a coarse base resolution $\alpha$ (where $\alpha < \beta$) [S1]. The initial tensor $C_\alpha$ has dimensions $\mathbb{R}^{\alpha^3 \times k \times 3}$ [S1].
3.  **Polynomial Warp Computation:** For a specific time $t_i$, compute the warp field $W(C, t_i)$ using the polynomial expansion:
    $$
    W(C, t_i) = \sum_{j=0}^{k} C_j t_i^j
    $$
    where $C_j$ is the slice $C(:, j, :)$ containing all coefficients of order $j$ for all voxels and dimensions [S1]. The result $W(C, t_i)$ is in $\mathbb{R}^{\beta^3 \times 3}$, representing the displacement vector for each voxel [S1].
4.  **Canonical Warping:** Warp the canonical density field $\hat{\sigma}$ using the computed displacement [S1]. The density at world position $\mathbf{x}$ at time $t_i$ is obtained by querying the canonical field at the deformed coordinate via a differentiable grid sampling function: $\sigma(\mathbf{x}, t_i) = fn(W(C, t_i), \hat{\sigma})$ [S1].
5.  **Hierarchical Upsampling:** To refine the motion field from resolution $\alpha_i$ to $\alpha_{i+1}$, apply linear upsampling $U$:
    $$
    C_{\alpha_{i+1}} = U(C_{\alpha_i})
    $$
    where $U: \mathbb{R}^{\alpha_i^3 \times k \times 3} \to \mathbb{R}^{\alpha_{i+1}^3 \times k \times 3}$ [S1]. This process is repeated iteratively (e.g., $2^3 \to 4^3 \to 8^3 \to 16^3$) during training [S1].
6.  **Optimization:** Optimize $C$ and $\hat{\sigma}$ by minimizing the difference between rendered projections and measured sinograms [S1]. Random time sampling during optimization encourages the polynomial coefficients to fit a continuous motion representation [S1].

**Parameters:**
*   **Polynomial Order $k$:** Typically $k=5$ is sufficient for deformable and periodic motion [S1].
*   **Base Resolution $\alpha$:** Initial coarse resolution for hierarchical estimation (e.g., $8^3$) [S1].
*   **Target Resolution $\beta$:** Final resolution of the volume (e.g., $256^3$) [S1].

**Pitfalls:**
*   **Upsampling Limitation:** Due to the parametric representation, upsampling the motion field itself is constrained to simple trilinear interpolation, which may limit accuracy compared to other interpolation methods [S1].
*   **Resolution Scaling:** Estimating the warp field directly at full resolution $\beta^3$ results in poor motion reconstruction; the hierarchical coarse-to-fine approach is necessary [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def polynomial_warp(C, t):
    """
    Compute the warp field W for time t given coefficient tensor C.
    C: Tensor of shape (num_voxels, k+1, 3)
    t: Scalar time value in [0, 1]
    Returns: Warp field W of shape (num_voxels, 3)
    """
    # C has shape (N, k+1, 3). We compute sum(C_j * t^j) for j=0..k
    # Powers of t: [t^0, t^1, ..., t^k]
    powers = torch.tensor([t**j for j in range(C.shape[1])], device=C.device)
    # powers shape: (k+1,)
    
    # Element-wise multiplication and sum over the polynomial order dimension
    # C shape: (N, k+1, 3)
    # powers shape: (k+1,) -> broadcast to (1, k+1, 1)
    W = torch.sum(C * powers.unsqueeze(0).unsqueeze(-1), dim=1)
    return W

def hierarchical_upsample(C_coarse, target_voxels):
    """
    Upsample the coefficient tensor C from coarse to target resolution.
    C_coarse: Tensor of shape (N_coarse, k+1, 3)
    target_voxels: Integer number of target voxels (assumes cubic volume)
    Returns: Tensor of shape (target_voxels, k+1, 3)
    """
    # Reshape to 3D grid for interpolation
    # Assume cubic volume for simplicity in upsampling logic
    side_coarse = int(C_coarse.shape[0]**(1/3))
    side_target = int(target_voxels**(1/3))
    
    # Reshape to (1, (k+1)*3, side, side, side) for trilinear interpolation
    # Note: Standard grid_sample or F.interpolate expects (N, C, H, W, D)
    # Here we flatten the k and 3 dimensions into the channel dimension
    C_flat = C_coarse.permute(0, 2, 1).reshape(C_coarse.shape[0], -1, side_coarse, side_coarse, side_coarse)
    
    # Upsample spatial dimensions using trilinear interpolation
    C_upsampled = F.interpolate(C_flat, size=(side_target, side_target, side_target), mode='trilinear', align_corners=False)
    
    # Reshape back to (target_voxels, k+1, 3)
    C_upsampled = C_upsampled.reshape(target_voxels, 3, C_coarse.shape[1]).permute(0, 2, 1)
    return C_upsampled

def render_dynamic_volume(C, canonical_field, t, target_resolution):
    """
    Render the dynamic volume at time t.
    C: Coefficient tensor (target_voxels, k+1, 3)
    canonical_field: Tensor of shape (1, 1, res, res, res) representing V_0
    t: Time value
    target_resolution: Side length of the cubic volume
    """
    # 1. Compute warp
    W = polynomial_warp(C, t)
    
    # 2. Create grid of world coordinates
    # Generate coordinates x, y, z in [-1, 1]
    grid = torch.stack(torch.meshgrid(
        torch.linspace(-1, 1, target_resolution),
        torch.linspace(-1, 1, target_resolution),
        torch.linspace(-1, 1, target_resolution),
        indexing='ij'
    ), dim=-1)
    
    # 3. Apply warp: canonical_coord = world_coord - warp
    # Note: W needs to be reshaped to match grid
    W_grid = W.reshape(target_resolution, target_resolution, target_resolution, 3)
    canonical_coords = grid - W_grid
    
    # 4. Query canonical field at canonical_coords
    # Using trilinear interpolation (grid_sample)
    # grid_sample expects normalized coordinates in [-1, 1]
    density = F.grid_sample(canonical_field, canonical_coords.unsqueeze(0), mode='trilinear', padding_mode='border', align_corners=True)
    
    return density.squeeze()
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [S1] Optimization cost depends on the number of polynomial coefficients and the number of training iterations [G].
*   **Memory Complexity:** $O(V \cdot k \cdot 3)$ for the coefficient tensor $C$, which is significantly lower than storing full deformation fields for every time step [S1].
*   **Measured Performance:** The method allows optimization on low-resolution measurements (e.g., $80^3$) at 10 time frames, and upsampling to high resolutions (e.g., $256^3$) at 90 time frames, bypassing substantial GPU memory requirements [S1].
*   **Strengths:** Differentiable, efficient memory usage due to parametric representation, enables arbitrary frame rate upsampling post-optimization [S1].
*   **Limitations:** Limited by polynomial order $k$; may not capture highly complex, non-smooth motions. Upsampling accuracy is limited by trilinear interpolation [S1].
*   **When to Use:** Dynamic CT reconstruction from sparse/limited views, deformable and periodic motion [S1].
*   **When Not to Use:** Highly non-polynomial, discontinuous, or extremely complex non-rigid motion where splines or neural fields are more appropriate [G].

## Background
The Polynomial Motion Field was introduced in the context of dynamic CT reconstruction from limited views using implicit neural representations [S1]. It addresses the challenge of reconstructing objects from limited views, which is traditionally more challenging than sparse view sampling [S1]. The method leverages the assumption that scene motion can be approximated by low-order polynomials, allowing for efficient parameterization and optimization [S1].

## Sources
[S1] Dynamic CT Reconstruction from Limited Views with Implicit Neural Representations and Parametric Motion Fields, https://doi.org/10.1109/iccv48922.2021.00226, fetched 2026-10-26

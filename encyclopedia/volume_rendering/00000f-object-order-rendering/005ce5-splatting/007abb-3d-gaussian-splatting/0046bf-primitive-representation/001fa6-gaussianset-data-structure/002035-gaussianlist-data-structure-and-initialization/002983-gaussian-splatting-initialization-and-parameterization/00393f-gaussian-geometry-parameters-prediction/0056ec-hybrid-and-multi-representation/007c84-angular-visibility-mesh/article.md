# Angular Visibility Mesh


## Overview
The Angular Visibility Mesh is a data structure that maintains a discretized visibility field over a sphere for each Gaussian, used to estimate visibility based on angular proximity to viewing rays [S1, unofficial]. It computes a visibility scalar for each Gaussian by comparing the Gaussian's mean position relative to the camera against a fixed spherical grid of directions [S1, unofficial].

## How it works
**Inputs and Outputs**
- **Input**: Gaussian means $\mu \in \mathbb{R}^3$, camera center $C \in \mathbb{R}^3$, spherical grid parameters ($N_\theta, N_\phi$), concentration parameter $\kappa$ [S1, unofficial].
- **Output**: Visibility scalar $V \in [0, 1]$ for each Gaussian [S1, unofficial].

**Data Structures**
1. **Spherical Grid Directions** (`spherical_directions`):
    - Shape: $(N_\theta \times N_\phi, 3)$ [S1, unofficial].
    - Content: 3D unit vectors for the spherical grid points [S1, unofficial].
2. **Spherical Visibility** (`spherical_visibility`):
    - Shape: $(N, N_\theta \times N_\phi)$ [S1, unofficial].
    - Content: Log-likelihoods for $N$ Gaussians across the spherical grid [S1, unofficial].

**Parameters**
- $N_\theta$: Number of discrete theta bins (azimuthal angle), default 5 [S1, unofficial].
- $N_\phi$: Number of discrete phi bins (polar angle), default 10 [S1, unofficial].
- $\kappa$: Concentration parameter for the likelihood function, default 1.5 [S1, unofficial].
- $\epsilon$: Epsilon for numerical stability, default $10^{-8}$ [S1, unofficial].

**Algorithm Steps**
1. **Initialize Spherical Grid**: Generate $\theta$ values from $0$ to $2\pi$ and $\phi$ values from $0$ to $\pi$ using uniform sampling [S1, unofficial]. Create a meshgrid with `indexing='ij'` [S1, unofficial]. Convert to Cartesian coordinates: $x = \cos(\theta)\sin(\phi)$, $y = \sin(\theta)\sin(\phi)$, $z = \cos(\phi)$ [S1, unofficial]. Stack and reshape to $(N_\theta \times N_\phi, 3)$ [S1, unofficial].
2. **Generate Camera Rays**: For each Gaussian mean, compute the direction vector as $d = \mu - C$ [S1, unofficial]. Normalize using $\epsilon$ to avoid division by zero: $v = d / (\|d\| + \epsilon)$ [S1, unofficial].
3. **Compute Similarity**: Duplicate `spherical_directions` to shape $(N, D, 3)$ and $v$ to shape $(N, D, 3)$ where $D = N_\theta \times N_\phi$ [S1, unofficial]. Compute the dot product along the last dimension: $S = \sum v \cdot \text{spherical\_directions}$ [S1, unofficial]. Result shape is $(N, D)$ [S1, unofficial].
4. **Compute Angular Visibility**: Apply the concentration formula $\text{ang\_vis} = \exp(\kappa \cdot S - \kappa)$ [S1, unofficial]. If $S < 0$, visibility is physically zero [S1, unofficial].
5. **Query PDF**: Find the nearest spherical direction index for each Gaussian by taking $\text{argmax}(S)$ [S1, unofficial]. Extract the nearest spherical direction vectors [S1, unofficial]. Compute $\phi_{\text{nearest}} = \arccos(z)$ and $\theta_{\text{nearest}} = \text{atan2}(y, x) \pmod{2\pi}$ [S1, unofficial]. Map $(\theta_{\text{nearest}}, \phi_{\text{nearest}})$ to grid indices using the inverse of the grid generation logic [S1, unofficial]. Retrieve log-visibility from `spherical_visibility` using row indices and computed indices [S1, unofficial]. Return $V = 1.0 - \exp(\text{log\_vis})$ [S1, unofficial].
6. **Compute V0**: Sum all log-visibility values across the spherical grid dimension and divide by the total number of grid points ($N_\theta \times N_\phi$) [S1, unofficial].

**Pitfalls**
- Similarity values (dot products) may slightly exceed $[-1, 1]$ due to floating-point errors; assert $\max(S) \le 1 + 10^{-3}$ and $\min(S) \ge -1 - 10^{-3}$ [S1, unofficial].
- Division by zero in ray normalization is handled by adding $\epsilon = 10^{-8}$ to the norm [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import math

def compute_angular_visibility(
    gaussian_means: torch.Tensor,      # Shape: (N, 3)
    camera_center: torch.Tensor,       # Shape: (3,)
    spherical_visibility: torch.Tensor, # Shape: (N, D) where D = N_theta * N_phi
    num_theta: int = 5,
    num_phi: int = 10,
    kappa: float = 1.5,
    epsilon: float = 1e-8
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Computes angular visibility and V0 for Gaussians based on camera proximity.
    """
    N = gaussian_means.shape[0]
    D = num_theta * num_phi
    
    # 1. Initialize Spherical Grid
    theta_vals = torch.linspace(0, 2 * math.pi, num_theta)
    phi_vals = torch.linspace(0, math.pi, num_phi)
    theta_grid, phi_grid = torch.meshgrid(theta_vals, phi_vals, indexing='ij')
    
    x = torch.cos(theta_grid) * torch.sin(phi_grid)
    y = torch.sin(theta_grid) * torch.sin(phi_grid)
    z = torch.cos(phi_grid)
    
    spherical_directions = torch.stack([x, y, z], dim=-1).reshape(-1, 3)  # (D, 3)
    
    # 2. Generate Camera Rays
    directions = gaussian_means - camera_center.unsqueeze(0)  # (N, 3)
    norms = torch.norm(directions, dim=1, keepdim=True) + epsilon
    camera_rays = directions / norms  # (N, 3)
    
    # 3. Compute Similarity
    spherical_directions_dupl = spherical_directions.unsqueeze(0).expand(N, -1, -1)  # (N, D, 3)
    camera_rays_dupl = camera_rays.unsqueeze(1).expand(-1, D, -1)  # (N, D, 3)
    
    similarity = torch.sum(spherical_directions_dupl * camera_rays_dupl, dim=-1)  # (N, D)
    
    # Clamp to handle floating-point errors [G]
    similarity = torch.clamp(similarity, -1.0 - 1e-3, 1.0 + 1e-3)
    
    # 4. Compute Angular Visibility Formula
    ang_vis = torch.exp(kappa * similarity - kappa)  # (N, D)
    # Physical constraint: visibility is zero if dot product < 0 [S1, unofficial]
    ang_vis = torch.where(similarity < 0, torch.zeros_like(ang_vis), ang_vis)
    
    # 5. Query PDF
    nearest_indices = torch.argmax(similarity, dim=1)  # (N,)
    nearest_dirs = spherical_directions[nearest_indices]  # (N, 3)
    
    z_nearest = nearest_dirs[:, 2]
    y_nearest = nearest_dirs[:, 1]
    x_nearest = nearest_dirs[:, 0]
    
    phi_nearest = torch.acos(torch.clamp(z_nearest, -1.0, 1.0))
    theta_nearest = torch.atan2(y_nearest, x_nearest) % (2 * math.pi)
    
    # Map to grid indices using inverse of linspace generation [G]
    theta_idx = torch.clamp(torch.round((theta_nearest / (2 * math.pi)) * (num_theta - 1)).long(), 0, num_theta - 1)
    phi_idx = torch.clamp(torch.round((phi_nearest / math.pi) * (num_phi - 1)).long(), 0, num_phi - 1)
    
    # meshgrid with indexing='ij' flattens as row-major: index = theta_idx * num_phi + phi_idx
    grid_indices = theta_idx * num_phi + phi_idx  # (N,)
    
    # Retrieve log-visibility
    log_vis_values = spherical_visibility[torch.arange(N), grid_indices]  # (N,)
    
    # Return visibility scalar
    visibility = 1.0 - torch.exp(log_vis_values)  # (N,)
    
    # 6. Compute V0
    v0 = torch.sum(spherical_visibility, dim=1) / D  # (N,)
    
    return visibility, v0
```

## Operating characteristics
Not given in the sources.

## Background
The method originates from the `gavis` repository [S1, unofficial]. Further historical details are not given in the sources.

## Sources
[S1] xsj01/gavis, https://github.com/xsj01/gavis, fetched 2026-11-04 (unofficial)

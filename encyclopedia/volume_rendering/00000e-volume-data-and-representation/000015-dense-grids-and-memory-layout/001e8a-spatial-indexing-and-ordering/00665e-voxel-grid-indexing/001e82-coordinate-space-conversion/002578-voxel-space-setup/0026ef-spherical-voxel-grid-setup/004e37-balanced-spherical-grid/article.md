# Balanced Spherical Grid

Also called: Balanced Spherical Feature Grid, EgoNeRF grid, Yin and Yang grid

## Overview
The Balanced Spherical Grid is a neural volume representation tailored for egocentric omnidirectional view synthesis that replaces Cartesian grids to solve the inefficiency of uniform resolution in large-scale unbounded scenes [S1]. It avoids polar singularities by combining two offset quasi-uniform spherical grids (Yin and Yang) and handles unbounded depth by partitioning the radial dimension exponentially and placing an environment map at infinity [S1]. Unlike Cartesian feature grids which suffer from non-uniform ray-grid hits and wasted memory on distant objects, this method aligns with egocentric rays and enables factorization for performance enhancement [S1].

## How it works
**Inputs and Outputs**
*   **Inputs:** A set of egocentric panoramic images with corresponding camera parameters (position and orientation) [S1].
*   **Outputs:** A radiance field representation defined by a density grid $G_\sigma$ and an appearance grid $G_a$, allowing the computation of volume density $\sigma(\mathbf{x})$ and color $c(\mathbf{x}, \mathbf{d})$ for any 3D position $\mathbf{x}$ and viewing direction $\mathbf{d}$ [S1].

**Data Structures**
The representation consists of two grids, $G_\sigma$ and $G_a$, built upon the balanced spherical coordinate system [S1].

1.  **Density Grid ($G_\sigma$):**
    *   **Layout:** $\mathbb{R}^{2N_y^r \times N_y^\theta \times N_y^\phi}$ [S1].
    *   **Content:** Single channel storing explicit volume density values [S1].
    *   **Dimensions:**
        *   Radial: $2N_y^r$ (combining Yin and Yang radial partitions) [S1].
        *   Angular: $N_y^\theta \times N_y^\phi$ (partitions for colatitude and longitude) [S1].

2.  **Appearance Grid ($G_a$):**
    *   **Layout:** $\mathbb{R}^{2N_y^r \times N_\theta^y \times N_\phi^y \times C}$ [S1].
    *   **Content:** $C$-dimensional neural appearance features [S1].
    *   **Dimensions:** Same spatial dimensions as $G_\sigma$, plus the feature dimension $C$ [S1].

**Coordinate System and Grid Construction**
The grid uses spherical coordinates $(r, \theta, \phi)$ where $\theta$ is colatitude and $\phi$ is longitude [S1]. To avoid singularities at the poles found in naive spherical grids, the angular domain is covered by two overlapping grids: Yin and Yang [S1].

1.  **Yin Grid Angular Domain:**
    Defined by the ranges:
    $$ \pi/4 \leq \theta \leq 3\pi/4 $$
    $$ -3\pi/4 \leq \phi \leq 3\pi/4 $$
    [S1]

2.  **Yang Grid Angular Domain:**
    The Yang grid is an offset version of the Yin grid [S1]. Its axis is located at the equator of the Yin grid [S1]. The coordinate transformation from Yang to Yin is defined by the matrix $M$:
    $$ \begin{bmatrix} x^{\text{Yin}} \\ y^{\text{Yin}} \\ z^{\text{Yin}} \end{bmatrix} = M \begin{bmatrix} x^{\text{Yang}} \\ y^{\text{Yang}} \\ z^{\text{Yang}} \end{bmatrix}, \quad M = \begin{bmatrix} -1 & 0 & 0 \\ 0 & 0 & 1 \\ 0 & 1 & 0 \end{bmatrix} $$
    [S1]

3.  **Angular Partition Sizes:**
    For a grid $y \in \{\text{Yin, Yang}\}$, the partition sizes are uniform in angles:
    $$ \Delta \theta^y = \frac{\pi}{2} \frac{1}{N_\theta^y} $$
    $$ \Delta \phi^y = \frac{3\pi}{2} \frac{1}{N_\phi^y} $$
    where $N_\theta^y$ and $N_\phi^y$ are the number of partitions for $\theta$ and $\phi$ respectively [S1].

4.  **Radial Partitions:**
    The radial direction is partitioned exponentially to cover large spaces and maintain similar cell lengths in angular and radial directions [S1].
    *   **Formula:**
        $$ r_i^y = r_0 k^{i-1} $$
        $$ r_{\max} = r_0 k^{N_r^y-1} $$
    *   **Parameters:**
        *   $r_0$: Radius of the first spherical shell. For distances less than $r_0$, the grid interval is set to $r_0$ [S1].
        *   $k$: Exponential growth constant [S1].
        *   $N_r^y$: Number of radial partitions for grid $y$ [S1].
        *   $R_{\max}$: Radius of the scene bounding sphere, limiting the size of the environment representation [S1].

5.  **Environment Map:**
    An environment map $E \in \mathbb{R}^{H \times W \times 3}$ is placed at infinite depth to represent unbounded scenes (e.g., skies) [S1]. The spherical grid remains bounded by $R_{\max}$ [S1].

**Radiance Field Evaluation**
The volume density $\sigma(\mathbf{x})$ and appearance features are retrieved via trilinear interpolation $\mathcal{T}$ from the explicit feature grids $G_\sigma$ and $G_a$, respectively, and color is decoded by a small MLP $f_{\text{MLP}}$ [S1]:
$$ \sigma(\mathbf{x}) = \mathcal{T}(G_\sigma, \mathbf{x}) $$
$$ c(\mathbf{x}, \mathbf{d}) = f_{\text{MLP}}(\mathcal{T}(G_a, \mathbf{x}), \mathbf{d}) $$
[S1]

**Hierarchical Sampling**
To efficiently sample sparse occupied regions without allocating additional memory for a coarse grid, the method exploits the dense geometry feature grid $G_\sigma$ [S1]:
1.  **Coarse Sampling:** The hierarchical sampling strategy first samples coarse points along the ray to obtain a density estimate [S1].
2.  **Coarse Density Estimation:** The coarse density estimate is obtained from a coarser version of $G_\sigma$ which is generated on-the-fly by applying a non-learnable convolution [S1].
3.  **Fine Sampling:** Fine points are sampled with importance sampling based on the coarse density estimate [S1].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_grid_params(N_theta, N_phi, N_r, r0, k):
    """Compute angular partition sizes and radial scale boundaries."""
    delta_theta = (np.pi / 2) / N_theta
    delta_phi = (3 * np.pi / 2) / N_phi
    # r_i = r0 * k^(i-1) for i=1..N_r. In 0-indexed array: scales[i] = r0 * k^i
    radial_scales = r0 * (k ** np.arange(N_r))
    return delta_theta, delta_phi, radial_scales

def yang_to_yin_transform(x, y, z):
    """Apply coordinate transformation matrix M from Yang to Yin basis."""
    return -x, z, y

def cartesian_to_spherical(x, y, z):
    """Convert Cartesian coordinates to spherical (r, theta, phi)."""
    r = np.sqrt(x**2 + y**2 + z**2)
    theta = np.arccos(np.clip(z / r, -1.0, 1.0)) if r > 0 else 0.0
    phi = np.arctan2(y, x)
    return r, theta, phi

def get_grid_indices(x, y, z, delta_theta, delta_phi, radial_scales, grid_type='Yin'):
    """Determine grid cell indices for a point, handling Yin/Yang bounds."""
    if grid_type == 'Yang':
        x, y, z = yang_to_yin_transform(x, y, z)
    r, theta, phi = cartesian_to_spherical(x, y, z)

    # Check Yin bounds (applies to both grids after transform)
    if not (np.pi/4 <= theta <= 3*np.pi/4):
        return None
    if not (-3*np.pi/4 <= phi <= 3*np.pi/4):
        return None

    # Angular indices (uniform partitioning)
    idx_theta = int((theta - np.pi/4) / delta_theta)
    idx_phi = int((phi + 3*np.pi/4) / delta_phi)
    # Clamp to valid range
    idx_theta = max(0, min(idx_theta, N_theta - 1))
    idx_phi = max(0, min(idx_phi, N_phi - 1))

    # Radial index (exponential partitioning)
    if r < radial_scales[0]:
        idx_r = 0
    else:
        # r_i = r0 * k^(i-1) => i = log(r/r0)/log(k) + 1
        # 0-indexed: idx = floor(log(r/r0)/log(k))
        idx_r = int(np.log(r / radial_scales[0]) / np.log(radial_scales[1] / radial_scales[0]))
        idx_r = max(0, min(idx_r, len(radial_scales) - 1))

    return idx_r, idx_theta, idx_phi

def trilinear_interpolate(grid_tensor, idx_r, idx_theta, idx_phi, x, y, z, delta_theta, delta_phi, radial_scales, grid_type='Yin'):
    """Perform trilinear interpolation from the feature grid tensor."""
    if grid_type == 'Yang':
        x, y, z = yang_to_yin_transform(x, y, z)
    r, theta, phi = cartesian_to_spherical(x, y, z)

    # Clamp indices to valid interpolation range
    idx_r = max(0, min(idx_r, grid_tensor.shape[0] - 2))
    idx_theta = max(0, min(idx_theta, grid_tensor.shape[1] - 2))
    idx_phi = max(0, min(idx_phi, grid_tensor.shape[2] - 2))

    # Cell boundaries
    r_min = radial_scales[idx_r]
    r_max = radial_scales[idx_r + 1]
    theta_min = np.pi/4 + idx_theta * delta_theta
    theta_max = theta_min + delta_theta
    phi_min = -3*np.pi/4 + idx_phi * delta_phi
    phi_max = phi_min + delta_phi

    # Compute interpolation weights (0 to 1)
    w_r = (r - r_min) / (r_max - r_min) if r_max != r_min else 0.0
    w_theta = (theta - theta_min) / (theta_max - theta_min) if theta_max != theta_min else 0.0
    w_phi = (phi - phi_min) / (phi_max - phi_min) if phi_max != phi_min else 0.0

    # Fetch 8 corner values with boundary clamping
    def get_val(dr, dt, dp):
        ir = idx_r + dr
        it = idx_theta + dt
        ip = idx_phi + dp
        ir = max(0, min(ir, grid_tensor.shape[0] - 1))
        it = max(0, min(it, grid_tensor.shape[1] - 1))
        ip = max(0, min(ip, grid_tensor.shape[2] - 1))
        return grid_tensor[ir, it, ip]

    v000 = get_val(0, 0, 0)
    v001 = get_val(0, 0, 1)
    v010 = get_val(0, 1, 0)
    v011 = get_val(0, 1, 1)
    v100 = get_val(1, 0, 0)
    v101 = get_val(1, 0, 1)
    v110 = get_val(1, 1, 0)
    v111 = get_val(1, 1, 1)

    # Trilinear interpolation
    v00 = v000 * (1 - w_phi) + v001 * w_phi
    v01 = v010 * (1 - w_phi) + v011 * w_phi
    v10 = v100 * (1 - w_phi) + v101 * w_phi
    v11 = v110 * (1 - w_phi) + v111 * w_phi

    v0 = v00 * (1 - w_theta) + v01 * w_theta
    v1 = v10 * (1 - w_theta) + v11 * w_theta

    return v0 * (1 - w_r) + v1 * w_r
```

## Operating characteristics
*   **Time Complexity:** Faster convergence compared to MLP-based methods (NeRF, mip-NeRF 360) and higher performance than Cartesian grid methods (TensoRF, DVGO) [S1]. The factorization of feature tensors into vectors and matrices further enhances performance [S1].
*   **Memory Complexity:** Lower memory footprint than Cartesian grids for large-scale scenes because resolution adapts to distance (coarse for far, fine for near) [S1]. No additional memory is allocated for a coarse density grid; the dense geometry feature grid $G_\sigma$ is reused for coarse sampling [S1].
*   **Strengths:** Efficient for large-scale unbounded scenes; avoids polar artifacts; aligns with egocentric camera rays; fast training and rendering [S1].
*   **Limitations:** Bounded by $R_{\max}$ for the spherical grid part; requires egocentric omnidirectional input [S1].
*   **When to use:** Egocentric view synthesis, VR asset creation from casual 360 video, large-scale indoor/outdoor environments [S1].
*   **When not to use:** Non-egocentric views, scenes where Cartesian symmetry is preferred, or when unbounded depth exceeds the environment map's utility [S1].

## Background
The Balanced Spherical Grid was introduced in EgoNeRF by Yin et al. in 2023 [S1]. It was developed to address the limitations of Cartesian feature grids in representing large-scale real-world environments for VR assets, specifically the inefficiency of uniform resolution and non-uniform ray-grid hits in egocentric scenarios [S1]. The method builds on recent acceleration techniques for NeRF using feature grids [S1].

## Sources
[S1] Balanced Spherical Grid for Egocentric View Synthesis, https://doi.org/10.1109/cvpr52729.2023.01592, fetched 2026-10-29

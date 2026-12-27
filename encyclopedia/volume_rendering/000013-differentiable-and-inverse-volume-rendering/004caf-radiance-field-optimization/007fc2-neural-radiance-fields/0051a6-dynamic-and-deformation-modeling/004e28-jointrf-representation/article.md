# JointRF Representation

Also called: JointRF

## Overview
JointRF is a compact residual feature grid representation for dynamic Neural Radiance Fields (NeRF) designed to handle large motions and long sequences while minimizing temporal redundancy [S1]. Unlike canonical space methods that warp features back to a static canonical volume—approaches that are fragile to large motions and topological changes—JointRF uses residual grids to represent temporal variations directly, handling large motions without compromising quality [S1]. It decomposes the radiance field into a basis feature grid capturing signal commonality and a coefficient feature grid depicting spatial variations, enabling efficient compression and rendering of volumetric video [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A sequence of dynamic radiance field frames over time $t=1 \dots N$ [S1].
*   **Output:** A set of feature grids (Basis $B$, Coefficient $C$, Residual $R$) and a small Multi-Layer Perceptron (MLP) $\Phi$ that reconstructs density $\sigma$ and color $c$ for any query point [S1].

**Data Structures:**
The representation organizes the sequence into Groups of Feature grids (GOF) [S1]. Each GOF $G$ is a collection of successive grids $\{f_t\}_{t=1}^{N_{\text{GOF}}}$ [S1].
1.  **Keyframe ($t=1$):** Represented by a long-reference basis feature grid $B_1$ and a coefficient feature grid $C_1$ [S1].
2.  **Subsequent Frames ($1 < t \le N_{\text{GOF}}$):** Represented by a compact residual feature grid $R_t$ and a coefficient feature grid $C_t$ [S1].

**Grid Layout:**
*   $B_t, C_t, R_t$: 3D feature grids (typically trilinearly interpolated). The exact resolution and channel dimensions are not specified in the sources [S1].
*   $\Phi$: A "tiny MLP" that takes the Hadamard product of interpolated coefficients and basis features, along with the viewing direction $d$, to predict $(c, \sigma)$ [S1].

**Numbered Steps:**
1.  **Grouping:** Divide the long sequence of dynamic radiance field frames into multiple continuous Groups of Feature grids (GOF) [S1].
2.  **Keyframe Initialization:** For the first frame $t=1$ of each GOF, initialize the long-reference basis feature grid $B_1$ and the coefficient feature grid $C_1$ [S1].
3.  **Residual Calculation:** For each subsequent frame $t$ ($1 < t \le N$) in the GOF, compute or learn the compact residual feature grid $R_t$ [S1]. $R_t$ indicates the compensation for errors and newly observed regions between the keyframe's basis grid and the current frame's basis grid [S1].
4.  **Basis Reconstruction:** Calculate the basis feature grid for the current frame $t$ by adding the residual compensation to the keyframe's basis grid:
    $$
    B_t = B_1 + R_t
    $$
5.  **Radiance Field Query:** For a query point $\mathbf{x}$ and viewing direction $d$, retrieve the interpolated features from the coefficient grid $C_t$ and the reconstructed basis grid $B_t$ [S1]. Compute the Hadamard product and pass through the MLP $\Phi$:
    $$
    (c, \sigma) = \Phi(\text{interp}(\mathbf{x}, C_t) \circ \text{interp}(\mathbf{x}, B_t), d)
    $$
    where $\text{interp}(\cdot)$ is the trilinear interpolation function on the grids and $\circ$ denotes the Hadamard product [S1].
6.  **Rendering:** Use the predicted density $\sigma$ and color $c$ in the standard volume rendering equation to compute the pixel color [S1].

**Formulas:**
*   **Feature Reconstruction:**
    $$
    B_t = B_1 + R_t \quad \text{for } t > 1
    $$
    $$
    (c, \sigma) = \Phi(\text{interp}(\mathbf{x}, C_t) \circ \text{interp}(\mathbf{x}, B_t), d) \quad \text{[S1]}
    $$
*   **Volume Rendering:**
    $$
    \hat{c}(r) = \sum_{i=1}^{N} T_i (1 - \exp(-\sigma_i \delta_i)) c_i
    $$
    where $T_i = \exp(-\sum_{j=1}^{i-1} \sigma_j \delta_j)$, $\delta_i$ is the distance between adjacent samples, $c_i$ is color, and $\sigma_i$ is density [S1].

**Parameters:**
*   **GOF Size:** The number of frames per Group of Feature grids is a grouping parameter; the exact size is not specified in the sources [S1].
*   **Grid Resolution:** Not given in the sources [S1].
*   **MLP Architecture:** Described as "tiny" but specific layer sizes/activations are not given [S1].

**Edge Cases and Pitfalls:**
*   **Coefficient Residuals:** Learning the residuals of the coefficient grid $C_t$ holds no physical significance; only the basis grid residuals are modeled [S1].
*   **Large Motions:** The method handles large motions while concurrently diminishing temporal redundancy [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def trilinear_interp(grid, x):
    """Standard trilinear interpolation on a 3D grid at continuous point x [G]."""
    ix, iy, iz = [int(v) for v in x]
    fx, fy, fz = [v - int(v) for v in x]
    # Blend 8 neighboring grid values based on fractional coordinates
    c000 = grid[ix, iy, iz]
    c100 = grid[ix+1, iy, iz]
    c010 = grid[ix, iy+1, iz]
    c110 = grid[ix+1, iy+1, iz]
    c001 = grid[ix, iy, iz+1]
    c101 = grid[ix+1, iy, iz+1]
    c011 = grid[ix, iy+1, iz+1]
    c111 = grid[ix+1, iy+1, iz+1]
    c00 = c000 * (1-fx) + c100 * fx
    c01 = c001 * (1-fx) + c101 * fx
    c10 = c010 * (1-fx) + c110 * fx
    c11 = c011 * (1-fx) + c111 * fx
    c0 = c00 * (1-fy) + c10 * fy
    c1 = c01 * (1-fy) + c11 * fy
    return c0 * (1-fz) + c1 * fz

def sample_uniform(ray_origin, ray_direction, num_samples, near, far):
    """Uniform sampling along a ray [G]."""
    t_vals = near + (far - near) * (i / (num_samples - 1)) for i in range(num_samples)
    return ray_origin + t_vals[:, None] * ray_direction

def jointrf_query(x, d, t, gof_data):
    """Query the JointRF representation for point x and direction d at time t."""
    B1 = gof_data['B1']
    C1 = gof_data['C1']
    R_list = gof_data['R']
    C_list = gof_data['C']
    Phi = gof_data['Phi']
    
    if t == 1:
        B_t = B1
        C_t = C1
    else:
        R_t = R_list[t - 2]
        B_t = B1 + R_t
        C_t = C_list[t - 2]
        
    feat_C = trilinear_interp(C_t, x)
    feat_B = trilinear_interp(B_t, x)
    feat_combined = feat_C * feat_B
    sigma, c = Phi(feat_combined, d)
    return sigma, c

def volume_render_jointrf(ray_origin, ray_direction, t, gof_data, num_samples, near, far):
    """Render a single ray using JointRF."""
    points = sample_uniform(ray_origin, ray_direction, num_samples, near, far)
    deltas = [0.0] + [float('inf')] * (num_samples - 1)
    for i in range(1, num_samples):
        deltas[i] = points[i] - points[i-1]
        deltas[i] = torch.norm(deltas[i], dim=-1, keepdim=True)
        
    sigma_list = []
    c_list = []
    for p in points:
        sigma, c = jointrf_query(p, ray_direction, t, gof_data)
        sigma_list.append(sigma)
        c_list.append(c)
        
    # Standard volume rendering integration [G]
    alpha = 1.0 - torch.exp(-sigma_list * deltas)
    weights = alpha * torch.cumprod(torch.cat([torch.ones_like(alpha[:1]), 1.0 - alpha[:-1] + 1e-10]), dim=0)
    color = torch.sum(weights * c_list, dim=0)
    return color
```

## Subtopics

### Deformation Field Parametrization
Focuses on how the deformation field $\mathbf{D}$ is parameterized (e.g., MLPs, grids) [12731-deformation-field-parametrization.md]. JointRF avoids explicit deformation fields by using residual grids in the live frame space [S1, 12731-deformation-field-parametrization.md].

### Dynamic Scene Representation
General methods for representing dynamic scenes [13340-dynamic-scene-representation.md]. JointRF is a specific instance using residual basis expansion [S1, 13340-dynamic-scene-representation.md].

### Deformable Neural Radiance Fields (Nerfies)
Uses canonical space warping [13428-deformable-neural-radiance-fields-nerfies.md]. JointRF is preferred when large motions make warping fragile [S1, 13428-deformable-neural-radiance-fields-nerfies.md].

### D-TensoRF
Uses tensor decomposition for dynamic scenes [13781-d-tensorf.md]. JointRF uses residual grids instead of tensor factors [S1, 13781-d-tensorf.md].

### SE(3) Deformation Field
Uses rigid body transformations [13996-se-3-deformation-field.md]. JointRF handles non-rigid large motions via residuals [S1, 13996-se-3-deformation-field.md].

### Deformable Models
General class of deformable representations [24457-deformable-models.md]. JointRF is a specific neural representation optimized for compression [S1, 24457-deformable-models.md].

## Operating characteristics
*   **Time Complexity:** Rendering requires evaluating the MLP $\Phi$ and interpolating from two grids per sample [S1]. The reconstruction of $B_t$ is an addition operation [S1]. Parallel rendering of non-keyframes is facilitated since each frame depends only on the keyframe $B_1$ and its own residual/coefficients [S1].
*   **Memory Complexity:** Significantly reduced compared to storing full feature grids for every frame [S1]. Only the keyframe grids ($B_1, C_1$) and compact residuals ($R_t$) are stored [S1]. The residuals are designed to be sparse or low-entropy for efficient compression [S1].
*   **Measured Performance:** Achieves superior compression performance and improved quality against previous methods for long sequences and arbitrary motions [S1].
*   **Strengths:** Handles large motions without compromising quality; diminishes temporal redundancy; enables parallel rendering of non-keyframes; supports streamable dynamic radiance fields [S1].
*   **Limitations:** Learning residuals of the coefficient grid $C_t$ is physically meaningless and not done; relies on the assumption of temporal commonality within GOFs [S1].
*   **When to use:** Long sequences of dynamic scenes with large motions where canonical warping fails and compression efficiency is critical [S1].

## Background
JointRF was proposed in 2024 by researchers including Qiang Hu and Xiaoyun Zhang from Shanghai Jiao Tong University [S1]. It was introduced as an end-to-end joint optimization scheme for dynamic NeRF representation and compression [S1]. The work addresses challenges in storing and transmitting volumetric video, particularly for sequences involving arbitrary motions and long durations [S1]. It builds upon the limitations of canonical space methods (fragile to large motions) and 4D spatial-temporal domain extensions [S1].

## Sources
[S1] JOINTRF: End-To-End Joint Optimization for Dynamic Neural Radiance Field Representation and Compression, https://doi.org/10.1109/icip51287.2024.10647336, fetched 2026-10-26

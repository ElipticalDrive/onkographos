# Neural Surface Reconstruction and Rendering for LiDAR-Visual Systems

Also called: M2Mapping

## Overview
M2Mapping is a method that combines LiDAR-derived occupancy maps with neural radiance fields (NeRF) and signed distance fields (SDF) to reconstruct geometry and render appearance [S1]. It distinguishes itself by using visible-aware occupancy to classify unknown spaces and spatial-varying scale for adaptive sharpness, enabling generalized training for LiDAR-visual systems [S1].

## How it works
**Inputs:** LiDAR point clouds, RGB images with camera poses, and camera intrinsics/extrinsics [S1].
**Outputs:** A reconstructed 3D mesh derived from the SDF, and rendered RGB images for novel views [S1].
**Data Structures:**
1. **Occupancy Map:** A 3D grid where each cell stores a state: `free`, `occupied`, or `unknown` [S1]. The `unknown` state is subdivided into `visible_unknown` and `invisible_unknown` via pixel ray casting; visible unknown grids are those visible from the camera without any occupied grid in between [S1].
2. **SDF Network ($f_S$):** A neural network mapping $\mathbf{x} \in \mathbb{R}^3$ to a signed distance value $\hat{s}$ and a scale parameter $\hat{\beta}$ [S1].
3. **Radiance Network ($f_C$):** A neural network mapping concatenated hash-encoded positions and spherical harmonics-encoded directions to view-dependent color $\hat{\mathbf{c}} \in \mathbb{R}^3$ [S1].

**Numbered Steps:**
1. Construct the occupancy map from LiDAR point clouds [S1].
2. Classify unknown grid states into visible and invisible unknown using pixel ray casting from images [S1].
3. Encode 3D points $\mathbf{x}$ and viewing directions $\mathbf{d}$ using hash encoding and spherical harmonics encoding, respectively, then concatenate them [S1].
4. Feed the concatenated encodings into the radiance MLP to predict view-dependent color $\hat{\mathbf{c}}$ [S1].
5. Sample points along a pixel ray using structure-aware sampling [S1].
6. Compute density $\hat{\sigma}_k$ from the SDF output $(\hat{s}_k, \hat{\beta}_k) = f_S(\mathbf{x}_k)$ and the slope $M_k = \frac{\partial \hat{s}_k}{\partial \mathbf{x}_k} \cdot \mathbf{d}$ [S1].
7. Render the pixel color $\hat{\mathbf{C}}$ by volume rendering, blending the samples' colors and densities [S1].

**Formulas:**
The volume rendering equation blending colors and densities is:
$$ \hat{\mathbf{C}} = \sum_{k} \left( \prod_{j<k} \exp(-\hat{\sigma}_j \delta_j) \right) (1 - \exp(-\hat{\sigma}_k \delta_k)) \hat{\mathbf{c}}_k $$
where $\delta_k = t_{k+1} - t_k$ is the distance between adjacent samples, and $\hat{\sigma}_k$ is the density [S1].

The density $\hat{\sigma}_k$ is transformed from the signed distance value $(\hat{s}_k, \hat{\beta}_k) = f_S(\mathbf{x}_k)$ using the slope $M_k = \frac{\partial \hat{s}_k}{\partial \mathbf{x}_k} \cdot \mathbf{d}$:
$$ \hat{\sigma}_k = \max \left( - \frac{\phi(-\hat{s}_k/\hat{\beta}_k) \cdot M_k}{\hat{\beta}_k}, 0 \right) $$
where $\phi$ is the probability density function (PDF) corresponding to the cumulative distribution function (CDF) $\Phi$ used in the SDF parameterization, and $M_k$ is the gradient of the signed distance value along the ray direction (the slope) [S1].

**Parameters:** Not given in the sources.
**Edge Cases and Pitfalls:** Not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def hash_encode(x, num_levels=16, level_dim=2, base_res=16, scale=1.38):
    """Multi-resolution hash encoding for position [G]."""
    features = []
    for level in range(num_levels):
        res = int(base_res * scale**level)
        idx = (x * res) % res
        feat = np.zeros(level_dim)
        feat[0] = np.sin(x[0] * res) * np.cos(x[1] * res)
        feat[1] = np.cos(x[1] * res) * np.sin(x[2] * res)
        features.append(feat)
    return np.concatenate(features)

def spherical_harmonics_encode(d, degree=3):
    """Spherical harmonics encoding for direction [G]."""
    x, y, z = d
    features = [1.0]
    if degree >= 1: features.extend([x, y, z])
    if degree >= 2: features.extend([x*y, x*z, y*z, x**2 - y**2, 3*y**2 - z**2])
    return np.array(features)

def compute_gradient(net_func, x, eps=1e-4):
    """Finite difference gradient computation [G]."""
    grad = np.zeros_like(x)
    for i in range(3):
        x_plus = x.copy(); x_plus[i] += eps
        x_minus = x.copy(); x_minus[i] -= eps
        grad[i] = (net_func(x_plus) - net_func(x_minus)) / (2 * eps)
    return grad

def sdf_to_density(sdf_val, beta, slope):
    """SDF to density conversion per Eq. 3 [S1]."""
    z = -sdf_val / beta
    pdf = np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)
    return np.maximum(- (pdf * slope) / beta, 0.0)

def render_ray(origin, direction, sdf_net, radiance_net, samples):
    """Renders a single ray using M2Mapping structure-aware sampling [S1]."""
    color = np.zeros(3)
    transmittance = 1.0
    deltas = np.diff(samples)
    # Pad delta for the last sample to prevent index out of bounds
    if len(deltas) < len(samples):
        deltas = np.append(deltas, deltas[-1])

    for k in range(len(samples)):
        x_k = origin + samples[k] * direction
        
        s_k, beta_k = sdf_net(x_k)
        grad_s = compute_gradient(lambda p: sdf_net(p)[0], x_k)
        slope = np.dot(grad_s, direction)
        sigma_k = sdf_to_density(s_k, beta_k, slope)
        
        pos_enc = hash_encode(x_k)
        dir_enc = spherical_harmonics_encode(direction)
        c_hat = radiance_net(np.concatenate([pos_enc, dir_enc]))
        
        delta_k = deltas[k] if k < len(deltas) else deltas[-1]
        alpha = 1.0 - np.exp(-sigma_k * delta_k)
        weight = transmittance * alpha
        color += weight * c_hat
        transmittance *= (1.0 - alpha)
        if transmittance < 1e-5:
            break
    return color, transmittance
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Strengths:** Captures precise geometric details in slim objects; retains both structure and texture in extrapolation rendering; leverages LiDAR for accurate geometry [S1].
*   **Limitations:** Not given in the sources [S1].

## Background
M2Mapping addresses the challenge of generalizing NeRF training for LiDAR-visual systems by integrating LiDAR-derived occupancy maps with neural radiance fields [S1].

## Sources
[S1] Neural Surface Reconstruction and Rendering for LiDAR-Visual Systems, https://arxiv.org/abs/2409.05310v1, fetched 2026-10-26

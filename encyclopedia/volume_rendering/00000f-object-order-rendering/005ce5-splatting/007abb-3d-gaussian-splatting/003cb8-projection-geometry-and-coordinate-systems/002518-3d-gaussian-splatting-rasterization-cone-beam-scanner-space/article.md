# 3D Gaussian Splatting Rasterization (Cone-Beam/Scanner Space)

Also called: Cone-beam Gaussian Rasterization, Radiative Gaussian Projection, Transformation module in X-ray rasterization, X-ray Rasterization

## Overview
This method renders X-ray projections by integrating 3D Gaussians along cone-beam ray paths, resulting in a sum of 2D Gaussians rather than alpha-compositing [S1]. It adapts the local affine approximation of perspective projection to cone-beam CT geometry, enabling analytical integration of 3D density into 2D detector space [S1]. Unlike standard 3D Gaussian Splatting which learns integrated density in the 2D image plane, this method preserves the actual 3D density by applying a covariance-dependent scaling factor, preventing integration bias during tomographic reconstruction [S1].

## How it works
**Inputs:**
- 3D Gaussian kernels defined by position $\mathbf{p}_i \in \mathbb{R}^3$, covariance $\boldsymbol{\Sigma}_i \in \mathbb{R}^{3 \times 3}$, and density $\rho_i \in \mathbb{R}$ [S1].
- Scanner parameters: Source-to-detector distance $LSD$, source-to-object distance $LSO$, rotation angle $\theta$, and detector physical dimensions $D_x, D_y$ [S1].

**Outputs:**
- 2D projection image $I_r(\mathbf{r})$ composed of summed 2D Gaussian contributions [S1].

**Data Structures:**
- **Gaussian Kernel:** Struct containing $\mathbf{p}_i$ (3 floats), $\boldsymbol{\Sigma}_i$ (6 floats, symmetric), $\rho_i$ (1 float) [S1].
- **Scanner Configuration:** Struct containing $LSD, LSO, \theta, D_x, D_y$ (floats) [S1].

**Steps:**

1.  **Define Scanner Space:**
    Establish a coordinate system where the origin is the X-ray source and the z-axis points to the projection center [S1]. The transformation matrix $\mathbf{T}$ from world space to scanner space is defined as:
    $$
    \mathbf{T} = \begin{bmatrix} \mathbf{W} & \mathbf{t} \\ \mathbf{0}^\top & 1 \end{bmatrix}
    $$
    where:
    $$
    \mathbf{W} = \begin{bmatrix} 1 & 0 & 0 \\ 0 & -\cos \theta & -\sin \theta \\ 0 & \sin \theta & -\cos \theta \end{bmatrix}, \quad \mathbf{t} = \begin{bmatrix} 0 \\ LSO \\ 0 \end{bmatrix}
    $$
    Here, $\theta$ is the rotation angle of the X-ray source/detector around the z-axis [S1].

2.  **Transform to Scanner Space:**
    Transform the 3D mean and covariance to scanner space using $\mathbf{T}$:
    $$
    \tilde{\mathbf{p}}_i = \mathbf{T} \mathbf{p}_i \quad (\text{homogeneous multiplication})
    $$
    $$
    \tilde{\boldsymbol{\Sigma}}_i = \mathbf{W} \boldsymbol{\Sigma}_i \mathbf{W}^\top
    $$
    The source notes specify $\tilde{\boldsymbol{\Sigma}}_i = \mathbf{J}_i \mathbf{W} \boldsymbol{\Sigma}_i \mathbf{W}^\top \mathbf{J}_i^\top$ in one instance but clarify in the derivation that $\mathbf{J}_i$ is applied for the local affine approximation in ray space [S1]. The initial transformation to scanner space uses $\mathbf{W}$ [S1].

3.  **Local Affine Approximation (Ray Space):**
    To facilitate analytical integration, viewing rays are assumed parallel to the third coordinate axis in ray space [S1]. Apply a local affine approximation using the Jacobian $\mathbf{J}_i$ of the projection mapping $\phi$ at $\tilde{\mathbf{p}}_i$ [S1]. The covariance in ray space $\hat{\boldsymbol{\Sigma}}_i$ is computed as:
    $$
    \hat{\boldsymbol{\Sigma}}_i = \mathbf{J}_i \tilde{\boldsymbol{\Sigma}}_i \mathbf{J}_i^\top
    $$
    The position is mapped via $\phi$:
    $$
    \hat{\mathbf{p}}_i = \phi(\tilde{\mathbf{p}}_i)
    $$
    The Jacobian $\mathbf{J}_i$ follows the standard pinhole camera formulation adapted for cone-beam geometry, similar to Eq. 29 in [69] (EWA Splatting) [S1]. Specifically, for a point $\tilde{\mathbf{p}}_i = (\tilde{x}, \tilde{y}, \tilde{z})^\top$, the projection to 2D coordinates $(u, v)$ on the detector plane involves scaling by focal lengths derived from FOV [S1].

4.  **Compute 2D Gaussian Parameters:**
    Drop the third row and column of the ray-space covariance and position to obtain the 2D parameters [S1]:
    $$
    \hat{\mathbf{p}}_{2D} = [\hat{p}_x, \hat{p}_y]^\top
    $$
    $$
    \hat{\boldsymbol{\Sigma}}_{2D} = \begin{bmatrix} \hat{\Sigma}_{xx} & \hat{\Sigma}_{xy} \\ \hat{\Sigma}_{xy} & \hat{\Sigma}_{yy} \end{bmatrix}
    $$
    Calculate the projected density $\hat{\rho}_i$ by scaling the original 3D density $\rho_i$ with the factor $\mu_i$:
    $$
    \mu_i = \sqrt{\frac{2\pi |\tilde{\boldsymbol{\Sigma}}_i|}{|\hat{\boldsymbol{\Sigma}}_{2D}|}}
    $$
    $$
    \hat{\rho}_i = \mu_i \rho_i
    $$
    This scaling ensures that the integral of the 3D Gaussian along the ray equals the integral of the resulting 2D Gaussian, preserving the actual 3D density [S1].

5.  **Rasterization:**
    Render the projection by summing the 2D Gaussians [S1]. The pixel value $I_r(\mathbf{r})$ at detector coordinate $\mathbf{r}$ is:
    $$
    I_r(\mathbf{r}) = \sum_{i=1}^{M} G_{2i}(\mathbf{r} | \hat{\rho}_i, \hat{\mathbf{p}}_{2D}, \hat{\boldsymbol{\Sigma}}_{2D})
    $$
    where $G_{2i}$ is the 2D Gaussian probability density function scaled by $\hat{\rho}_i$:
    $$
    G_{2i}(\mathbf{r}) = \frac{\hat{\rho}_i}{2\pi \sqrt{|\hat{\boldsymbol{\Sigma}}_{2D}|}} \exp\left( -\frac{1}{2} (\mathbf{r} - \hat{\mathbf{p}}_{2D})^\top \hat{\boldsymbol{\Sigma}}_{2D}^{-1} (\mathbf{r} - \hat{\mathbf{p}}_{2D}) \right)
    $$
    This avoids alpha-compositing, treating the output as a linear sum of densities [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_fov(detector_width, detector_height, lsd):
    """Compute Field of View angles."""
    fov_x = 2 * np.arctan(detector_width / (2 * lsd))
    fov_y = 2 * np.arctan(detector_height / (2 * lsd))
    return fov_x, fov_y

def transform_to_scanner_space(p_3d, sigma_3d, theta, lso):
    """
    Transform 3D Gaussian from world space to scanner space.
    p_3d: (3,) array
    sigma_3d: (3, 3) array
    theta: rotation angle
    lso: source-to-object distance
    """
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    W = np.array([
        [1, 0, 0],
        [0, -cos_t, -sin_t],
        [0, sin_t, -cos_t]
    ])
    
    t = np.array([0, lso, 0])
    
    p_3d_homo = np.append(p_3d, 1)
    T = np.block([[W, t.reshape(3, 1)], [np.zeros((1, 3)), 1]])
    p_scanner_homo = T @ p_3d_homo
    p_scanner = p_scanner_homo[:3]
    
    sigma_scanner = W @ sigma_3d @ W.T
    
    return p_scanner, sigma_scanner, W

def project_to_ray_space(p_scanner, sigma_scanner, fov_x, fov_y, detector_width, detector_height):
    """
    Apply local affine approximation to project to 2D ray space.
    """
    x, y, z = p_scanner
    
    fx = detector_width / (2 * np.tan(fov_x / 2))
    fy = detector_height / (2 * np.tan(fov_y / 2))
    
    if z <= 0:
        return None, None, None
        
    J = np.array([
        [fx / z, 0, -fx * x / (z**2)],
        [0, fy / z, -fy * y / (z**2)]
    ])
    
    sigma_2d = J @ sigma_scanner @ J.T
    
    p_2d_x = fx * (x / z)
    p_2d_y = fy * (y / z)
    p_2d = np.array([p_2d_x, p_2d_y])
    
    return p_2d, sigma_2d, J

def rasterize_gaussian(p_2d, sigma_2d, rho_3d, sigma_scanner):
    """
    Compute the 2D Gaussian contribution for a pixel.
    """
    det_3d = np.linalg.det(sigma_scanner)
    det_2d = sigma_2d[0, 0] * sigma_2d[1, 1] - sigma_2d[0, 1]**2
    
    if det_2d <= 0:
        return None
        
    mu = np.sqrt(2 * np.pi * abs(det_3d) / abs(det_2d))
    rho_2d = mu * rho_3d
    
    inv_sigma = np.linalg.inv(sigma_2d)
    norm = rho_2d / (2 * np.pi * np.sqrt(abs(det_2d)))
    
    return norm, inv_sigma, p_2d

def render_projection(gaussians, scanner_params):
    """
    Main rasterization loop.
    """
    lsd = scanner_params['lsd']
    lso = scanner_params['lso']
    theta = scanner_params['theta']
    dx = scanner_params['dx']
    dy = scanner_params['dy']
    
    fov_x, fov_y = compute_fov(dx, dy, lsd)
    
    projected_gaussians = []
    
    for g in gaussians:
        p_3d = g['p']
        sigma_3d = g['sigma']
        rho_3d = g['rho']
        
        p_scanner, sigma_scanner, _ = transform_to_scanner_space(p_3d, sigma_3d, theta, lso)
        
        p_2d, sigma_2d, _ = project_to_ray_space(p_scanner, sigma_scanner, fov_x, fov_y, dx, dy)
        
        if p_2d is None:
            continue
            
        result = rasterize_gaussian(p_2d, sigma_2d, rho_3d, sigma_scanner)
        if result is None:
            continue
            
        norm, inv_sigma, mean = result
        projected_gaussians.append({
            'mean': mean,
            'inv_sigma': inv_sigma,
            'norm': norm
        })
        
    return projected_gaussians
```

**Edge Cases and Pitfalls:**
- **Integration Bias:** If standard 3DGS density learning is used without the $\mu_i$ scaling, the learned density represents an integrated value dependent on the view angle [S1]. This causes inconsistency when retrieving 3D density from multiple views [S1].
- **Singularities:** If $\det(\hat{\boldsymbol{\Sigma}}_{2D}) \le 0$, the Gaussian is degenerate and should be culled [S1].
- **Z-Ordering:** Since this is a linear sum of densities (X-ray attenuation), alpha-compositing order does not matter [S1]. However, culling Gaussians behind the source or outside the FOV is necessary [S1].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Enables analytical integration for X-ray projections, avoiding the need for ray marching or alpha-compositing [S1]. Preserves 3D density consistency for tomographic reconstruction [S1].
- **Limitations:** Requires accurate scanner geometry parameters [S1]. The local affine approximation may introduce errors for large Gaussians or extreme angles [S1].
- **When to use:** Cone-beam CT simulation and reconstruction where X-ray physics (linear attenuation) must be respected [S1].
- **When not to use:** Natural light imaging where alpha-compositing and opacity are required [S1].

## Background
This method was introduced in "R$^2$-Gaussian: Rectifying Radiative Gaussian Splatting for Tomographic Reconstruction" [S1]. It adapts the 3D Gaussian Splatting framework to cone-beam CT geometry, drawing parallels to the pinhole camera model and EWA Splatting [69] [S1]. The key innovation is the rectification of radiative Gaussian splatting to ensure density consistency across views, addressing the integration bias inherent in standard 3DGS when applied to tomographic data [S1].

## Sources
[S1] R$^2$-Gaussian: Rectifying Radiative Gaussian Splatting for Tomographic Reconstruction, https://arxiv.org/abs/2405.20693v2, fetched 2026-10-26

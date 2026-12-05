# Analytic Transmittance 3DGS

Also called: Analytic transmittance computation for 3DGS, Near-to-far alpha-blending, Standard 3DGS Alpha-Blending, Transmittance recurrence, Volumetrically Consistent 3D Gaussian Rasterization, Volumetrically Consistent 3D Gaussian Splatting

## Overview
Analytic Transmittance 3DGS is a rasterization-based rendering method that replaces the approximate 2D Gaussian splatting of standard 3D Gaussian Splatting (3DGS) with an analytic integration of the volume rendering equation along camera rays [S1]. It computes physically accurate transmittance and opacity values by analytically integrating 3D Gaussians along camera rays, thereby avoiding the linearization and self-occlusion approximations inherent in EWA splatting [S1]. Unlike [Hybrid Transparency](3294-hybrid-transparency.md) which mixes ray-marching and rasterization, or [SparseOIT Rasterizer](7562-sparseoit-rasterizer.md) which uses order-independent transparency techniques, this method retains the speed of rasterization while achieving volumetric consistency comparable to ray tracing [S1].

## How it works
### Inputs and Outputs
**Inputs:**
- A set of $N$ 3D Gaussians, each with parameters:
  - Mean $\boldsymbol{\mu}_i \in \mathbb{R}^3$ [S1]
  - Covariance $\boldsymbol{\Sigma}_i \in \mathbb{R}^{3 \times 3}$ (positive definite) [S1]
  - Peak opacity $o_i \in [0, 1]$ [S1]
  - View-dependent color $c_i$ [S1]
  - Density parameter $\kappa_i$ (or learnable $\theta_i$ and scales $s_x, s_y, s_z$) [S1]
- Camera parameters: origin $\mathbf{o}$ and direction $\mathbf{d}$ for each pixel [G].

**Outputs:**
- Accumulated color $C(p)$ for each pixel $p$ [G].

### Data Structures
- **Gaussian List:** Array of structs containing $\boldsymbol{\mu}, \boldsymbol{\Sigma}, o, c, \kappa$ [S1].
- **Pixel State:** Per-pixel accumulators for color $C_p$ and residual transmittance $T_p$ [G].
- **Sorting:** Gaussians must be sorted by their distance to the camera origin along the ray direction $\mathbf{d}$ (near-to-far) [S1].

### Formulas and Definitions
**1. 3D Gaussian Density:**
The unnormalized 3D Gaussian density function is:
$$
G_i(\mathbf{x}) = \exp \left\{ -\frac{1}{2}(\mathbf{x} - \boldsymbol{\mu}_i)^T \boldsymbol{\Sigma}_i^{-1}(\mathbf{x} - \boldsymbol{\mu}_i) \right\}
$$
The total density field is $\sigma(\mathbf{x}) = \sum_{i=1}^N \kappa_i G_i(\mathbf{x})$ [S1].

**2. Ray Parameterization:**
A camera ray is parameterized as $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$, where $t$ is the distance along the ray [S1].

**3. 1D Gaussian Projection:**
To integrate the 3D Gaussian along the ray, it is projected into a 1D Gaussian $g_j(t)$ along the ray parameter $t$:
$$
g_j(t) = G_j(\gamma_j \mathbf{d}) \exp \left\{ -\frac{(t - \gamma_j)^2}{2\beta_j^2} \right\}
$$
where:
- $\gamma_j = \frac{(\boldsymbol{\mu}_j - \mathbf{o})^T \boldsymbol{\Sigma}_j^{-1} \mathbf{d}}{\mathbf{d}^T \boldsymbol{\Sigma}_j^{-1} \mathbf{d}}$ is the mean (distance to the Gaussian center along the ray) [S1].
- $\beta_j = \frac{1}{\sqrt{\mathbf{d}^T \boldsymbol{\Sigma}_j^{-1} \mathbf{d}}}$ is the standard deviation [S1].
- $G_j(\gamma_j \mathbf{d})$ is the maximum value of the 3D Gaussian along the ray [S1].

**Derivation of $\gamma_j$ and $\beta_j$:**
Substituting $\mathbf{x} = \mathbf{o} + t\mathbf{d}$ into the exponent of $G_j(\mathbf{x})$ yields:
$$
\Delta = (t\mathbf{d} - (\boldsymbol{\mu}_j - \mathbf{o}))^T \boldsymbol{\Sigma}_j^{-1} (t\mathbf{d} - (\boldsymbol{\mu}_j - \mathbf{o}))
$$
Expanding $\Delta$ into quadratic terms in $t$:
$$
\Delta = t^2 (\mathbf{d}^T \boldsymbol{\Sigma}_j^{-1} \mathbf{d}) - 2t (\boldsymbol{\mu}_j - \mathbf{o})^T \boldsymbol{\Sigma}_j^{-1} \mathbf{d} + (\boldsymbol{\mu}_j - \mathbf{o})^T \boldsymbol{\Sigma}_j^{-1} (\boldsymbol{\mu}_j - \mathbf{o})
$$
Completing the square allows identification of the 1D mean $\gamma_j$ and variance $\beta_j^2$ [S1].

**4. Analytic Transmittance:**
The transmittance across a ray segment from $a$ to $b$ is $T(a, b) = \exp \left( - \int_a^b \sigma(\mathbf{r}(s)) ds \right)$ [S1].
For a single Gaussian $j$, the accumulated transmittance $\overline{T}_j$ across its support $[t_{jn}, t_{jf}]$ is:
$$
\overline{T}_j = \exp \left( - \int_{t_{jn}}^{t_{jf}} \kappa_j g_j(s) ds \right)
$$
The integral of the 1D Gaussian is:
$$
\int_{t_{jn}}^{t_{jf}} g_j(t) dt = G_j(\gamma_j \mathbf{d}) \sqrt{\frac{\pi}{2}} \beta_j \left[ \text{erf} \left( \frac{t - \gamma_j}{\sqrt{2}\beta_j} \right) \right]_{t_{jn}}^{t_{jf}}
$$
Assuming infinite support ($t_{jn} \to -\infty, t_{jf} \to \infty$), the integral simplifies to $G_j(\gamma_j \mathbf{d}) \sqrt{2\pi} \beta_j$ [S1]. Thus:
$$
\overline{T}_j = \exp \left( -\kappa_j G_j(\gamma_j \mathbf{d}) \sqrt{2\pi} \beta_j \right)
$$
The accumulated opacity (alpha) of the $j$-th Gaussian is $\alpha_j = 1 - \overline{T}_j$ [S1].

**5. Density Reparameterization:**
To facilitate optimization and high density for small Gaussians, $\kappa$ is reparameterized using a learnable parameter $\theta \in [0, 1]$ and scales $s_x, s_y, s_z$:
$$
\kappa = -\log(1 - 0.99\theta) \frac{1}{3} \left( \frac{1}{s_x} + \frac{1}{s_y} + \frac{1}{s_z} \right)
$$
This promotes high density for small Gaussians [S1].

### Algorithm Steps
1. **Sort:** Sort all Gaussians in near-to-far order relative to the camera origin $\mathbf{o}$ along the ray direction $\mathbf{d}$ [S1].
2. **Initialize:** For each pixel $p$, initialize accumulated color $C_p = 0$ and residual transmittance $T_p = 1$ [G].
3. **Iterate:** For each Gaussian $i$ in sorted order:
   a. **Compute 1D Parameters:** Calculate $\gamma_i$ and $\beta_i$ using the ray direction $\mathbf{d}$, origin $\mathbf{o}$, and Gaussian parameters $\boldsymbol{\mu}_i, \boldsymbol{\Sigma}_i$ [S1].
   b. **Compute Max Value:** Evaluate $G_i(\gamma_i \mathbf{d}) = \exp \left\{ -\frac{1}{2}(\gamma_i \mathbf{d} - \boldsymbol{\mu}_i)^T \boldsymbol{\Sigma}_i^{-1}(\gamma_i \mathbf{d} - \boldsymbol{\mu}_i) \right\}$ [S1].
   c. **Compute Transmittance:** Calculate $\overline{T}_i = \exp \left( -\kappa_i G_i(\gamma_i \mathbf{d}) \sqrt{2\pi} \beta_i \right)$ [S1].
   d. **Compute Alpha:** $\alpha_i = 1 - \overline{T}_i$ [S1].
   e. **Blend:** Update pixel color and transmittance:
      $$
      C_p \leftarrow C_p + T_p \alpha_i c_i
      $$
      $$
      T_p \leftarrow T_p (1 - \alpha_i) = T_p \overline{T}_i
      $$
   f. **Early Termination:** If $T_p < \tau$ (threshold, typically $10^{-4}$), skip remaining Gaussians for this pixel [S2, unofficial].

### Parameters
- $\tau$: Early termination threshold, typically $10^{-4}$ [S2, unofficial].
- $\theta$: Learnable density parameter, range $[0, 1]$ [S1].
- $s_x, s_y, s_z$: Gaussian scales [S1].

### Edge Cases and Pitfalls
- **Overlap:** The method assumes Gaussians do not overlap. If they do, the separation of transmittance terms is invalid, and the analytic alpha will be inaccurate [S1].
- **Sorting:** Incorrect sorting (not near-to-far) breaks the volume rendering assumption, leading to visual artifacts [S1].
- **Precision:** Numerical underflow in $\exp(-\kappa \dots)$ can cause $\overline{T}_i$ to become exactly $0.0$, making $\alpha_i = 1.0$ and terminating the ray prematurely; clamp $\kappa$ or use log-space arithmetic if necessary [G].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def analytic_transmittance_3dgs(gaussians, ray_origin, ray_direction, threshold=1e-4):
    """
    Renders a pixel using Analytic Transmittance 3DGS.
    
    Args:
        gaussians: List of dicts, sorted near-to-far. Each has:
            'mu': (3,) array, mean
            'Sigma_inv': (3,3) array, inverse covariance
            'kappa': float, density
            'c': float or array, view-dependent color
        ray_origin: (3,) array, camera origin o
        ray_direction: (3,) array, camera direction d (normalized)
        threshold: float, early termination threshold
        
    Returns:
        color: float or array, accumulated pixel color
    """
    if not gaussians:
        return 0.0
        
    accumulated_color = 0.0
    residual_transmittance = 1.0
    
    for g in gaussians:
        if residual_transmittance < threshold:
            break
            
        mu = g['mu']
        Sigma_inv = g['Sigma_inv']
        kappa = g.get('kappa', 0.0)
        color = g['c']
        
        # Compute 1D Gaussian parameters
        # gamma = ((mu - o)^T Sigma^-1 d) / (d^T Sigma^-1 d)
        diff = mu - ray_origin
        Sigma_inv_d = Sigma_inv @ ray_direction
        d_t_Sigma_inv_d = ray_direction @ Sigma_inv_d
        
        if d_t_Sigma_inv_d < 1e-12:
            continue
            
        gamma = (diff @ Sigma_inv_d) / d_t_Sigma_inv_d
        
        # beta = 1 / sqrt(d^T Sigma^-1 d)
        beta = 1.0 / math.sqrt(d_t_Sigma_inv_d)
        
        # Compute max value of 3D Gaussian along ray: G(gamma * d)
        point_on_ray = ray_origin + gamma * ray_direction
        diff_max = point_on_ray - mu
        exponent = -0.5 * (diff_max @ (Sigma_inv @ diff_max))
        G_max = math.exp(exponent)
        
        # Compute analytic transmittance T_bar
        integral_value = G_max * math.sqrt(2.0 * math.pi) * beta
        T_bar = math.exp(-kappa * integral_value)
        
        # Alpha
        alpha = 1.0 - T_bar
        
        # Blend
        accumulated_color += residual_transmittance * alpha * color
        residual_transmittance *= T_bar
        
    return accumulated_color
```

## Operating characteristics
- **Time Complexity:** $O(N)$ per pixel, where $N$ is the number of Gaussians. Early termination reduces effective $N$ for opaque regions [S2, unofficial].
- **Memory Complexity:** $O(N)$ to store Gaussian parameters [G].
- **Performance:** On MipNeRF-360, the method achieves PSNR 27.30, SSIM 0.813, LPIPS 0.209, and 136 FPS on an Nvidia 3090-Ti GPU [S1].
- **Strengths:** Physically accurate transmittance; better representation of opaque surfaces; compatible with tomography [S1].
- **Limitations:** Relies on non-overlapping assumption; requires correct near-to-far sorting [S1].

## Background
The method was introduced in "Volumetrically Consistent 3D Gaussian Rasterization" [S1]. It addresses the approximations in standard 3DGS splatting, which linearizes the exponential transmittance and assumes no self-occlusion. By analytically integrating the 3D Gaussian along the ray, it provides a more accurate alpha value while maintaining rasterization speed. It is used for view synthesis and 3D tomography [S1].

## Sources
[S1] Volumetrically Consistent 3D Gaussian Rasterization, https://arxiv.org/abs/2412.03378v3, fetched 2026-10-26
[S2] DeGS: A Scalable 3DGS Architecture via Decoupled Workload Parsing and Reorganization, https://arxiv.org/abs/2608.02099, fetched 2026-10-29 (unofficial)

# Analytic Transmittance 3DGS

Also called: Analytic transmittance computation for 3DGS, Near-to-far alpha-blending, Standard 3DGS Alpha-Blending, Transmittance recurrence, Volumetrically Consistent 3D Gaussian Rasterization, Volumetrically Consistent 3D Gaussian Splatting

## Overview
Analytic Transmittance 3DGS is a rasterization-based rendering method that replaces the approximate 2D Gaussian splatting alpha computation of standard 3D Gaussian Splatting (3DGS) with an analytic integration of the volume rendering equation along the camera ray [S1]. It computes physically accurate transmittance and opacity values by analytically integrating 3D Gaussians along the camera ray, thereby avoiding the linearization and self-occlusion approximations inherent in EWA splatting [S1]. Unlike standard 3DGS, which relies on 2D projections, this method integrates 3D Gaussians directly to determine transmittance, resulting in higher accuracy for opaque surfaces and better view synthesis quality [S1].

## How it works
The method operates on 3D Gaussian primitives defined by mean position $\boldsymbol{\mu}$, covariance $\boldsymbol{\Sigma}$, opacity $o$, and color attributes [G]. It assumes the Gaussians are sorted front-to-back and do not overlap along the ray [S1]. If these assumptions are violated, the separation of transmittance terms is invalid [S1].

### Inputs and Outputs
**Inputs:**
*   A set of $N$ 3D Gaussians, each defined by:
    *   Mean position $\boldsymbol{\mu}_i \in \mathbb{R}^3$ [S1].
    *   Covariance matrix $\boldsymbol{\Sigma}_i \in \mathbb{R}^{3 \times 3}$ [S1].
    *   Density parameter $\kappa_i$ [S1].
    *   View-dependent color $c_i$ [S1].
    *   Peak opacity $o_i \in [0, 1]$ [S1].
*   Camera parameters: origin $\mathbf{o}$ and direction $\mathbf{d}$ for each pixel ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ [S1].
*   Rendering threshold $\tau$ for early termination (typically $10^{-4}$) [S2, unofficial].

**Outputs:**
*   Accumulated pixel color $C(p)$ for each pixel $p$ [S1].

### Data Structures
*   **Gaussian List:** A list of Gaussian primitives sorted by their distance to the camera origin along the ray direction (near-to-far) [S1].
*   **Pixel State:** Per-pixel accumulators for color $C_p$ (initialized to 0) and residual transmittance $T_p$ (initialized to 1) [S2, unofficial].

### Formulas
The unnormalized 3D Gaussian density function is [S1]:
$$ G_i(\mathbf{x}) = \exp \left\{ -\frac{1}{2}(\mathbf{x} - \boldsymbol{\mu}_i)^T \boldsymbol{\Sigma}_i^{-1}(\mathbf{x} - \boldsymbol{\mu}_i) \right\} $$

The total density field is [S1]:
$$ \sigma(\mathbf{x}) = \sum_{i=1}^N \kappa_i G_i(\mathbf{x}) $$

The exponential transmittance across a ray segment from $a$ to $b$ is [S1]:
$$ T(a, b) = \exp \left( - \int_a^b \sigma(\mathbf{r}(s)) ds \right) $$

To compute the transmittance analytically, the 3D Gaussian is integrated along the 1D ray [S1]. The 1D Gaussian distribution $g_j(t)$ along the ray is [S1]:
$$ g_j(t) = G_j(\gamma_j \mathbf{d}) \exp \left\{ -\frac{(t - \gamma_j)^2}{2\beta_j^2} \right\} $$

The mean $\gamma_j$ and variance $\beta_j$ of the 1D Gaussian are computed as [S1]:
$$ \gamma_j = \frac{(\boldsymbol{\mu}_j - \mathbf{o})^T \boldsymbol{\Sigma}_j^{-1} \mathbf{d}}{\mathbf{d}^T \boldsymbol{\Sigma}_j^{-1} \mathbf{d}}, \quad \beta_j = \frac{1}{\sqrt{\mathbf{d}^T \boldsymbol{\Sigma}_j^{-1} \mathbf{d}}} $$

The integral of the 1D Gaussian from entry $t_{jn}$ to exit $t_{jf}$ is [S1]:
$$ \int_{t_{jn}}^{t_{jf}} g_j(t) dt = G_j(\gamma_j \mathbf{d}) \sqrt{\frac{\pi}{2}} \beta_j \text{erf} \left( \frac{t - \gamma_j}{2\beta_j} \right) \Big|_{t_{jn}}^{t_{jf}} $$

Assuming infinite support, the accumulated transmittance across Gaussian $j$ is [S1]:
$$ \overline{T}_j = \exp \left( -\kappa_j G_j(\gamma_j \mathbf{d}) \sqrt{2\pi} \beta_j \right) $$

The opacity $\alpha_j$ contributed by Gaussian $j$ is derived from the transmittance [S1]:
$$ \alpha_j = 1 - \overline{T}_j $$

The final pixel color is computed via alpha blending [S1]:
$$ C(p) = \sum_{i=1}^N c_i \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j) $$

### Parameters
*   **Density Reparameterization:** To promote high density for small Gaussians and discourage it for larger ones, $\kappa$ is reparameterized as [S1]:
    $$ \kappa = -\log(1 - 0.99\theta) \frac{1}{3} \left( \frac{1}{s_x} + \frac{1}{s_y} + \frac{1}{s_z} \right) $$
    where $\theta \in [0, 1]$ is a learnable parameter and $s_x, s_y, s_z$ are scales [S1].
*   **Early Termination Threshold:** $\tau = 10^{-4}$ [S2, unofficial].

### Steps
1.  **Sort:** Sort all Gaussians in near-to-far order relative to the camera origin [S1].
2.  **Initialize:** For each pixel $p$, initialize accumulated color $C_p = 0$ and residual transmittance $T_p = 1$ [S2, unofficial].
3.  **Iterate:** For each pixel $p$ and each Gaussian $i$ in near-to-far order:
    a.  **Check Termination:** If $T_p < \tau$, skip remaining Gaussians for this pixel [S2, unofficial].
    b.  **Compute 1D Parameters:** Calculate $\gamma_i$ and $\beta_i$ using the ray direction $\mathbf{d}$, origin $\mathbf{o}$, and Gaussian covariance $\boldsymbol{\Sigma}_i$ [S1].
    c.  **Compute Peak Value:** Calculate $G_i(\gamma_i \mathbf{d})$ using the 3D Gaussian definition and the computed mean [S1].
    d.  **Compute Transmittance:** Calculate $\overline{T}_i = \exp \left( -\kappa_i G_i(\gamma_i \mathbf{d}) \sqrt{2\pi} \beta_i \right)$ [S1].
    e.  **Compute Opacity:** Calculate $\alpha_i = 1 - \overline{T}_i$ [S1].
    f.  **Update Color:** Update accumulated color: $C_p \leftarrow C_p + T_p \alpha_i c_i$ [S2, unofficial].
    g.  **Update Transmittance:** Update residual transmittance: $T_p \leftarrow T_p (1 - \alpha_i)$ [S2, unofficial].
4.  **Output:** Return $C_p$ for each pixel [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def mat_vec(M, v):
    return [sum(M[i][j] * v[j] for j in range(3)) for i in range(3)]

def inv_3x3(M):
    # Standard 3x3 matrix inversion [G]
    inv_det = (M[0][0] * (M[1][1]*M[2][2] - M[1][2]*M[2][1]) -
               M[0][1] * (M[1][0]*M[2][2] - M[1][2]*M[2][0]) +
               M[0][2] * (M[1][0]*M[2][1] - M[1][1]*M[2][0]))
    if inv_det == 0: return None
    inv = [
        [(M[1][1]*M[2][2] - M[1][2]*M[2][1]) / inv_det, (M[0][2]*M[2][1] - M[0][1]*M[2][2]) / inv_det, (M[0][1]*M[1][2] - M[0][2]*M[1][1]) / inv_det],
        [(M[1][2]*M[2][0] - M[1][0]*M[2][2]) / inv_det, (M[0][0]*M[2][2] - M[0][2]*M[2][0]) / inv_det, (M[0][2]*M[1][0] - M[0][0]*M[1][2]) / inv_det],
        [(M[1][0]*M[2][1] - M[1][1]*M[2][0]) / inv_det, (M[0][1]*M[2][0] - M[0][0]*M[2][1]) / inv_det, (M[0][0]*M[1][1] - M[0][1]*M[1][0]) / inv_det]
    ]
    return inv

def analytic_transmittance_3dgs(gaussians, rays, threshold=1e-4):
    """
    Render using analytic transmittance for 3D Gaussians.
    
    Args:
        gaussians: List of dicts, each with keys:
            'mu': (3,) list, mean position
            'Sigma': (3,3) list of lists, covariance matrix
            'kappa': float, density
            'color': (3,) list, view-dependent color
            'o': float, peak opacity (not used in analytic alpha, but part of primitive)
        rays: 2D list [H, W] of dicts, each with keys:
            'origin': (3,) list, camera origin o
            'direction': (3,) list, ray direction d
        threshold: float, early termination threshold
        
    Returns:
        colors: 2D list [H, W] of (3,) lists, rendered pixel colors
    """
    H = len(rays)
    W = len(rays[0])
    
    # Initialize output arrays
    colors = [[[0.0, 0.0, 0.0] for _ in range(W)] for _ in range(H)]
    transmittance = [[1.0] * W for _ in range(H)]
    
    for g in gaussians:
        mu = g['mu']
        Sigma = g['Sigma']
        kappa = g['kappa']
        color = g['color']
        
        Sigma_inv = inv_3x3(Sigma)
        if Sigma_inv is None: continue
        
        for y in range(H):
            for x in range(W):
                if transmittance[y][x] < threshold:
                    continue
                
                ray = rays[y][x]
                o = ray['origin']
                d = ray['direction']
                
                # Compute 1D Gaussian parameters
                diff = [mu[i] - o[i] for i in range(3)]
                Sigma_inv_d = mat_vec(Sigma_inv, d)
                d_T_Sigma_inv_d = dot(d, Sigma_inv_d)
                
                if d_T_Sigma_inv_d == 0:
                    continue # Degenerate ray direction
                
                gamma = dot(diff, Sigma_inv_d) / d_T_Sigma_inv_d
                beta = 1.0 / math.sqrt(d_T_Sigma_inv_d)
                
                # Compute G(gamma * d)
                x_ray = [gamma * d[i] for i in range(3)]
                diff_x = [x_ray[i] - mu[i] for i in range(3)]
                exponent = -0.5 * dot(diff_x, mat_vec(Sigma_inv, diff_x))
                G_peak = math.exp(exponent)
                
                # Compute Transmittance T_bar
                T_bar = math.exp(-kappa * G_peak * math.sqrt(2 * math.pi) * beta)
                
                # Compute Alpha
                alpha = 1.0 - T_bar
                
                # Update Color and Transmittance
                for c in range(3):
                    colors[y][x][c] += transmittance[y][x] * alpha * color[c]
                transmittance[y][x] *= (1.0 - alpha)
                
    return colors
```

### Edge Cases and Pitfalls
*   **Overlap and Sorting:** The method relies on the assumptions that Gaussians are sorted front-to-back and do not overlap [S1]. If these are violated, the separation of transmittance terms is invalid [S1].
*   **Temporal Redundancy:** Pixels within a tile terminate at different depths due to varying transmittance decay rates [S2, unofficial]. Early-terminated pixels must wait for long-tail pixels to complete, wasting compute resources in lockstep execution [S2, unofficial].
*   **Spatial Redundancy:** Coarse screen-space bounding boxes generate candidate fragments outside the true elliptical support, causing invalid pixels to occupy compute units [S2, unofficial].
*   **Optimization Heuristics:** During adaptive densification, density $\kappa$ should be halved after splitting and cloning [S1]. Points with high density $\kappa$ should be split, and points with low density (based on $\theta$) should be pruned [S1]. Opacity reset should be disabled during optimization [S1].

## Operating characteristics
*   **Time Complexity:** $O(N \cdot P)$ where $N$ is the number of Gaussians and $P$ is the number of pixels, assuming all Gaussians are tested against all pixels [S2, unofficial]. Early termination reduces the effective number of operations [S2, unofficial].
*   **Memory Complexity:** $O(N + P)$ to store Gaussians and pixel accumulators [S2, unofficial].
*   **Measured Performance:** On MipNeRF-360, the method achieves PSNR 27.30, SSIM 0.813, LPIPS 0.209, and FPS 136 on an Nvidia 3090-Ti GPU [S1].
*   **Strengths:** More physically accurate alpha values than 3DGS; better representation of opaque surfaces; enables out-of-the-box compatibility with 3DGS-based tomography pipelines; higher SSIM and LPIPS scores than 3DGS [S1].
*   **Limitations:** Relies on sorting and non-overlapping assumptions [S1]; suffers from temporal and spatial redundancy in parallel execution [S2, unofficial].
*   **When to Use:** When physical accuracy and opaque surface representation are critical, or when using the method for tomography [S1].
*   **When Not to Use:** When strict real-time performance on hardware with coarse parallelism is required without addressing redundancy, or when Gaussians are known to overlap significantly [S2, unofficial].

## Background
Analytic Transmittance 3DGS was introduced in the paper "Volumetrically Consistent 3D Gaussian Rasterization" [S1]. It addresses the approximations made by standard 3DGS, which uses EWA splatting and linearizes the exponential transmittance [S1]. The method was developed to provide a more physically accurate rendering model while maintaining the speed benefits of rasterization [S1]. It is compatible with other extensions of 3DGS for view synthesis and downstream applications like sonar reconstruction [S1].

## Sources
[S1] Volumetrically Consistent 3D Gaussian Rasterization, https://arxiv.org/abs/2412.03378v3, fetched 2026-10-26
[S2] DeGS: A Scalable 3DGS Architecture via Decoupled Workload Parsing and Reorganization, https://arxiv.org/abs/2608.02099, fetched 2026-10-29 (unofficial)

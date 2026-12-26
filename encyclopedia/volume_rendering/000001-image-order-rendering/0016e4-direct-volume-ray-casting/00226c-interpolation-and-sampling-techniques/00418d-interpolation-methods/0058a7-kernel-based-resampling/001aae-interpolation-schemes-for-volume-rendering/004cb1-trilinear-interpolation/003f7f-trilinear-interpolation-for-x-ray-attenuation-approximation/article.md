# Trilinear Interpolation for X-ray Attenuation Approximation

Also called: Fast approximation of X-ray attenuation, Interpolatory quadrature via the rectangular rule

## Overview
This method approximates the line integral of the Linear Attenuation Coefficient (LAC) along an X-ray beam using trilinear interpolation and the rectangular rule, serving as a differentiable forward model for sparse-view Cone-Beam CT (CBCT) reconstruction [S1, unofficial]. It sets itself apart from exact geometric methods like Siddon's method by trading precise voxel intersection calculations for speed and a regularization effect where rendered pixels influence non-intersected voxels, thereby preventing overfitting in sparse-view scenarios [S1, unofficial].

## How it works
**Inputs:**
- Ray defined by source position $\mathbf{s} \in \mathbb{R}^3$ and detector pixel position $\mathbf{p} \in \mathbb{R}^3$ [S1, unofficial].
- Voxel grid of LAC values $\hat{\mu}$, sampled via trilinear interpolation [S1, unofficial].
- Number of sample points $M$ along the ray [S1, unofficial].

**Outputs:**
- Approximated X-ray intensity $I_{\hat{\mu}}(\vec{r})$ [S1, unofficial].

**Data Structures:**
- $\hat{\mu}$: Scalar field defined on a 3D rectilinear grid [S1, unofficial].
- $\alpha_m$: Scalar parameters for evenly spaced points along the ray segment from source to pixel [S1, unofficial].

**Steps:**
1. Define the ray parametric equation $\vec{r}(\alpha) = \mathbf{s} + \alpha(\mathbf{p} - \mathbf{s})$ for $\alpha \in [0, 1]$ [S1, unofficial].
2. Sample $M$ evenly spaced points $\alpha_1, \dots, \alpha_M$ along the ray such that $\alpha_1 = 0$ and $\alpha_M = 1$ [S1, unofficial].
3. Initialize the sum $S = 0$ [G].
4. Iterate $m$ from $1$ to $M-1$:
   a. Evaluate the LAC at the start point of the segment using trilinear interpolation: $\hat{\mu}_m = \hat{\mu}[\mathbf{s} + \alpha_m(\mathbf{p} - \mathbf{s})]$ [S1, unofficial].
   b. Calculate the weighted segment length factor: $w_m = \frac{\alpha_{m+1} - \alpha_{m-1}}{2}$ [S1, unofficial]. For the first segment ($m=1$), $\alpha_0$ is extrapolated as $\alpha_0 = \alpha_1 - (\alpha_2 - \alpha_1)$ to maintain uniform spacing [G].
   c. Accumulate the product: $S \leftarrow S + \hat{\mu}_m \cdot w_m$ [S1, unofficial].
5. Multiply the accumulated sum by the total ray length: $I_{\hat{\mu}}(\vec{r}) = \|\mathbf{p} - \mathbf{s}\| \cdot S$ [S1, unofficial].

**Formula:**
$$I_{\hat{\mu}}(\vec{r}) \approx \|\mathbf{p} - \mathbf{s}\| \sum_{m=1}^{M-1} \hat{\mu} [\mathbf{s} + \alpha_m(\mathbf{p} - \mathbf{s})] \frac{(\alpha_{m+1} - \alpha_{m-1})}{2}$$
where:
- $\hat{\mu}[\cdot]$ is the trilinear interpolation of the voxel grid [S1, unofficial].
- $\alpha_m$ are evenly spaced parameters in $[0, 1]$ [S1, unofficial].
- $M$ is the number of sample points [S1, unofficial].

**Parameters:**
- $M = 500$ sample points per ray [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def trilinear_xray_attenuation(s, p, mu_grid, M=500):
    """
    Approximates X-ray attenuation using trilinear interpolation and rectangular rule.
    
    Args:
        s: Source position (3D vector)
        p: Detector pixel position (3D vector)
        mu_grid: Trilinear interpolator for the voxel grid LAC
        M: Number of sample points along the ray
        
    Returns:
        Approximated intensity I_mu(r)
    """
    # 1. Define ray direction and length
    ray_dir = (p[0] - s[0], p[1] - s[1], p[2] - s[2])
    ray_length = (ray_dir[0]**2 + ray_dir[1]**2 + ray_dir[2]**2)**0.5
    
    # 2. Initialize sum
    total_sum = 0.0
    
    # 3. Iterate m from 1 to M-1
    for m in range(1, M):
        # Compute alpha parameters directly from formula definition
        alpha_m = (m - 1) / (M - 1)
        alpha_m_plus_1 = m / (M - 1)
        alpha_m_minus_1 = (m - 2) / (M - 1)
        
        # Calculate weight: (alpha_{m+1} - alpha_{m-1}) / 2
        weight = (alpha_m_plus_1 - alpha_m_minus_1) / 2.0
        
        # Evaluate trilinear interpolation at s + alpha_m * (p - s)
        point = (s[0] + alpha_m * ray_dir[0], 
                 s[1] + alpha_m * ray_dir[1], 
                 s[2] + alpha_m * ray_dir[2])
        mu_val = trilinear_interpolate(mu_grid, point)
        
        # Accumulate
        total_sum += mu_val * weight
        
    # 4. Multiply by ray length
    intensity = ray_length * total_sum
    return intensity

def trilinear_interpolate(grid, pt):
    # Standard trilinear interpolation on a 3D rectilinear grid [G]
    # 1. Find voxel indices i, j, k such that grid.x[i] <= pt.x < grid.x[i+1], etc.
    # 2. Compute fractional offsets: fx = (pt.x - grid.x[i]) / (grid.x[i+1] - grid.x[i]), etc.
    # 3. Return weighted sum of 8 corner values:
    #    c000*(1-fx)*(1-fy)*(1-fz) + c100*fx*(1-fy)*(1-fz) + ... + c111*fx*fy*fz
    pass  # [G] Implementation details omitted; covered in parent article [1531-trilinear-interpolation.md]
```

## Operating characteristics
- **Time Complexity:** Linear in the number of sample points $M$ ($O(M)$) [S1, unofficial]. It is faster than Siddon's method, which scales cubically with the resolution of the voxel grid $\hat{\mu}$ due to plane intersection calculations [S1, unofficial].
- **Memory Usage:** The batch size for trilinear interpolation was set to $1.8 \times 10^6$ rays, larger than Siddon's $5.5 \times 10^5$ due to lower memory overhead per ray [S1, unofficial].
- **Measured Performance:** On a dataset of 40 walnuts with 15 input views, using a single NVIDIA RTX A6000 GPU, the method achieved SSIM 0.912, PSNR 37.23, MSE $1.43 \times 10^{-5}$, and PCC 0.96 [S1, unofficial]. The reconstruction runtime was 10.0 minutes for this specific configuration [S1, unofficial]. For 60-view reconstruction, the runtime was 39.1 minutes [S1, unofficial].
- **Strengths:** Faster than Siddon's method; prevents overfitting in sparse-view settings by allowing ground truth pixels to supervise more voxels (including those not directly intersected); approximates second-order effects like X-ray scatter [S1, unofficial].
- **Limitations:** Siddon's method provides a modest improvement over trilinear interpolation in novel view synthesis, particularly in sparse-view settings (5–20 views) where Siddon's exact geometry yields higher fidelity [S1, unofficial].

## Background
This method was introduced in the DiffVox framework for differentiable CBCT reconstruction [S1, unofficial]. By using interpolatory quadrature, it enables a fully differentiable forward model that is linear in sample count, facilitating faster optimization of the voxel grid $\hat{\mu}$ [S1, unofficial].

## Sources
[S1] Differentiable Voxel-based X-ray Rendering Improves Sparse-View 3D CBCT Reconstruction, https://doi.org/10.48550/arxiv.2411.19224, fetched 2026-10-26 (unofficial)

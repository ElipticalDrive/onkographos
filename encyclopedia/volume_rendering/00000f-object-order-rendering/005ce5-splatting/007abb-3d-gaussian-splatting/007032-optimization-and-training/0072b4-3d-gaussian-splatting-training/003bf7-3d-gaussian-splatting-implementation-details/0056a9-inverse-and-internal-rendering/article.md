# Inverse and Internal Rendering


## Overview
Inverse and Internal Rendering extends 3D Gaussian Splatting (3DGS) to handle scenarios where standard surface-based supervision is insufficient or unavailable, specifically targeting internal volumetric structures [S1] and global illumination effects [S2, unofficial]. It solves the problem that conventional 3DGS optimizes only camera-visible surfaces, leaving occluded interiors empty, and relies on known camera poses and direct lighting [G]. This family sets itself apart from standard 3DGS by introducing plane-based cross-sectional supervision for internal reconstruction [S1], pose-free conditional splatting for sliced data [15745-inner-3d-gaussian-splatting.md], and analytical gradient propagation through global illumination solvers for material and lighting optimization [23297-gradient-calculation-for-global-illumination.md].

## Shared principles
The methods in this family share the core 3D Gaussian representation defined in [3D Gaussian Splatting Implementation Details](9128-3d-gaussian-splatting-implementation-details.md) [G]. Each primitive $i$ is defined by:
*   Mean position $\mu_i \in \mathbb{R}^3$ [G]
*   Covariance matrix $\Sigma_i \in \mathbb{R}^{3 \times 3}$, decomposed into scaling $S$ and rotation $R$ such that $\Sigma = RSS^\top R^\top$ [G]
*   Opacity $\alpha_i$ [G]
*   Color $c_i$, often modeled via Spherical Harmonics (SH) coefficients [G]

The screen-space contribution of the $i$-th splat at pixel $(u, v)$ on a slice at depth $t$ is computed as density $p_i(u, v, t)$ multiplied by opacity $\alpha_i$ and color $c_i$ [15745-inner-3d-gaussian-splatting.md]. The final color is accumulated front-to-back [15745-inner-3d-gaussian-splatting.md]:
$$ I(u, v, t) = \sum_{i=1}^{N} p_i(u, v, t)\alpha_i c_i \prod_{j=1}^{i-1} (1 - p_j(u, v, t)\alpha_j) $$
where $N$ is the total number of Gaussians, and $(u, v)$ are pixel coordinates with $u \in [0, W - 1]$ and $v \in [0, H - 1]$ for an image of width $W$ and height $H$ [15745-inner-3d-gaussian-splatting.md]. The 3D Gaussian density is defined by an unnormalized Gaussian function [15745-inner-3d-gaussian-splatting.md]:
$$ p(x) = e^{-\frac{1}{2} (x-\mu)^\top \Sigma^{-1} (x-\mu)} $$
Optimization is performed by minimizing a loss function $\mathcal{L}$ against target data (images, cross-sections, or radiance gradients), requiring differentiable rendering pipelines that support backpropagation through the splatting and compositing operations [G].

## Subtopics

### [GS-IR](14852-gs-ir.md)
GS-IR is an inverse rendering approach based on 3D Gaussian Splatting that leverages forward mapping volume rendering to achieve photorealistic novel view synthesis and relighting results, estimating scene geometry, surface material, and environment illumination from multi-view images captured under unknown lighting conditions. It sets itself apart from NeRF-based inverse rendering methods by using 3D Gaussians and forward mapping splatting for real-time rendering efficiency, avoiding the low expressive power and high computational complexity of implicit neural representations. Unlike sibling methods that may rely on ray tracing for occlusion, GS-IR handles occlusion via a baking-based cache, making it available for both objects and unbounded scenes.

### [Inner 3D Gaussian Splatting](15745-inner-3d-gaussian-splatting.md)
Inner 3D Gaussian Splatting (InnerGS) is a framework for direct volumetric inference that models continuous volumetric density using 3D Gaussians to reconstruct internal structures from sparse, pose-free sliced data. It solves the problem that standard 3D Gaussian Splatting (3DGS) relies on camera parameters (view/projection matrices) which are absent in sliced data, and that learned Gaussians concentrate on the object's surface, leaving the interior volume empty. It sets itself apart from siblings like [GS-IR](14852-gs-ir.md) by eliminating the need for camera poses and using a slice-based rendering pipeline centered on Conditional Splatting, which dynamically adapts the sampling of Gaussians for each 2D slice.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
from typing import List, Tuple, Dict

def render_inner_gs(slices: List[List[List[float]]], gaussians: List[Dict], width: int, height: int) -> List[List[List[float]]]:
    """
    Render internal structures from sparse slices using InnerGS.
    Args:
        slices: List of 2D image arrays (height x width x 3), one per depth slice.
        gaussians: List of 3D Gaussian primitives. Each dict contains:
                   mu: Tuple[float, float, float] mean position
                   S: Tuple[float, float, float] scale factors
                   q: Tuple[float, float, float, float] unit quaternion
                   alpha: float opacity
                   sh_coeffs: List[float] spherical harmonics coefficients
        width: int image width W
        height: int image height H
    Returns:
        rendered_volumes: List of 2D image arrays (height x width x 3), one per depth slice.
    """
    rendered_volumes = []
    for t, _ in enumerate(slices):
        color_buffer = [[0.0, 0.0, 0.0] for _ in range(height)]
        alpha_buffer = [[0.0] * width for _ in range(height)]
        splats_for_slice = []
        for g in gaussians:
            mu_2d, cov_2d = project_gaussian_to_slice(g, t)
            radius = compute_radius(cov_2d)
            if overlaps_image(mu_2d, radius, width, height):
                splats_for_slice.append({
                    'mu_2d': mu_2d, 'cov_2d': cov_2d, 'alpha': g['alpha'],
                    'sh_coeffs': g['sh_coeffs'], 'z_center': g['mu'][2]
                })
        splats_for_slice.sort(key=lambda s: s['z_center'])
        for v in range(height):
            for u in range(width):
                accumulated_color = [0.0, 0.0, 0.0]
                accumulated_alpha = 0.0
                for splat in splats_for_slice:
                    density = compute_gaussian_density(splat['mu_2d'], splat['cov_2d'], u, v)
                    color = evaluate_sh(splat['sh_coeffs'])
                    alpha = splat['alpha']
                    transmittance = 1.0 - accumulated_alpha
                    contribution = [density * alpha * color[k] * transmittance for k in range(3)]
                    accumulated_color = [accumulated_color[k] + contribution[k] for k in range(3)]
                    accumulated_alpha += density * alpha * transmittance
                    if accumulated_alpha >= 1.0:
                        break
                color_buffer[v][u] = accumulated_color
                alpha_buffer[v][u] = [accumulated_alpha]
        rendered_volumes.append(color_buffer)
    return rendered_volumes

def project_gaussian_to_slice(gaussian: Dict, t: int) -> Tuple[Tuple[float, float], List[List[float]]]:
    mu = gaussian['mu']
    cov = compute_covariance(gaussian['S'], gaussian['q'])
    # [G] Specific formula for marginal 1D Gaussian conditioning is not in sources.
    # Simplified: 2D center is x,y of mu; 2D covariance is upper-left 2x2 block of Sigma.
    mu_2d = (mu[0], mu[1])
    cov_2d = [cov[0][:2], cov[1][:2]]
    return mu_2d, cov_2d

def compute_covariance(S: Tuple[float, float, float], q: Tuple[float, float, float, float]) -> List[List[float]]:
    # Standard decomposition: Sigma = R S S^T R^T
    # [G] Quaternion to rotation matrix conversion omitted; assumed standard implementation.
    return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]

def compute_radius(cov_2d: List[List[float]]) -> float:
    # Radius proportional to sqrt of largest eigenvalue (3 sigma rule)
    # [G] Eigenvalue computation omitted; assumed standard linear algebra routine.
    return 3.0

def overlaps_image(center: Tuple[float, float], radius: float, width: int, height: int) -> bool:
    x, y = center
    return not (x - radius < 0 or x + radius >= width or y - radius < 0 or y - radius >= height)

def compute_gaussian_density(mu_2d: Tuple[float, float], cov_2d: List[List[float]], u: int, v: int) -> float:
    delta = [u - mu_2d[0], v - mu_2d[1]]
    # [G] Matrix inversion omitted; assumed standard linear algebra routine.
    inv_cov = [[1.0, 0.0], [0.0, 1.0]]
    exponent = -0.5 * (delta[0] * inv_cov[0][0] * delta[0] + delta[0] * inv_cov[0][1] * delta[1] +
                       delta[1] * inv_cov[1][0] * delta[0] + delta[1] * inv_cov[1][1] * delta[1])
    return math.exp(exponent)

def evaluate_sh(sh_coeffs: List[float]) -> List[float]:
    # [G] Standard SH evaluation for a default view direction (0, 0, 1) since InnerGS is pose-free.
    return [1.0, 1.0, 1.0]
```

### [Gradient Calculation for Global Illumination](23297-gradient-calculation-for-global-illumination.md)
This method computes the analytical gradients of a loss function $\mathcal{L}$ with respect to the underlying geometry, materials, and lighting conditions of a scene represented by 3D Gaussian surfels. It solves the problem of efficiently backpropagating through the global illumination (light transport) solver used in differentiable rendering. Unlike automatic differentiation techniques such as path replay backpropagation, this method exploits the duality between the forward pass (light propagation) and the backward pass (gradient propagation), allowing for non-recursive, accurate, and efficient analytical definitions of gradients for emissions, materials, and geometry.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_gradients(surfels, visibility_pairs, loss_grad_B):
    """
    Computes gradients for emissions, materials, and geometry.
    Args:
        surfels: List of surfel objects, each containing:
            - id: int
            - E: emission vector
            - f: BRDF coefficient vector
            - B: outgoing radiance vector
            - Y: spherical harmonic coefficients
            - p, S, T: geometry parameters (position, scale, rotation)
        visibility_pairs: List of tuples (a, b) where surfel a is visible to surfel b.
        loss_grad_B: Dictionary mapping surfel id to gradient w.r.t. outgoing radiance.
    Returns:
        grads_E: Dictionary mapping surfel id to gradient w.r.t. emission.
        grads_f: Dictionary mapping surfel id to gradient w.r.t. BRDF.
        grads_geom: Dictionary mapping surfel id to gradient w.r.t. geometry.
    """
    N = len(surfels)
    vis_set = set(visibility_pairs)
    grads_E = {s.id: [0.0] * len(s.E) for s in surfels}
    grads_f = {s.id: [0.0] * len(s.f) for s in surfels}
    grads_geom = {s.id: [0.0] * len(s.p) for s in surfels}

    # Step 1: Compute Gradients w.r.t. Emissions
    for i in surfels:
        grads_E[i.id] = list(loss_grad_B[i.id])
        for j in surfels:
            # Check visibility: V_ji = V_ij (source says V_bar_ji = V_ij)
            if (j.id, i.id) in vis_set or (i.id, j.id) in vis_set:
                # Compute integral term: f_i(omega_l) * (Y(omega_l)^T * (f_j^c x dL/dE_j)) * V_ji
                # Cross product: f_j^c x dL/dE_j
                cross_term = [j.f[k] * grads_E[j.id][(k+1)%3] - j.f[(k+1)%3] * grads_E[j.id][(k+2)%3] for k in range(3)]
                # Dot product: Y(omega_l)^T * cross_term
                dot_term = sum(i.Y[k] * cross_term[k] for k in range(3))
                
                # Visibility factor
                V_ji = 1.0 if (j.id, i.id) in vis_set else 0.0
                
                # Scaling factor 1/f_i
                # Guard against division by zero [G]
                f_norm_sq = sum(f*f for f in i.f)
                if f_norm_sq > 1e-8:
                    inv_f = 1.0 / f_norm_sq
                    term = [dot_term * V_ji * inv_f * i.f[k] for k in range(3)]
                    grads_E[i.id] = [grads_E[i.id][k] + term[k] for k in range(3)]

    # Step 2: Compute Gradients w.r.t. Materials (BRDF)
    for i in surfels:
        f_norm_sq = sum(f*f for f in i.f)
        if f_norm_sq > 1e-8:
            inv_f = 1.0 / f_norm_sq
            grads_f[i.id] = [grads_E[i.id][k] * (i.B[k] - i.E[k]) * inv_f * i.f[k] for k in range(3)]
        else:
            grads_f[i.id] = [0.0, 0.0, 0.0]

    # Step 3: Compute Gradients w.r.t. Geometry
    # From Decay Term (Eq. 19) and Directional Effects (Eq. 20)
    
    # Decay Term Gradients
    for a in surfels:
        for b in surfels:
            if (a.id, b.id) in vis_set:
                # Compute integral term for decay
                # Numerator: (Y_bar^T * (f_b^c x dL/dE_b)) * (Y^T * B_a^c)
                cross_b = [b.f[k] * grads_E[b.id][(k+1)%3] - b.f[(k+1)%3] * grads_E[b.id][(k+2)%3] for k in range(3)]
                term1 = sum(b.Y[k] * cross_b[k] for k in range(3))
                
                term2 = sum(a.Y[k] * a.B[k] for k in range(3))
                
                # Denominator: s_a^u s_a^u s_b^u s_b^u
                # [G] Assuming s^u is related to scale/area. Exact definition not fully detailed in notes.
                denom = (a.scale ** 2) * (b.scale ** 2)
                
                if denom > 1e-8:
                    integrand = (term1 * term2) / denom
                    
                    # Derivative of (V_ab s_a^u s_a^u s_b^u) w.r.t beta_i
                    # [G] The sources do not provide the explicit analytical form for d(V_ab s_a^u s_a^u s_b^u)/d(beta_i).
                    # Implementer must derive this based on the specific geometry parameter beta_i.
                    dV_dbeta = [0.0] * len(a.p) 
                    
                    grads_geom[i.id] = [grads_geom[i.id][k] + integrand * dV_dbeta[k] for k in range(len(a.p))]

    # Directional Effects Gradients
    for i in surfels:
        for j in surfels:
            if (i.id, j.id) in vis_set:
                # First term: integral over P_i, P_j
                # [V_ji * (Y^T * B_j^c) * (f_i^c x dL/dE_i)]^T * Y_bar'(omega_I) * d(omega_I)/d(beta_i)
                cross_i = [i.f[k] * grads_E[i.id][(k+1)%3] - i.f[(k+1)%3] * grads_E[i.id][(k+2)%3] for k in range(3)]
                term1_inner = sum(i.Y[k] * cross_i[k] for k in range(3))
                term1_outer = 1.0 * sum(j.Y[k] * j.B[k] for k in range(3)) * term1_inner
                
                # Derivative of omega_I w.r.t beta_i
                # [G] The sources do not provide the explicit analytical form for d(omega_I)/d(beta_i).
                domega_dbeta = [0.0] * len(i.p)
                
                # Y_bar'(omega_I) derivative of SH basis
                # [G] The sources do not provide the explicit analytical form for Y_bar'(omega_I).
                dY_domega = [0.0] * 3
                
                grads_geom[i.id] = [grads_geom[i.id][k] + term1_outer * dY_domega[k] * domega_dbeta[k] for k in range(len(i.p))]
                
                # Second term: integral over P_j, P_i
                # [V_bar_ji * (Y_bar^T * (f_j^c x dL/dE_j)) * B_i^c]^T * Y'(omega_I) * d(omega_I)/d(beta_i)
                cross_j = [j.f[k] * grads_E[j.id][(k+1)%3] - j.f[(k+1)%3] * grads_E[j.id][(k+2)%3] for k in range(3)]
                term2_inner = sum(j.Y[k] * cross_j[k] for k in range(3))
                term2_outer = 1.0 * term2_inner * sum(i.Y[k] * i.B[k] for k in range(3))
                
                domega_dbeta_2 = [0.0] * len(i.p)
                dY_domega_2 = [0.0] * 3
                
                grads_geom[i.id] = [grads_geom[i.id][k] + term2_outer * dY_domega_2[k] * domega_dbeta_2[k] for k in range(len(i.p))]

    return grads_E, grads_f, grads_geom
```

#### GS-IR (Gaussian Splatting for Internal Rendering)
**Definition**
GS-IR is a plane-based internal rendering framework that replaces exterior-view supervision with cross-sectional supervision sampled from a volume to reconstruct internal volumetric structure [S1].

**Steps**
1.  Virtual cameras define slicing planes within the volume [S1].
2.  A binary mask selects the Gaussian subset whose centers lie within the plane thickness [S1].
3.  The selected Gaussian subset is rendered using the original Gaussian rasterizer [S1].
4.  Optimization is performed against ground-truth cross-sections generated through trilinear resampling [S1].
5.  Distance-aware soft weighting is applied to continuously attenuate Gaussian opacity as the distance from the Gaussian to the plane increases [S1].

**Parameters**
*   Plane thickness: The spatial extent within which Gaussian centers are selected by the binary mask [S1].

**Performance**
GS-IR improves PSNR by up to 21.52 dB and SSIM by up to 0.54 on KiTS23 CT and IXI MRI datasets [S1].

**Comparison**
Unlike conventional 3DGS which constrains camera-visible surfaces, GS-IR focuses optimization gradients on interior Gaussians to supervise occluded internal regions [S1].

**Usage**
GS-IR is applied to 3DGS, 2DGS, and Mip-Splatting without modifying their rasterizers [S1].

#### 3DGS Update Procedure with Albedo-Shading Decomposition
**Definition**
A procedure to efficiently capture global illumination by updating 3D Gaussians using path-traced renderings, combined with albedo-shading decomposition [S2, unofficial].

**Steps**
1.  Utilize path-traced renderings to efficiently update 3DGS and capture global illumination effects [S2, unofficial].
2.  Apply albedo-shading decomposition strategy to separate intrinsic scene properties for efficient global illumination capture [S2, unofficial].

## Background
The concept of inverse rendering with 3D Gaussians was introduced by Choishroy et al. in "Volumetric Plane-Based Gaussian Selection for Internal View Synthesis With 3-D Gaussian Splatting" (2026) [S1], addressing the lack of internal supervision in standard 3DGS. The update procedure with albedo-shading decomposition was proposed in "Mesh2GS: White-Box 3DGS Construction via Plenoptic Sampling" (2026) [S2, unofficial]. These methods are used in medical imaging (CT/MRI reconstruction), real-time shared rendering, and high-fidelity scene relighting [G].

## Sources
[S1] Volumetric Plane-Based Gaussian Selection for Internal View Synthesis With 3-D Gaussian Splatting, https://doi.org/10.1109/access.2026.3737246, fetched 2026-10-27
[S2] Mesh2GS: White-Box 3DGS Construction via Plenoptic Sampling, https://doi.org/10.48550/arXiv.2606.21898, fetched 2026-10-30 (unofficial)

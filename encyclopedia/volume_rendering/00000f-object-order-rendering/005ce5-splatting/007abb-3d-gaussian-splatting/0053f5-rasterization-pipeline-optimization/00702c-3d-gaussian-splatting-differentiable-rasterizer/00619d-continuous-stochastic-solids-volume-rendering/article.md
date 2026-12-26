# Continuous Stochastic Solids Volume Rendering

Also called: stochastic solids

## Overview
Continuous Stochastic Solids Volume Rendering is a technique that treats Gaussian primitives as continuous stochastic solids, replacing standard 3D Gaussian Splatting (3DGS) rasterization to improve geometric accuracy and depth synthesis quality [S1, unofficial]. It solves the problem of floating-depth artifacts caused by vanilla 3DGS alpha-blending, which blends foreground and background depths, by allowing transmittance to vary continuously along each ray [S1, unofficial]. Unlike sibling methods such as [3D Gaussian Unscented Transform (3DGUT)](9154-3d-gaussian-unscented-transform-3dgut.md) which use fixed median-depth selection, this method provides a differentiable, continuous formulation for depth and normal rendering [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Camera ray origin $\mathbf{o}$, direction $\mathbf{d}$ (or viewing direction $\omega$), near/far plane bounds $t_n, t_f$, and a set of $N$ Gaussian primitives [S1, unofficial]. Each primitive is defined by its spatial distribution, opacity $\alpha$, and color $\mathbf{c}$ [S1, unofficial].
*   **Outputs:** Rendered RGB color $\mathbf{I}_{pix}$, depth map $d$, and normal map $\mathbf{n}$ [S1, unofficial].

**Data Structures:**
*   **Gaussian Primitive:** Defined by 3D position $\mu$, 3x3 covariance matrix $\Sigma$ (or quaternion scale/rotation), scalar opacity $\alpha$, and spherical harmonic coefficients for color [S1, unofficial].
*   **Ray:** Parametrized as $\mathbf{x}(t) = \mathbf{o} + t\mathbf{d}$, where $t$ is the depth along the ray [S1, unofficial].

**Formulas:**
1.  **Vacancy Formulation:** The per-pixel opacity $\alpha$ is interpreted as the maximum value of the Gaussian primitive along the pixel ray [S1, unofficial]. The vacancy $v$ is defined as [S1, unofficial]:
    $$ v = \sqrt{1 - G(t^*)} $$
    where $t^*$ is the location of the maximum Gaussian response along the ray, and $G(t^*)$ is the Gaussian response at that location [S1, unofficial]. This converts the 3D Gaussian distribution into a Gaussian primitive suitable for volume rendering [S1, unofficial].
2.  **Attenuation Coefficient:** For a stochastic solid with vacancy $v$, the attenuation coefficient $\sigma$ is defined as [S1, unofficial]:
    $$ \sigma(\mathbf{x}, \omega) = |\omega \cdot \nabla \log(v(\mathbf{x}))| = \frac{|\omega \cdot \nabla v(\mathbf{x})|}{v(\mathbf{x})} $$
    where $\mathbf{x}$ is the 3D spatial position and $\omega$ is the viewing direction [S1, unofficial].
3.  **Volume Rendering Integral:** The rendered color $\mathbf{I}_{pix}$ is computed by integrating along the ray from near plane $t_n$ to far plane $t_f$ [S1, unofficial]:
    $$ \mathbf{I}_{pix} = \int_{t_n}^{t_f} p(t) \mathbf{c}(\mathbf{x}(t), \omega) dt = \mathbf{c} \left( 1 - v(t)^2 \right) $$
    where the density $p(t)$ and accumulated transmittance $T(t)$ are [S1, unofficial]:
    $$ p(t) = T(t) \sigma(\mathbf{x}(t), \omega) $$
    $$ T(t) = \exp \left( - \int_{t_n}^{t} \sigma(\mathbf{x}(s), \omega) ds \right) $$
    Here, $\mathbf{v}$ denotes the vacancy of the solid [S1, unofficial].
4.  **Depth Rendering (Median Depth):** The depth map is defined as the median depth, i.e., the location $d$ where accumulated transmittance reaches 0.5 [S1, unofficial]. The accumulated transmittance of multiple Gaussian primitives is computed by multiplicative composition [S1, unofficial].
5.  **Normal Rendering:** Normal maps are rendered directly from Gaussian primitives using the same volume rendering formulation as RGB rendering [S1, unofficial]. For each primitive, the tangent-plane normal of the density surface is computed at the ray intersection under the current viewing direction [S1, unofficial].

**Numbered Steps:**
1.  **Ray Casting:** For each pixel, cast a ray from the camera origin through the pixel center [S1, unofficial].
2.  **Vacancy Calculation:** For each primitive, determine the maximum Gaussian response $G(t^*)$ along the ray segment covered by the primitive [S1, unofficial]. Compute the vacancy $v = \sqrt{1 - G(t^*)}$ [S1, unofficial].
3.  **Attenuation Computation:** Compute the attenuation coefficient $\sigma$ derived from the vacancy $v$ using the gradient of $v$ along the viewing direction [S1, unofficial].
4.  **Transmittance Integration:** Compute the accumulated transmittance $T(t)$ along the ray by integrating the attenuation coefficient $\sigma$ [S1, unofficial]. This is done by multiplicative composition of transmittance contributions from each primitive [S1, unofficial].
5.  **Color Computation:** Compute the final pixel color $\mathbf{I}_{pix}$ using the volume rendering integral, which simplifies to $\mathbf{c}(1 - v(t)^2)$ at the point of maximum response [S1, unofficial].
6.  **Depth Solving:** Solve for the median depth $d$ where $T(d) = 0.5$ [S1, unofficial]. This is achieved using a fixed number of bisection iterations [S1, unofficial].
7.  **Normal Computation:** Compute the tangent-plane normal of the density surface at the ray intersection for each primitive [S1, unofficial]. Accumulate these normals using the same volume rendering formulation to produce the final normal map [S1, unofficial].
8.  **Backpropagation:** Propagate gradients with the closed-form derivative of depth with respect to Gaussian parameters $\theta$ [S1, unofficial]:
    $$ \frac{\partial d}{\partial \theta} = - \frac{\partial T(d; \theta) / \partial \theta}{\partial T(d; \theta) / \partial d} $$
    where $d$ is the median depth location and $\theta$ are the Gaussian parameters [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_stochastic_solid(ray_origin, ray_dir, gaussians, t_near, t_far, num_steps=64):
    d = ray_dir / norm(ray_dir)
    dt = (t_far - t_near) / num_steps
    color = vec3(0.0)
    normal = vec3(0.0)
    T = 1.0
    
    # Precompute inverse covariance for each primitive
    for g in gaussians:
        g.inv_cov = inverse(g.covariance)
        
    for i in range(num_steps):
        t = t_near + i * dt
        x = ray_origin + t * d
        sigma_total = 0.0
        color_accum = vec3(0.0)
        normal_accum = vec3(0.0)
        
        for g in gaussians:
            diff = x - g.mean
            exponent = -0.5 * dot(diff, g.inv_cov @ diff)
            G = exp(exponent)
            v = sqrt(max(1e-6, 1.0 - G))
            grad_v = -G / v * (g.inv_cov @ diff)
            sigma_total += abs(dot(d, grad_v))
            
            alpha_prim = 1.0 - exp(-abs(dot(d, grad_v)) * dt)
            color_accum += g.color * alpha_prim
            normal_accum += normalize(grad_v) * alpha_prim
            
        alpha = 1.0 - exp(-sigma_total * dt)
        color = color * (1.0 - alpha) + color_accum * alpha
        normal = normal * (1.0 - alpha) + normal_accum * alpha
        T = T * exp(-sigma_total * dt)
        
    # Bisection for median depth
    d_median = bisection_median_depth(ray_origin, d, gaussians, t_near, t_far, num_steps, dt)
    return color, d_median, normalize(normal)

def bisection_median_depth(ray_origin, d, gaussians, t_near, t_far, num_steps, dt):
    low, high = t_near, t_far
    for _ in range(10):
        mid = (low + high) / 2.0
        T_mid = 1.0
        for j in range(int((mid - t_near) / dt)):
            t = t_near + j * dt
            x = ray_origin + t * d
            sigma_total = 0.0
            for g in gaussians:
                diff = x - g.mean
                exponent = -0.5 * dot(diff, g.inv_cov @ diff)
                G = exp(exponent)
                v = sqrt(max(1e-6, 1.0 - G))
                grad_v = -G / v * (g.inv_cov @ diff)
                sigma_total += abs(dot(d, grad_v))
            T_mid = T_mid * exp(-sigma_total * dt)
        if T_mid > 0.5:
            low = mid
        else:
            high = mid
    return (low + high) / 2.0
```

**Parameters:**
*   **Bisection Iterations:** A fixed number of iterations is used to solve for the median depth [S1, unofficial].
*   **Optimizer:** AdamW optimizer is used for training [S1, unofficial].
*   **Learning Rate:** Initial learning rate $3 \times 10^{-6}$, decayed to $1 \times 10^{-8}$ using cosine annealing [S1, unofficial].
*   **Iterations:** 420K iterations [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Floating-Depth Artifacts:** Vanilla 3DGS alpha-blending blends foreground and background depths, producing artifacts [S1, unofficial]. This method avoids this by using continuous transmittance [S1, unofficial].
*   **Discontinuities:** Fixed median-depth selection (used in 2DGS) can introduce discontinuities in boundary regions [S1, unofficial]. This method's continuous formulation mitigates this [S1, unofficial].
*   **Gradient Flow:** Median-depth rendering affects only a single median Gaussian primitive during backpropagation, which is unfavorable for optimizing generalizable foundation models [S1, unofficial]. This method allows gradients to flow through the continuous volume rendering formulation [S1, unofficial].

## Subtopics

### [Stochastic Depth Rendering](23216-stochastic-depth-rendering.md)
Stochastic Depth Rendering is a method for computing depth maps from 3D Gaussian primitives by modeling them as continuous stochastic solids. It solves the problem of noisy, inconsistent depth estimates in standard Gaussian Splatting by defining depth as the median transmittance crossing ($T=0.5$) rather than an opacity-weighted average. Unlike alpha-averaged expected depth, which blurs silhouettes and suffers from view-dependent floater bias, this approach provides sharper boundary transitions and superior multi-view consistency. It builds on [Continuous Stochastic Solids Volume Rendering](18428-continuous-stochastic-solids-volume-rendering.md) by applying the stochastic solid attenuation model specifically to depth estimation.

## Operating characteristics
*   **Time Complexity:** The method requires integrating transmittance along rays and performing bisection iterations for depth solving, which is comparable to standard rasterization but involves additional computational overhead per ray [S1, unofficial].
*   **Memory Complexity:** Requires storing Gaussian parameters and intermediate transmittance values along the ray [S1, unofficial].
*   **Strengths:** Improves geometric accuracy and depth synthesis quality by avoiding floating-depth artifacts [S1, unofficial]. Provides smoother depth maps compared to rasterization-based median depth [S1, unofficial]. Decouples normal supervision from depth rendering, allowing direct normal rendering from primitives [S1, unofficial].
*   **Limitations:** More complex than standard rasterization due to the volume rendering formulation and bisection iterations [S1, unofficial].
*   **When to Use:** When accurate scene geometry and depth maps are critical, such as in visual geometry grounded transformers or generalizable foundation models [S1, unofficial].
*   **When Not to Use:** When computational efficiency is the primary concern and geometric accuracy is less critical, standard 3DGS rasterization may be preferred [S1, unofficial].

## Background
Continuous Stochastic Solids Volume Rendering was introduced in the paper $\text{VG}^2$GT: Voxel-Gaussian Splatting Visual Geometry Grounded Transformer [S1, unofficial]. It builds upon the concept of treating Gaussian primitives as continuous stochastic solids, as proposed in [52] (cited in [S1, unofficial]) [S1, unofficial]. The method addresses limitations of existing 3DGS variants, such as 2DGS, which use fixed median-depth selection and suffer from discontinuities and limited gradient flow [S1, unofficial]. It is used in the context of feed-forward Gaussian primitives for visual geometry tasks [S1, unofficial].

## Sources
[S1] $\text{VG}^2$GT: Voxel-Gaussian Splatting Visual Geometry Grounded Transformer, https://doi.org/10.48550/arxiv.2606.01573, fetched 2026-10-26 (unofficial)

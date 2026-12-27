# Epanechnikov Kernel Volumetric Primitive


## Overview
The Epanechnikov Kernel Volumetric Primitive is a spatially bounded volumetric primitive used in neural volume rendering to model density fields with sharp edges and compact support [S1, unofficial]. Unlike Gaussian primitives which have infinite support, the Epanechnikov kernel generates compact "shells" that enable more efficient acceleration structures and faster rendering, particularly for modeling sharp boundaries [S1, unofficial]. It serves as a physically-based alternative to splatting methods, allowing integration into radiative transfer engines for scattering and emissive media [S1, unofficial]. It builds on [Volumetric Primitive Radiance Field Integrator](2536-volumetric-primitive-radiance-field-integrator.md) and differs from [Volumetric Primitive Tomography Integrator](2542-volumetric-primitive-tomography-integrator.md), [Volumetric Primitive PRB Integrator](2543-volumetric-primitive-prb-integrator.md), and [Primitive Volume Rendering](22721-primitive-volume-rendering.md) by using finite-support kernels for direct ray-casting.

## How it works
**Inputs:** Ray origin $\mathbf{o}$, ray direction $\mathbf{d}$, primitive center $\mathbf{c}_i$, covariance matrix $\Sigma_i$ [S1, unofficial].
**Outputs:** Optical depth $\tau_i$ along the ray segment, transmittance $T$, and sampled free-flight distance $t$ [S1, unofficial].

**Data Structures:**
*   Primitive $i$: Defined by center $\mathbf{c}_i \in \mathbb{R}^3$ and covariance matrix $\Sigma_i \in \mathbb{R}^{3 \times 3}$ (symmetric positive definite) [S1, unofficial].

**Formula:**
The 3D Epanechnikov kernel density function is defined as [S1, unofficial]:
$$
E_i(\mathbf{x}) = \begin{cases} \frac{15}{8\pi} \left(\frac{7}{3} |\Sigma_i| \right)^{1/2} \left[1 - \frac{1}{7} d(\mathbf{x})\right] & \text{if } d(\mathbf{x}) \le 1 \\ 0 & \text{otherwise} \end{cases}
$$
where $d(\mathbf{x}) = (\mathbf{x} - \mathbf{c}_i)^T \Sigma_i^{-1} (\mathbf{x} - \mathbf{c}_i)$ is the squared Mahalanobis distance from the center [S1, unofficial]. The kernel is non-zero only within the ellipsoid defined by $d(\mathbf{x}) \le 1$ [S1, unofficial].

**Steps:**
1.  **Intersection Test:** Determine if the ray intersects the support ellipsoid of the primitive [S1, unofficial]. If not, $\tau_i = 0$ [S1, unofficial].
2.  **Optical Depth Integration:** Compute the optical depth $\tau_i(\mathbf{x}_a, \mathbf{x}_b)$ along the ray segment $[\mathbf{x}_a, \mathbf{x}_b]$ by integrating the density $E_i(\mathbf{x}(t))$ [S1, unofficial]. The source states that a closed-form analytical solution exists for this integration [S1, unofficial].
3.  **Transmittance Calculation:** Calculate transmittance using the Beer-Lambert law: $T = \exp(-\sum \tau_i)$ [S1, unofficial].
4.  **Free-Flight Sampling:** Sample a distance $t$ along the ray for scattering events [S1, unofficial]. The probability density is $p(t) = \mu_t(\mathbf{x}_t)T(\mathbf{x}_0, \mathbf{x}_t)$ [S1, unofficial]. While an analytical solution for the cumulative distribution function exists, it is complex; therefore, numerical root-finding methods (e.g., Newton-Raphson or bisection) are generally used to sample $t$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def epanechnikov_kernel_density(x, c, Sigma_inv, det_Sigma):
    """Compute the Epanechnikov kernel density at point x."""
    diff = x - c
    d_sq = diff @ Sigma_inv @ diff
    if d_sq > 1.0:
        return 0.0
    constant = (15.0 / (8.0 * np.pi)) * np.sqrt((7.0 / 3.0) * det_Sigma)
    return constant * (1.0 - (1.0 / 7.0) * d_sq)

def compute_optical_depth(ray_o, ray_d, c, Sigma_inv, det_Sigma):
    """Compute optical depth along a ray segment using closed-form integration."""
    v = ray_o - c
    a = ray_d @ Sigma_inv @ ray_d
    b = 2.0 * (ray_d @ Sigma_inv @ v)
    c_val = v @ Sigma_inv @ v
    discriminant = b**2 - 4 * a * (c_val - 1.0)
    if discriminant < 0:
        return 0.0
    sqrt_disc = np.sqrt(discriminant)
    t1 = (-b - sqrt_disc) / (2 * a)
    t2 = (-b + sqrt_disc) / (2 * a)
    t_start = max(0.0, min(t1, t2))
    t_end = max(t1, t2)
    if t_start >= t_end:
        return 0.0
    K = (15.0 / (8.0 * np.pi)) * np.sqrt((7.0 / 3.0) * det_Sigma)
    def antiderivative(t):
        return t - (a / 21.0) * t**3 - (b / 14.0) * t**2 - (c_val / 7.0) * t
    return K * (antiderivative(t_end) - antiderivative(t_start))

def sample_free_flight_distance(ray_o, ray_d, c, Sigma_inv, det_Sigma, t_start, t_end, optical_depth, rng):
    """Sample free-flight distance using bisection search [G]."""
    # Sources do not provide the numerical solver details; bisection search implemented here [G].
    if optical_depth <= 0.0:
        return t_start
    u = rng.random()
    target_integral = optical_depth * u
    low, high = t_start, t_end
    for _ in range(64):
        mid = (low + high) / 2.0
        v = ray_o - c
        a = ray_d @ Sigma_inv @ ray_d
        b = 2.0 * (ray_d @ Sigma_inv @ v)
        c_val = v @ Sigma_inv @ v
        K = (15.0 / (8.0 * np.pi)) * np.sqrt((7.0 / 3.0) * det_Sigma)
        def antiderivative(t):
            return t - (a / 21.0) * t**3 - (b / 14.0) * t**2 - (c_val / 7.0) * t
        current_integral = K * (antiderivative(mid) - antiderivative(t_start))
        if current_integral < target_integral:
            low = mid
        else:
            high = mid
    return (low + high) / 2.0
```

## Subtopics

### Gabor Kernel Volumetric Primitive
A 3D anisotropic Gabor kernel used as a primitive for volume rendering, combining a Gaussian envelope with a planar wave modulation to allow for orientation-selective, band-pass filtering [S2]. It is chosen when modeling residual details or orientation-specific features in level-of-detail rendering [S2]. The kernel is defined as $g(\mathbf{x}; \boldsymbol{\mu}, \Sigma, \boldsymbol{\omega}) = \frac{1}{\sqrt{8\pi^3 |\Sigma|}} \exp\left(-\frac{1}{2}(\mathbf{x}-\boldsymbol{\mu})^T \Sigma^{-1}(\mathbf{x}-\boldsymbol{\mu})\right) \cos\left(\boldsymbol{\omega}^T (\mathbf{x}-\boldsymbol{\mu})\right)$ [S2]. The covariance matrix is factorized as $\Sigma = R S S^T R^T$ [S2]. The frequency vector is modeled as $\boldsymbol{\omega} = R S^{-1}(\omega, \omega, \omega)^T$ to reduce parameters [S2]. Its Fourier transform is $\mathcal{F}\{g(\mathbf{x})\}(\mathbf{k}) = \frac{1}{2} e^{-i\mathbf{k}^T \boldsymbol{\mu}} \left[ e^{-\frac{1}{2}(\mathbf{k}-\mathbf{f}_0)^T \Sigma(\mathbf{k}-\mathbf{f}_0)} + e^{-\frac{1}{2}(\mathbf{k}+\mathbf{f}_0)^T \Sigma(\mathbf{k}+\mathbf{f}_0)} \right]$ where $\mathbf{f}_0 = \|\boldsymbol{\omega}\|$ [S2]. Rendering uses the analytical Fourier transform to approximate band-limited filtered volumes [S2].

## Operating characteristics
**Time Complexity:** Rendering is faster than Gaussian-based methods because the finite support of the Epanechnikov kernel allows for more efficient acceleration structures (e.g., fewer primitives need to be checked per ray) [S1, unofficial].
**Memory Complexity:** Depends on the number of primitives [S1, unofficial]. The compact support may allow for sparser representations compared to Gaussians for sharp features [S1, unofficial].
**Strengths:** Physically-based integration into radiative transfer engines; supports scattering and emissive media; faster rendering than Gaussians; suitable for sharp edges [S1, unofficial].
**Limitations:** Free-flight distance sampling requires numerical root-finding, which is more complex than analytical sampling for Gaussians [S1, unofficial]. The closed-form optical depth integration, while existing, is complex to implement [S1, unofficial].

## Background
The Epanechnikov Kernel Volumetric Primitive is part of a family of volumetric ray-traced primitives designed to model scattering and emissive media [S1, unofficial]. It addresses limitations of 3D Gaussian Splatting, which approximates density as delta functions and lacks physical volume integration [S1, unofficial]. The method builds on radiative transfer theory to enable global illumination and soft shadows [S1, unofficial].

## Sources
[S1] Don’t Splat your Gaussians: Volumetric Ray-Traced Primitives for Modeling and Rendering Scattering and Emissive Media (2025), https://qiita.com/matumu20/items/67b33681dc97ccbcc849, fetched 2026-10-27 (unofficial)
[S2] Gabor Fields: Orientation-Selective Level-of-Detail for Volume Rendering, https://arxiv.org/abs/2602.05081, fetched 2026-10-27

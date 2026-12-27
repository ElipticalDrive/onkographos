# Beam × Beam 1D estimate
Also called: 1D kernel density estimation, Beam × Beam 1D, Beam × Beam 2D, Beam × Beam 2D1 estimate, Photon Density Estimation, Transient 1D Kernel Density Estimation

## Overview
The Beam × Beam 1D estimate is a radiance estimation technique for participating media that combines a camera beam with a photon beam to estimate in-scattered light without ray marching [S1, S2]. It solves the problem of efficiently computing volumetric light transport by merging nearby subpath endpoints and applying a 1D spatial blur, offering better image quality than photon points while being computationally simpler than the 3D variant [S1]. The 1D variant is preferred for implementation simplicity compared to the 2D and 3D Beam × Beam estimators [S1].

## How it works
The method estimates radiance by merging the endpoints of a light subpath (photon beam) and a camera subpath (camera beam) [S2]. It assumes the use of "long" beams, where the beam represents a continuous trajectory rather than a discrete point [S2]. The core operation is a 1D kernel density estimation along the camera ray [S3].

### Inputs and Outputs
**Inputs:**
1. **Photon beam endpoint** $\mathbf{b}$ and direction $\omega_a$ [S2].
2. **Camera beam endpoint** $\mathbf{c}$ and direction $\omega_d$ [S2].
3. **Medium properties:** Scattering coefficient $\mu_s$ [S3] and phase function $\rho(\mathbf{b}, \mathbf{c})$ [S2].
4. **Subpath terms:** Transmittance $T_r(\mathbf{a}, \mathbf{b})$ and $T_r(\mathbf{c}, \mathbf{d})$ from the light and camera subpaths, and distance PDFs $p_{\tau,s-1}^{\rightarrow}(\bar{\mathbf{y}})$ and $p_{\tau,t-1}^{\rightarrow}(\bar{\mathbf{z}})$ [S2].
5. **Kernel:** Normalized 1D kernel function $K_1$ [S2].

**Outputs:**
* Estimated radiance $\langle I \rangle_{B-B1D,s}$ at the query point [S2], or $L_{b|1D}$ for the transient formulation [S3].

### Data Structures
* **Beam:** Exact field layout is Not given in the sources.
* **Kernel:** A normalized 1D function $K_1(u)$ where $u$ is the distance along the ray [S2].

### Numbered Steps
1. **Identify Endpoints:** Let $\mathbf{b}$ be the endpoint of the photon beam (light subpath) and $\mathbf{c}$ be the endpoint of the camera beam (camera subpath) [S2].
2. **Calculate Geometry:** Compute the distance $d_{bc} = \|\mathbf{b} - \mathbf{c}\|$ and the angle $\theta_{ad}$ between the photon beam direction $\omega_a$ and the camera beam direction $\omega_d$ [S2].
3. **Evaluate Kernel:** The spatial blur is performed over a line, spreading beam energy on the ray at a single point from a single point of the beam [S3]. Evaluate the normalized 1D kernel $K_1(\mathbf{b}, \mathbf{c})$ at the pair of endpoints [S2].
4. **Compute Radiance Estimate:** Apply the steady-state estimator formula [S2]:
   $$ \langle I \rangle_{B-B1D,s} = T_r(\mathbf{a}, \mathbf{b}) \frac{\rho(\mathbf{b}, \mathbf{c})K_1(\mathbf{b}, \mathbf{c})}{\sin \theta_{ad}} T_r(\mathbf{c}, \mathbf{d}) $$
   For the transient formulation, the temporal function reduces to a Dirac delta $\delta(t - t_b)$, yielding [S3]:
   $$ L_{b|1D}(\mathbf{x}_r, \boldsymbol{\omega}_c, t) = K_{1D}(R_b) \Phi_b \rho(\boldsymbol{\theta}_b) \mu_s \frac{e^{-\mu_s t_b} e^{-\mu_s s_r}}{\sin \theta_b} \delta(t - t_b) $$
5. **Sampling Weights:** The probability density function $P_{B-B1D,s}$ is derived for use in Multiple Importance Sampling (MIS) to combine estimators [S2]:
   $$ P_{B-B1D,s} = \frac{\sin \theta_{ad}}{p_{\tau,s-1}^{\rightarrow}(\bar{\mathbf{y}})K_1(\mathbf{b}, \mathbf{c})p_{\tau,t-1}^{\rightarrow}(\bar{\mathbf{z}})} $$

### Formulas and Symbols
* $\langle I \rangle_{B-B1D,s}$: Radiance estimator for the Beam-Beam 1D case with $s$ light subpath vertices [S2].
* $T_r(\mathbf{u}, \mathbf{v})$: Transmittance between points $\mathbf{u}$ and $\mathbf{v}$ [S2].
* $\rho(\mathbf{b}, \mathbf{c})$: Phase function value for scattering from direction $\mathbf{b}$ to $\mathbf{c}$ [S2].
* $K_1(\mathbf{b}, \mathbf{c})$: Normalized 1-dimensional kernel evaluated at the pair of endpoints $\mathbf{b}$ and $\mathbf{c}$ [S2].
* $\theta_{ad}$: Angle between the photon beam direction $\omega_a$ and camera beam direction $\omega_d$ [S2].
* $p_{\tau,s-1}^{\rightarrow}(\bar{\mathbf{y}})$: PDF of the distance sampled on the light subpath [S2].
* $p_{\tau,t-1}^{\rightarrow}(\bar{\mathbf{z}})$: PDF of the distance sampled on the camera subpath [S2].
* $\Phi_b$: Total flux of the photon beam [S3].
* $\mu_s$: Scattering coefficient [S3].
* $t_b$: Time of arrival of the photon beam [S3].
* $\delta(\cdot)$: Dirac delta function [S3].

### Parameters
* **Kernel Radius ($R_b$):** Determines the spatial extent of the blur [S3].
* **Beam Length:** Assumed to be "long" beams [S2]. Specific lengths depend on the scene and sampling strategy [G].

### Edge Cases and Pitfalls
* **Beam-Point Estimator:** The Beam-Point estimator is excluded from consideration because it is stated to be too costly to evaluate [S2].
* **Singularity:** The term $\sin \theta_{ad}$ in the denominator approaches zero if the photon and camera beams are parallel, potentially causing numerical instability [G]. Implementers should clamp or handle this case [G].
* **Temporal Precision:** In the transient formulation, the Dirac delta function $\delta(t - t_b)$ implies that the estimate is non-zero only at the exact arrival time of the photon beam [S3].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def beam_beam_1d_estimate(T_ab, b, c, omega_a, omega_d, rho, K1, T_cd):
    """
    Estimates radiance using the Beam x Beam 1D steady-state method.
    
    Args:
        T_ab: Transmittance T_r(a, b) from light subpath
        b: Photon beam endpoint (3D vector)
        c: Camera beam endpoint (3D vector)
        omega_a: Photon beam direction (unit vector)
        omega_d: Camera beam direction (unit vector)
        rho: Phase function value rho(b, c)
        K1: Normalized 1D kernel function K1(dist)
        T_cd: Transmittance T_r(c, d) from camera subpath
        
    Returns:
        radiance: Unbiased radiance contribution
    """
    # Compute distance between endpoints
    dx, dy, dz = b[0] - c[0], b[1] - c[1], b[2] - c[2]
    dist_bc = (dx*dx + dy*dy + dz*dz)**0.5

    # Compute angle between beams
    cos_theta = omega_a[0]*omega_d[0] + omega_a[1]*omega_d[1] + omega_a[2]*omega_d[2]
    sin_theta = (1.0 - cos_theta**2)**0.5

    # Handle singularity when beams are parallel [G]
    if sin_theta < 1e-6:
        return 0.0

    # Evaluate 1D kernel at the pair of endpoints [S2]
    kernel_val = K1(dist_bc)

    # Compute unbiased radiance contribution from [S2] Eq. 13
    return T_ab * (rho * kernel_val / sin_theta) * T_cd
```

## Subtopics

### [Steady-State Nonlinear Beam Radiance Estimation](16479-steady-state-nonlinear-beam-radiance-estimation.md)
A technique for estimating radiance along curved beam trajectories in continuously refractive (heterogeneous) participating media. It solves the problem of accurately computing in-scattering light transport when the medium's refractive index varies spatially, which causes light paths to curve. Unlike its sibling [Beam × Beam 1D estimate](4776-beam-beam-1d-estimate.md), which assumes straight-line propagation, this method integrates transmittance and scattering along numerically computed curved ray trajectories, accounting for the $n^{-2}$ term in the radiative transfer equation. It builds on [Beam × Beam 1D estimate](4776-beam-beam-1d-estimate.md) by extending the beam query to handle non-linear paths.

## Operating characteristics
* **Time Complexity:** Linear with respect to the number of photon beams in the neighborhood of the camera ray, assuming efficient spatial indexing (e.g., BVH or grid) for beam queries [G]. The 1D variant is computationally simpler to evaluate than the 3D variant, which requires expensive 3D convolution [S1].
* **Memory Complexity:** Depends on the storage of photon beams [S2]. Exact field layout is Not given in the sources.
* **Performance:** The 1D variant is significantly faster than the 3D variant because it avoids expensive 3D convolution [S1]. It provides better image quality than photon points, avoiding over-blurring and noise associated with point-based reconstructions [S1].
* **Strengths:** Implementation simplicity, good image quality, and efficient handling of area light sources [S1].
* **Limitations:** The method assumes straight-line propagation, which differs from the nonlinear variant [G]. The Beam-Point estimator is too costly and thus not used [S2].

## Background
The Beam × Beam 1D estimate is part of the Photon Density Estimation (PDE) framework for volumetric light transport [S2]. It was introduced as a practical alternative to the more complex 3D Beam × Beam estimate, which requires 3D convolution [S1]. The method builds on the theoretical foundation of photon beams and density estimation in participating media [S1, S2].

## Sources
[S1] A comprehensive theory of volumetric radiance estimation using photon points and beams, https://doi.org/10.1145/1899404.1899409, fetched 2026-10-26
[S2] Efficient Hardware Acceleration of Robust Volumetric Light Transport Simulation, https://doi.org/10.1111/cgf.14802, fetched 2026-10-27
[S3] Progressive Transient Photon Beams, https://arxiv.org/abs/1805.09562v1, fetched 2026-10-27

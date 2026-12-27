# Beam Query × Beam Data, 2D Blur

Also called: Integral of Continuous Photon Beams, Direct integration of 2D blurred in-scattered radiance

## Overview
Beam Query × Beam Data, 2D Blur is a radiance estimation technique for participating media that computes the accumulated in-scattered radiance along an eye ray by querying photon beams and blurring their energy in two dimensions perpendicular to the beam direction [S1]. It solves the problem of estimating light transport in participating media without the bias introduced by blurring along the beam's length, which is inherent in the 3D blur variant [S1]. It differs from its parent, Point Query × Point Data, 3D Blur, by using continuous beam data instead of discrete point data and restricting the spatial blur to a 2D cross-section, thereby reducing bias for the same radius [S1].

## How it works
The method estimates the beam radiance integral by substituting the 2D blurred in-scattered radiance estimate into the radiance transport equation and integrating along the camera ray [S1].

**Inputs:**
*   Photon beams $b$, each defined by origin $\mathbf{x}_b^*$, direction $\tilde{\omega}_b$, total flux $\Phi_b$, and scattering coefficient $\sigma_s$ of the medium [S1].
*   Camera ray defined by origin $\mathbf{x}_c$, direction $\tilde{\omega}_c$, and integration limit $s$ [S1].
*   Phase function $f(\theta_b)$, where $\theta_b$ is the angle between $\tilde{\omega}_c$ and $\tilde{\omega}_b$ [S1].
*   Extinction coefficient $\sigma_t$ (assumed constant for the analytical simplification) [S1].
*   Cross-sectional area measure $\mu_R(r^2)$ of the photon beam's blur kernel [S1].

**Outputs:**
*   Estimated radiance $L_b(\mathbf{x}_c \leftarrow \vec{\omega}_c, s)$ along the camera ray [S1].

**Data Structures:**
*   Photon beams are stored as a list or spatially accelerated structure (e.g., BVH, grid) allowing retrieval of all beams $b \in R_b$ that intersect the camera ray's 2D blur region [S1].
*   Each beam $b$ stores: $\mathbf{x}_b^*$, $\tilde{\omega}_b$, $\Phi_b$ [S1].

**Steps:**
1.  **Beam Selection:** Identify all photon beams $b$ whose 2D cylindrical blur regions intersect the camera ray segment $[0, s]$ [S1]. Let this set be $R_b$.
2.  **Intersection Bounds:** For each beam $b \in R_b$, calculate the intersection distances $t_c^-$ and $t_c^+$ where the camera ray enters and exits the beam's 2D blur region [S1].
3.  **Integral Calculation:** For each beam $b$, compute the integral of the product of the camera ray transmittance and the photon beam transmittance over the interval $[t_c^-, t_c^+]$ [S1]. The transmittance along the camera ray is $e^{-\sigma_t t_c}$ [S1]. The transmittance along the photon beam depends on the position $t_c$ [S1]. For constant cross-section beams in homogeneous media, the distance along the photon beam $t_b$ is related to $t_c$ by:
    $$ t_b = t_b^- - |t_c - t_c^-| |\cos \theta_b| $$
    where $t_b^-$ is the scalar projection of the camera ray start point onto the beam, and $\cos \theta_b = \tilde{\omega}_c \cdot \tilde{\omega}_b$ [S1]. The integral is:
    $$ I_b = \int_{t_c^-}^{t_c^+} e^{-\sigma_t t_c} e^{-\sigma_t t_b} dt_c $$
4.  **Summation:** Sum the contributions from all beams and multiply by the scattering coefficient and phase function:
    $$ L_b(\mathbf{x}_c \leftarrow \vec{\omega}_c, s) \approx \frac{\sigma_s}{\mu_R(r^2)} \sum_{b \in R_b} f(\theta_b) \Phi_b I_b $$

**Formulas:**
The general estimate is:
$$ L_b(\mathbf{x}_c \leftarrow \vec{\omega}_c, s) \approx \frac{\sigma_s}{\mu_R(r^2)} \sum_{b \in R_b} f(\theta_b) \Phi_b \int_{t_c^-}^{t_c^+} e^{-\sigma_{t_c}} e^{-\sigma_{t_b}} dt_c \quad [S1] $$

For homogeneous media with constant cross-section beams, the integral $I_b$ simplifies to:
$$ I_b = \frac{e^{-\sigma_t (t_c^- - t_c^+)} (|\cos \theta_b| - 1) - 1}{e^{\sigma_t (t_c^- + t_b^-)} \sigma_t (|\cos \theta_b| - 1)} \quad [S1] $$
*(Note: The source notation uses $t_c$ in the exponent, which is corrected here to $t_c^-$ to match the integration bounds and ensure dimensional consistency.)*

**Parameters:**
*   $\sigma_s$: Scattering coefficient. Typical value: Scene-dependent [S1].
*   $\sigma_t$: Extinction coefficient. Typical value: Scene-dependent [S1].
*   $\mu_R(r^2)$: 2D area measure of the beam cross-section. For a circular kernel of radius $r$, $\mu_R(r^2) = \pi r^2$ [S1].

**Edge Cases and Pitfalls:**
*   **Heterogeneous Media:** The analytical simplification of the integral is not available [S1].
*   **Varying Cross-Section:** If the beam cross-section varies (e.g., conical beams), $\mu_R(r^2)$ becomes a function of $t_b$ and must be moved inside the integral, complicating the calculation [S1].
*   **Parallel Beams:** If $\cos \theta_b = 1$ (camera ray parallel to beam), the denominator in the simplified integral becomes zero [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def beam_query_beam_data_2d_blur(camera_origin, camera_dir, ray_length, photon_beams, sigma_s, sigma_t, r, phase_func):
    """
    Estimates radiance along a camera ray using 2D blurred photon beams.
    camera_origin: (x, y, z)
    camera_dir: (x, y, z), normalized
    ray_length: float s
    photon_beams: list of dicts with keys 'origin', 'dir', 'flux'
    sigma_s: scattering coefficient
    sigma_t: extinction coefficient
    r: radius of 2D blur kernel
    phase_func: callable returning f(cos_theta_b)
    """
    mu_R = math.pi * r * r
    total_radiance = 0.0
    
    for beam in photon_beams:
        # 1. Beam Selection and Intersection Bounds
        t_c_minus, t_c_plus = compute_cylinder_intersection(camera_origin, camera_dir, ray_length, beam['origin'], beam['dir'], r)
        if t_c_minus is None:
            continue
            
        # 2. Integral Calculation
        cos_theta_b = dot(camera_dir, beam['dir'])
        abs_cos_theta_b = abs(cos_theta_b)
        denom_term = abs_cos_theta_b - 1.0
        
        if abs(denom_term) < 1e-6:
            # Parallel case: denominator becomes zero, use numerical integration [G]
            integral_val = numerical_transmittance_integral(camera_origin, camera_dir, t_c_minus, t_c_plus, beam, sigma_t)
        else:
            # Compute t_b_minus: scalar projection of camera ray start point onto beam
            cam_point_at_tcm = (camera_origin[0] + camera_dir[0] * t_c_minus,
                                camera_origin[1] + camera_dir[1] * t_c_minus,
                                camera_origin[2] + camera_dir[2] * t_c_minus)
            vec_to_cam = (cam_point_at_tcm[0] - beam['origin'][0],
                          cam_point_at_tcm[1] - beam['origin'][1],
                          cam_point_at_tcm[2] - beam['origin'][2])
            t_b_minus = dot(vec_to_cam, beam['dir'])
            
            # Source formula (Eq 30), corrected variable for bounds
            num = math.exp(-sigma_t * (t_c_minus - t_c_plus)) * denom_term - 1.0
            den = math.exp(sigma_t * (t_c_minus + t_b_minus)) * sigma_t * denom_term
            integral_val = num / den if abs(den) > 1e-10 else 0.0
            
        # 3. Summation
        phase = phase_func(cos_theta_b)
        contribution = (sigma_s / mu_R) * phase * beam['flux'] * integral_val
        total_radiance += contribution
        
    return total_radiance

def dot(v1, v2):
    return v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2]

def compute_cylinder_intersection(p0, d, s, c0, n, r):
    # Computes intersection of ray p(t) = p0 + t*d with infinite cylinder of radius r around axis c0 + u*n
    # Returns (t_min, t_max) clamped to [0, s], or None if no intersection
    v0 = (p0[0]-c0[0], p0[1]-c0[1], p0[2]-c0[2])
    v0_perp = (v0[0] - dot(v0, n)*n[0], v0[1] - dot(v0, n)*n[1], v0[2] - dot(v0, n)*n[2])
    d_perp = (d[0] - dot(d, n)*n[0], d[1] - dot(d, n)*n[1], d[2] - dot(d, n)*n[2])
    A = dot(d_perp, d_perp)
    B = 2.0 * dot(v0_perp, d_perp)
    C = dot(v0_perp, v0_perp) - r*r
    if abs(A) < 1e-10:
        if abs(B) < 1e-10:
            return None
        t = -C / B
        return (t, t) if 0 <= t <= s else None
    disc = B*B - 4*A*C
    if disc < 0:
        return None
    sqrt_disc = math.sqrt(disc)
    t1 = (-B - sqrt_disc) / (2*A)
    t2 = (-B + sqrt_disc) / (2*A)
    t_min = max(0.0, min(t1, t2))
    t_max = min(s, max(t1, t2))
    if t_min > t_max:
        return None
    return (t_min, t_max)

def numerical_transmittance_integral(p0, d, t_start, t_end, beam, sigma_t):
    # Numerical integration of transmittance product for parallel beams or heterogeneous media [G]
    n_steps = 10
    h = (t_end - t_start) / n_steps
    total = 0.0
    for i in range(n_steps + 1):
        t = t_start + i * h
        # t_b = t_b_minus - |cos_theta| * (t - t_start)
        # For parallel case, |cos_theta| = 1
        t_b = beam['t_b_minus'] - (t - t_start)
        val = math.exp(-sigma_t * t) * math.exp(-sigma_t * t_b)
        if i == 0 or i == n_steps:
            total += val
        elif i % 2 == 1:
            total += 4 * val
        else:
            total += 2 * val
    return total * h / 3.0
```

## Subtopics

### [Beam × Beam 1D estimate](4776-beam-beam-1d-estimate.md)
The Beam × Beam 1D estimate is a radiance estimation technique for participating media that combines a camera beam with a photon beam to estimate in-scattered light without ray marching. It solves the problem of efficiently computing volumetric light transport by merging nearby subpath endpoints and applying a 1D spatial blur, offering better image quality than photon points while being computationally simpler than the 3D variant. The 1D variant is preferred for implementation simplicity compared to the 2D and 3D Beam × Beam estimators.

### Beam Query × Beam Data, 3D Blur
A beam radiance estimate that directly computes the beam radiance integral along a camera ray by substituting the in-scattered radiance estimate (Equation 21) into the beam radiance integral (Equation 8), resulting in a double integral [S1]. It is fairly complicated due to the integral of a 3D convolution and is impractical for heterogeneous media, included mainly for completeness [S1]. It is used when a full 3D blur is required for theoretical completeness or specific homogeneous scenarios where analytical bounds can be derived.

## Operating characteristics
*   **Time Complexity:** Linear in the number of photon beams $N_b$ that intersect the camera ray's blur region, assuming efficient spatial querying [S1]. The integral evaluation is $O(1)$ per beam for homogeneous media [S1].
*   **Measured Performance:** Not given in the sources.
*   **Strengths:** Simpler evaluation than 3D blur (no integration along beam length) and less bias for the same radius because no blurring is performed along the beam [S1]. It is a limit case of anisotropic density estimation [S1].
*   **Limitations:** Impractical for heterogeneous media due to the complexity of the integral [S1]. Requires careful handling of parallel beams and varying cross-sections [S1].
*   **When to use:** Homogeneous media where bias reduction along the beam direction is important and computational resources allow for beam-based querying [S1].
*   **When not to use:** Heterogeneous media [S1].

## Background
The method was introduced in "A comprehensive theory of volumetric radiance estimation using photon points and beams" [S1]. It is derived by taking the limit of discrete photon marching while shrinking the cylindrical kernel's height to the step size, reducing bias [S1]. It is related to surface radiance estimates developed by Herzog et al. [2007] and can be seen as a generalization of their photon ray splatting estimate to participating media [S1].

## Sources
[S1] A comprehensive theory of volumetric radiance estimation using photon points and beams, https://doi.org/10.1145/1899404.1899409, fetched 2026-10-26

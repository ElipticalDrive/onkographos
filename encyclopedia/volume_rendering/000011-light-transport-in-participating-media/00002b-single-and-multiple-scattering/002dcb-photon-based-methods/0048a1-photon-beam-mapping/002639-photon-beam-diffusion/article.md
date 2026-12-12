# Photon Beam Diffusion

Also called: Photon Beam Diffusion for Rendering

## Overview
Photon Beam Diffusion (PBD) is an efficient numerical method for accurately rendering translucent materials that interprets incident light as a continuous beam of photons inside the material and uses Monte Carlo integration to solve the diffusion equation [S1, unofficial]. It solves the problem of computing subsurface scattering profiles for extended light sources without the quantization errors or computational overhead of sum-of-Gaussians approximations used in Quantized Diffusion (QD) [S1, unofficial]. PBD sets itself apart by formulating the solution as a Monte Carlo integration problem of the extended source integral, allowing for increased speed, flexibility, and numerical stability while retaining the benefits of previous diffusion approaches [S1, unofficial].

## How it works
PBD is a hybrid method combining Monte Carlo integration with the diffusion approximation to render subsurface scattering [S1, unofficial]. It uses improved diffusion profiles and a numerical integration scheme to achieve faster, more accurate, and numerically stable results than quantized diffusion, while being simpler [S1, unofficial].

### Inputs and Outputs
**Inputs:**
*   Surface geometry and shading point $\mathbf{x}$ [S1, unofficial].
*   Material optical properties: absorption coefficient $\sigma_a$, scattering coefficient $\sigma_s$, anisotropy factor $g$, index of refraction $n$, and diffusion parameter $a$ [S1, unofficial].
*   Incident light direction and intensity [S1, unofficial].
*   Diffuse albedo $R_d$ and diffuse mean free path length $1/t_0$ (used for user-friendly parameter conversion) [S1, unofficial].

**Outputs:**
*   Radiant exitance profile (BSSRDF) for the given material and lighting configuration, including both single-scattering and multiple-scattering components [S1, unofficial].

### Data Structures
*   **Photon Beams:** Continuous, directional photon beams entering the surface are stored instead of discrete photon points inside the medium [S1, unofficial]. Each beam is defined by its entry point, direction, and intensity [S1, unofficial].
*   **Distance Samples:** An exponentially-varying set of distances with a step size of 1.2 is used for integration [S1, unofficial]. These distances are used to evaluate and cache the reflectance profile [S1, unofficial].

### Algorithm Steps
1.  **Parameter Conversion:** Convert user-friendly parameters (diffuse albedo $R_d$ and diffuse mean free path length $1/t_0$) to the optical properties required by the diffusion model ($\sigma_s, a, \sigma_a$) using table lookups and inversion methods similar to those used for dipole diffusion [S1, unofficial].
2.  **Photon Beam Storage:** During the photon tracing pass, store continuous, directional photon beams entering the surface instead of discrete photon points inside the medium [S1, unofficial]. This is particularly relevant for simulating oblique illumination on arbitrary geometries [S1, unofficial].
3.  **Monte Carlo Integration Setup:** Formulate the solution as a Monte Carlo integration problem of the extended source integral [S1, unofficial]. The integrand involves the improved diffusion model [S1, unofficial].
4.  **Single-Scattering Profile Calculation:**
    *   Compute the single-scattering profile $S^{(1)}$ using a separate sample sequence if the surface separates volumes with different indices of refraction [S1, unofficial].
    *   Start the integration from the critical angle, as contributions below the critical angle are zero [S1, unofficial]. This optimization guarantees a smooth single-scattering profile regardless of the number of samples [S1, unofficial].
    *   The single-scattering integral is exact under the assumed planar configuration and boundary conditions, accounting for the phase function and Fresnel terms explicitly [S1, unofficial].
    *   The single-scattering portion of the BSSRDF is defined in direct analogy to the multi-scattering portion, but using the single-scattering reflectance $R^{(1)}$ instead of the multi-scattering reflectance $R_d$ [S1, unofficial].
5.  **Multiple-Scattering Profile Calculation:**
    *   Use the stored photon beams as extended beam sources [S1, unofficial].
    *   Evaluate the multiple scattering using the integration scheme and the improved diffusion model [S1, unofficial].
    *   For oblique illumination on arbitrary geometries, blend between dipole, multipole, and quadrupole boundary conditions as proposed by Donner and Jensen [DJ07] [S1, unofficial].
    *   View each Monte Carlo sample of the beam integral as a weighted photon at $\mathbf{x}_r(t_i)$ inside the medium (a monopole) [S1, unofficial].
    *   Mirror the monopole exactly as in Photon Diffusion (PD) to compute the three boundary conditions (dipole, multipole, quadrupole) [S1, unofficial].
    *   Apply equiangular/exponential Monte Carlo Importance Sampling (MIS) for photon beam diffusion to achieve faster multiple scattering convergence than Photon Diffusion (PD), especially at oblique light angles [S1, unofficial].
6.  **Simultaneous Evaluation:** Compute the two profiles (single-scattering and multi-scattering) simultaneously using the same points or rays, adding minimal overhead to the calculations [S1, unofficial].
7.  **Profile Evaluation and Caching:** Evaluate and cache the reflectance profile at the exponentially-varying distances [S1, unofficial]. These cached profiles can be used during rendering to compute subsurface scattering at shading points [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def compute_photon_beam_diffusion_profile(shading_point, material_params, light_direction, num_samples=5):
    """
    Computes the subsurface scattering profile using Photon Beam Diffusion.
    
    Args:
        shading_point: 3D vector of the surface shading point.
        material_params: dict with keys 'sigma_s', 'sigma_a', 'g', 'n', 'a'.
        light_direction: 3D vector of incident light direction (normalized).
        num_samples: Number of Monte Carlo samples (typically 3-5).
        
    Returns:
        List of reflectance values at exponentially-varying distances.
    """
    sigma_s = material_params['sigma_s']
    sigma_a = material_params['sigma_a']
    g = material_params['g']
    n = material_params['n']
    a = material_params['a']
    
    # Transport mean free path t_0
    t_0 = 1.0 / (sigma_s * (1.0 - g) + sigma_a)
    base_dist = 0.01 / t_0
    max_dist = 1.0 / t_0
    
    # Generate exponentially-varying distances with step size 1.2
    distances = [0.0]
    d = base_dist
    while d < max_dist:
        distances.append(d)
        d *= 1.2
        
    profile = []
    
    for eval_dist in distances:
        if eval_dist == 0.0:
            profile.append(0.0)
            continue
            
        total_reflectance = 0.0
        
        for _ in range(num_samples):
            # Equiangular/exponential MIS sampling for beam integration
            t = -math.log(1.0 - random.random()) * t_0
            sample_pos = [shading_point[i] + t * light_direction[i] for i in range(3)]
            
            # Evaluate diffusion model terms
            dipole = evaluate_diffusion_term(sample_pos, eval_dist, sigma_s, sigma_a, g, a, 'dipole')
            multipole = evaluate_diffusion_term(sample_pos, eval_dist, sigma_s, sigma_a, g, a, 'multipole')
            quadrupole = evaluate_diffusion_term(sample_pos, eval_dist, sigma_s, sigma_a, g, a, 'quadrupole')
            
            # Blend boundary conditions for arbitrary geometry
            reflectance = blend_boundary_conditions(dipole, multipole, quadrupole)
            
            # Apply Fresnel term for exitant radiance
            fresnel = compute_fresnel_exitance(sample_pos, shading_point, n)
            
            total_reflectance += reflectance * fresnel
            
        profile.append(total_reflectance / num_samples)
        
    return profile

def evaluate_diffusion_term(sample_pos, eval_dist, sigma_s, sigma_a, g, a, boundary):
    """
    Evaluates a single diffusion boundary condition term.
    The exact improved diffusion formula is implementation-specific [S1, unofficial].
    """
    sigma_t = sigma_s + sigma_a
    # Standard diffusion approximation terms [G]
    if boundary == 'dipole':
        return a * math.exp(-sigma_t * eval_dist) / eval_dist
    elif boundary == 'multipole':
        z_b = 2.0 * (1.0 + n) / (3.0 * (n - 1.0)) * (1.0 / sigma_t)
        return a * math.exp(-sigma_t * eval_dist) / (eval_dist + 2.0 * z_b)
    elif boundary == 'quadrupole':
        z_b = 2.0 * (1.0 + n) / (3.0 * (n - 1.0)) * (1.0 / sigma_t)
        return a * math.exp(-sigma_t * eval_dist) / (eval_dist + 4.0 * z_b)
    return 0.0

def blend_boundary_conditions(dipole, multipole, quadrupole):
    """
    Blends dipole, multipole, and quadrupole boundary conditions.
    Exact blending weights depend on geometry and distance [S1, unofficial].
    """
    return (dipole + multipole + quadrupole) / 3.0

def compute_fresnel_exitance(sample_pos, shading_point, n):
    """
    Computes Fresnel term for diffuse exitant radiance.
    Reshapes exitant radiance by Fresnel as done with multi-scattering [S1, unofficial].
    """
    # Approximate Fresnel term for diffuse exitance [G]
    return 0.5 * (1.0 - 1.0 / (n + 1.0)**2)
```

### Parameters
*   **Number of Monte Carlo samples:** Typically 3 to 5 [S1, unofficial].
*   **Step size for exponentially-varying set of distances:** 1.2 [S1, unofficial].

### Edge Cases and Pitfalls
*   **Oblique Illumination:** Requires careful handling of boundary conditions. Blending between dipole, multipole, and quadrupole boundary conditions is necessary for arbitrary geometries [S1, unofficial].
*   **Different Indices of Refraction:** If the surface separates volumes with different indices of refraction, a separate sample sequence for single-scattering should be used, starting from the critical angle [S1, unofficial].
*   **Planar Assumption:** The single-scattering integral is exact under the assumed planar configuration and boundary conditions [S1, unofficial].
*   **Numerical Stability:** The method is numerically stable, but precision issues may arise if the number of samples is too low or if the distance samples are not chosen appropriately [S1, unofficial].

## Subtopics

### [Monte-Carlo BSSRDF Simulation](17807-monte-carlo-bssrdf-simulation.md)
This method computes the Bi-directional Sub-surface Scattering Reflectance Distribution Function (BSSRDF) for spatially uniform, homogeneous materials with an infinite plane boundary using Monte-Carlo photon tracing. It differs from analytical diffusion approximations by explicitly simulating photon paths, including refraction, scattering, and Fresnel interactions, thereby capturing single and multiple scattering effects accurately.

## Operating characteristics
*   **Time Complexity:** The method is faster than Quantized Diffusion (QD). With 5 samples, it achieves a speedup factor of 3.1 for a full profile compared to 44 Gaussians in QD [S1, unofficial]. In the case where only one sample of a profile is needed, the speedup is 21.6 [S1, unofficial]. Rendering with PBD and single-scattering typically takes about 15% longer than using the classic dipole [S1, unofficial].
*   **Measured Performance:** For a human head scene, rendering took 7 minutes on a multi-core PC [S1, unofficial].
*   **Scaling:** The method scales well with the number of samples, with 3-5 samples providing quality equivalent to QD with 20-60 Gaussians [S1, unofficial].
*   **Strengths:** Increased speed, flexibility, numerical stability, and ease of implementation compared to QD [S1, unofficial]. It can account for finite and multi-layer materials and supports directional incident effects at surfaces [S1, unofficial].
*   **Limitations:** Certain features such as multi-layered materials are faster and more elegant in QD than with explicit integration [S1, unofficial]. The method assumes the exitant boundary is diffuse (though not Lambertian, reshaped by Fresnel) [S1, unofficial].
*   **When to Use:** Use PBD when you need accurate subsurface scattering with faster convergence than Photon Diffusion (PD), especially at oblique light angles [S1, unofficial]. It is suitable for materials like skin or other materials with rough boundaries [S1, unofficial].
*   **When Not to Use:** Avoid PBD if you need to render materials with smooth Fresnel boundaries (like marble or milk) where the approach of Jensen et al. [JMLH01] is more amendable [S1, unofficial]. Also avoid if multi-layered materials are a primary concern and QD is available [S1, unofficial].

## Background
Photon Beam Diffusion was introduced by Ralf Habel, Per H. Christensen, and Wojciech Jarosz in 2013 at the Eurographics Symposium on Rendering [S1, unofficial]. The method builds on the improved diffusion model [dI11] and the concept of photon beams from Photon Beam Mapping [7874-photon-beam-mapping.md]. It was implemented in research and production rendering systems, including Mitsuba, PRMan, and a progressive photon beam tracer [S1, unofficial].

## Sources
[S1] Photon Beam Diffusion for Rendering, https://www.scribd.com/document/255860491/Photon-Beam-Diffusion, fetched 2026-10-29 (unofficial)

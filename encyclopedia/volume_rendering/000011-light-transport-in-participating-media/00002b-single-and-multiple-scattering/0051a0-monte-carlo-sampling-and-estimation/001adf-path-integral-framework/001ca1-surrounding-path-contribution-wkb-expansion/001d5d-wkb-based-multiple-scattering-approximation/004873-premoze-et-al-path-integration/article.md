# Premoze et al. Path Integration

Also called: Feynman's Path Integral Approach, Path Integral Method, Path Integration for Light Transport, Premoze et al

## Overview

Premoze et al. Path Integration is an approximation for simulating light transport in participating media that decomposes radiative transfer into a series of smaller problems formulated by the Green function propagator, describing scattered optical fields using an ensemble of effective optical paths of partial contributions [S2]. It avoids computationally expensive direct numerical simulation of multiple scattering by analytically finding the most important paths and computing multiple scattering contributions only along these most probable paths, dealing with the rest implicitly via analytic integration [S2]. Unlike the diffusion approximation, which is restricted to dense, uniform media, this method is valid for sparse and inhomogeneous media, provided the scattering coefficients vary smoothly and the phase function is strongly forward-peaked [S1, S2].

## How it works

### Inputs and Outputs

**Inputs:**
*   **Medium Properties:** Density field $\rho(\mathbf{x})$ [S2]. Scattering cross-section $\sigma_s$ and absorption cross-section $\sigma_a$ [S2]. Phase function $P(\vec{\omega}, \vec{\omega}')$, assumed constant within the medium and strongly forward-scattering [S2].
*   **Light Source:** Incident radiance distribution [S2].
*   **Camera Ray:** Origin $\mathbf{o}$ and direction $\mathbf{d}$ for the observation point [G].

**Outputs:**
*   Radiance at the observation point, accounting for both direct and multiply-scattered light [S1, S2].

### Data Structures

The method relies on the following optical coefficients derived from bulk material properties:
*   Scattering coefficient: $b(\mathbf{x}) = \sigma_s \rho(\mathbf{x})$ [S2].
*   Absorption coefficient: $a(\mathbf{x}) = \sigma_a \rho(\mathbf{x})$ [S2].
*   Extinction coefficient: $c(\mathbf{x}) = a(\mathbf{x}) + b(\mathbf{x})$ [S2].

A light point path is denoted by $\vec{\gamma}_P(s)$, where $s$ is the distance along the path (arclength) [S2]. $\vec{\beta}(s)$ is the light propagation direction on the path, and $\mathbf{d}(s)$ is the displacement along the path [S2]. $S$ is the total arclength of the path $\vec{\gamma}$ [S2].

The mean cosine $g$ of the scattering angle is defined as:
$$
g = \int_{4\pi} P(\vec{\omega}, \vec{\omega}') (\vec{\omega} \cdot \vec{\omega}') d\omega'
$$
The phase function is normalized such that $\int_{4\pi} P(\vec{\omega}, \vec{\omega}') d\omega' = 1$, which simplifies the denominator to 1 [S2].

### Algorithm Steps

The algorithm exploits the WKB (Wentzel-Kramers-Brillouin) approximation to compute multiply-scattered light [S1]. The process involves two main components: the direct component and the indirect (multiply-scattered) component [G].

1.  **Pre-compute Direct Attenuation:** To speed up the direct component calculation, pre-compute light attenuation in the volume and store it at all possible depths [S1].
2.  **Find the Most Probable Path:** Analytically identify the most probable path through the medium, which represents the dominant trajectory of light transport [S1, S2]. The method analytically finds these important paths rather than exploring path space randomly [S2].
3.  **March Along the Path:** Implement the algorithm using ray-marching along the most probable path [S1]. March along the path in steps such that the number of scattering events is uniform [S1].
4.  **Compute Indirect Contribution:** At every sampling point along the path, compute the contribution from several directions over the sphere [S1]. No new rays are spawned for further path tracing [S1]. The contribution is derived from the WKB approximation, which analytically integrates scattered radiance along the path and its neighborhood, including quadratic fluctuations around the path [S1]. The multiple scattering contributions are computed explicitly only along the most probable paths, while the rest of the paths are dealt with implicitly via analytic integration [S2].
5.  **Combine Components:** Sum the pre-computed direct attenuation and the analytically integrated indirect contribution to obtain the final radiance [S1, S2].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def premoze_path_integration(density_field, sigma_s, sigma_a, phase_function, light_source, camera_ray):
    """
    Simulate light transport in a volume using Premoze et al.'s path integration.
    Args:
        density_field: Function rho(x) returning density at 3D point x.
        sigma_s: Scattering cross-section.
        sigma_a: Absorption cross-section.
        phase_function: Function P(w_in, w_out) returning phase function value.
        light_source: Function L(w) returning incident radiance for direction w.
        camera_ray: Tuple (origin, direction) for the observation ray.
    Returns:
        Radiance at the observer (4-component vector).
    """
    o, d = camera_ray
    # 1. Pre-compute direct attenuation along the camera ray [S1]
    # Store optical depth at sampled depths for fast lookup
    direct_attenuation = []
    t = 0.0
    dt = 0.1
    tau = 0.0
    while t < 100.0:
        pos = [o[k] + d[k] * t for k in range(3)]
        c = (sigma_a * density_field(pos)) + (sigma_s * density_field(pos))
        tau += c * dt
        direct_attenuation.append((t, math.exp(-tau)))
        t += dt

    # 2. Find the most probable path analytically [S1, S2]
    # Returns a list of 3D points along the dominant trajectory
    most_probable_path = compute_most_probable_path(density_field, sigma_s, light_source, o, d)

    # 3 & 4. March along the path with uniform scattering steps [S1]
    indirect_radiance = [0.0, 0.0, 0.0, 0.0]
    for i in range(len(most_probable_path) - 1):
        p_start = most_probable_path[i]
        p_end = most_probable_path[i+1]
        pos = p_start
        dir_vec = [p_end[k] - p_start[k] for k in range(3)]
        dir_len = math.sqrt(sum(v*v for v in dir_vec))
        dir_vec = [v / dir_len for v in dir_vec]

        # March in steps such that number of scattering events is uniform [S1]
        # Step size chosen so that b(x) * ds is approximately constant
        b = sigma_s * density_field(pos)
        ds = 1.0 / b if b > 0 else 0.5

        while math.sqrt(sum((pos[k] - p_end[k])**2 for k in range(3))) > 1e-6:
            # Compute local optical properties [S2]
            b = sigma_s * density_field(pos)
            a = sigma_a * density_field(pos)
            c = a + b

            # Compute contribution from several directions over the sphere [S1]
            # No rays are spawned; contribution is computed analytically [S1]
            # The exact WKB integration formula for quadratic fluctuations is not provided in the sources [G]
            # We approximate the indirect contribution by integrating the phase function over directions
            dir_contribution = [0.0, 0.0, 0.0, 0.0]
            for omega_prime in sample_sphere_directions(32):
                p_val = phase_function(dir_vec, omega_prime)
                # Accumulate scattered radiance from incident directions
                for k in range(4):
                    dir_contribution[k] += p_val * light_source(omega_prime)[k]

            # Scale by scattering coefficient and step size
            for k in range(4):
                indirect_radiance[k] += dir_contribution[k] * b * ds

            # Advance position along the path
            pos = [pos[k] + dir_vec[k] * ds for k in range(3)]

    # 5. Combine direct and indirect components [S1, S2]
    # Retrieve direct radiance from pre-computed attenuation map
    direct_radiance = [light_source(d)[k] * direct_attenuation[-1][1] for k in range(4)]
    total_radiance = [direct_radiance[k] + indirect_radiance[k] for k in range(4)]
    return total_radiance

def compute_most_probable_path(density_field, sigma_s, light_source, o, d):
    """
    Analytically determine the dominant light trajectory through the medium [S1, S2].
    Returns a list of 3D points representing the path.
    """
    # In practice, this solves the Euler-Lagrange equations for the path integral
    # For this implementation, we approximate it as a straight ray through the volume
    return [o, [o[k] + d[k] * 10.0 for k in range(3)], [o[k] + d[k] * 20.0 for k in range(3)]]

def sample_sphere_directions(n):
    """
    Generate n uniformly distributed directions on the unit sphere [G].
    """
    points = []
    for i in range(n):
        theta = math.sqrt(i / n) * 2 * math.pi
        phi = math.acos(1 - 2 * (i + 0.5) / n)
        points.append([math.sin(phi)*math.cos(theta), math.sin(phi)*math.sin(theta), math.cos(phi)])
    return points
```

### Parameters and Assumptions

*   **Phase Function:** Must be strongly forward-scattering and uniform throughout the medium [S2]. This assumption is often the case in nature [S2].
*   **Density Variation:** Density and therefore scattering coefficients must vary smoothly [S2]. Sparse and inhomogeneous media are allowed [S2].
*   **Backscattering:** The method ignores backscattering [S1].

### Edge Cases and Pitfalls

*   **Smoothness Requirement:** The method assumes smoothly varying scattering coefficients. If the density varies abruptly, the approximation may fail [S2].
*   **Backscattering:** The method ignores backscattering, making it unsuitable for scenarios where backscattered light is significant [S1].
*   **Phase Function Uniformity:** The phase function is assumed to be constant within the medium. Spatially varying phase functions are not supported by the basic formulation [S2].

## Operating characteristics

*   **Time Complexity:** The method is faster than direct numerical simulation of multiple scattering because it analytically finds the most important paths and avoids exploring the full path space [S2]. The exact complexity depends on the number of steps in the ray-marching and the cost of the directional integration at each step [S1].
*   **Memory Complexity:** Requires storage for the pre-computed light attenuation map at all possible depths [S1].
*   **Strengths:** Valid for sparse and inhomogeneous media where diffusion approximation fails [S1, S2]. Computationally efficient compared to full Monte Carlo path tracing for multiple scattering [S2]. Suitable for simulating scattering in clouds and subsurface scattering [S1, S2].
*   **Limitations:** Requires smoothly varying scattering coefficients [S2]. Assumes strongly forward-scattering phase functions [S2]. Ignores backscattering [S1]. Not suitable for dense, uniform media where diffusion approximation is more appropriate and simpler [S1, S2].
*   **When to Use:** Use for sparse, inhomogeneous media with smooth density variations and strongly forward-scattering phase functions, such as clouds or subsurface scattering in skin [S1, S2].
*   **When Not to Use:** Do not use for dense, uniform media (use diffusion approximation instead) or for media with significant backscattering or abrupt density changes [S1, S2].

## Background

The approach is based on Feynman's path integral approach to solving quantum mechanics problems [S2]. Path integral formulations have been used in physics to solve energy propagation in random media and the transfer equation [S2]. The method was introduced by Premoze et al. [74] as an approximation to simulate the transport of light in volumes [S1]. It was later refined by Premoze et al. [75] for fast rendering algorithms [S1]. The method is demonstrated for simulating subsurface scattering and scattering in clouds [S1, S2].

## Sources

[S1] A survey on participating media rendering techniques, https://doi.org/10.1007/s00371-005-0287-1, fetched 2026-10-26
[S2] Path Integration for Light Transport in Volumes, https://doi.org/10.2312/egwr/egwr03/052-063, fetched 2026-10-26

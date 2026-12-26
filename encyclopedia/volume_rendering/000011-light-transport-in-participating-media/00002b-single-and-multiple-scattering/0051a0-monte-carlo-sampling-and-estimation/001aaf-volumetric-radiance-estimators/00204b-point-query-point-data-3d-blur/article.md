# Point Query × Point Data, 3D Blur

Also called: Conventional Radiance Estimation, Standard volumetric radiance estimate, Jensen and Christensen estimate

## Overview
Point Query × Point Data, 3D Blur estimates the in-scattered radiance at a query point by aggregating the energy of discrete photon points stored within a surrounding three-dimensional volume [S2]. It solves the problem of approximating the integral of incoming radiance from all directions by converting a continuous density estimation problem into a discrete summation over a spherical kernel [S2]. It differs from its child, [Beam Query × Beam Data, 2D Blur](4555-beam-query-beam-data-2d-blur.md), by using discrete point data and blurring in three dimensions rather than restricting the spatial blur to a two-dimensional cross-section [S1].

## How it works
**Inputs and Outputs**
*   **Input:** A query position $\mathbf{x}$, a view direction $\vec{\omega}$, a photon map containing discrete photon points, a spherical kernel radius $r$, and the scattering coefficient $\sigma_s$ of the medium [S2].
*   **Output:** The estimated in-scattered radiance $L_i(\mathbf{x} \rightarrow \vec{\omega})$ at the query point [S2].

**Data Structures**
The photon map stores discrete photon points [S2]. Each photon point $p$ contains a position $\mathbf{x}_p$, a scalar power $\Phi_p$, and a direction vector $\vec{\omega}_p$ representing the direction the photon traveled to reach its current location [S2].

**Algorithm**
1.  Define a three-dimensional query region $R$ centered at $\mathbf{x}$, typically a sphere of radius $r$ [S2].
2.  Identify all photons $p$ in the photon map such that $\mathbf{x}_p \in R$ [S2].
3.  For each photon $p$, compute the scattering angle $\theta_p$ between the incoming photon direction and the view direction $\vec{\omega}$ [S2].
4.  Evaluate the phase function $f(\theta_p)$ for each photon and sum the product of the phase function and photon power for all photons in $R$ [S2].
5.  Divide the accumulated sum by the scattering coefficient $\sigma_s$ and the volume measure $\mu_R(r^3)$ [S2].

**Formula**
The in-scattered radiance $L_i(\mathbf{x} \rightarrow \vec{\omega})$ is estimated as [S2]:

$$
L_i(\mathbf{x} \rightarrow \vec{\omega}) \approx \frac{1}{\sigma_s \mu_R(r^3)} \sum_{p \in R} f(\theta_p) \Phi_p
$$

Where:
*   $\sigma_s$: Scattering coefficient of the medium ($m^{-1}$) [S2].
*   $\mu_R(r^3)$: Volume measure of the query region. For a sphere of radius $r$, $\mu_R(r^3) = \frac{4}{3}\pi r^3$ [S2].
*   $R$: The set of photon indices $p$ such that $\|\mathbf{x}_p - \mathbf{x}\| \le r$ [S2].
*   $f(\theta_p)$: Phase function value for the scattering angle $\theta_p$ [S2].
*   $\Phi_p$: Power of photon $p$ [S2].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
from dataclasses import dataclass
from typing import List

@dataclass
class Photon:
    position: tuple  # (x, y, z)
    power: float
    direction: tuple  # (dx, dy, dz)

def vector_length_sq(v: tuple) -> float:
    return v[0]**2 + v[1]**2 + v[2]**2

def normalize(v: tuple) -> tuple:
    inv_len = 1.0 / math.sqrt(vector_length_sq(v))
    return (v[0] * inv_len, v[1] * inv_len, v[2] * inv_len)

def phase_function_henyey_greenstein(cos_theta: float, g: float = 0.0) -> float:
    """Standard Henyey-Greenstein phase function [G]."""
    cos_theta = max(-1.0, min(1.0, cos_theta))
    g_sq = g * g
    denom = 1.0 + g_sq - 2.0 * g * cos_theta
    return (1.0 - g_sq) / (4.0 * math.pi * (denom ** 1.5))

def point_query_point_data_3d_blur(
    query_point: tuple,
    view_direction: tuple,
    photon_map: List[Photon],
    radius: float,
    scattering_coefficient: float
) -> float:
    """
    Estimates in-scattered radiance at query_point using Point Query x Point Data, 3D Blur.
    """
    # 1. Compute volume measure of the spherical kernel
    volume_measure = (4.0 / 3.0) * math.pi * (radius ** 3)
    
    # 2. Initialize summation accumulator
    total_weighted_power = 0.0
    
    # 3. Normalize view direction once
    view_dir_norm = normalize(view_direction)
    
    # 4. Search for photons within the spherical kernel
    for photon in photon_map:
        # Check if photon is within radius r of query_point
        if vector_length_sq((photon.position[0] - query_point[0],
                             photon.position[1] - query_point[1],
                             photon.position[2] - query_point[2])) <= radius * radius:
            
            # 5. Compute scattering angle cosine
            # Photon direction is the direction it traveled; incoming direction is opposite
            incoming_direction = normalize((-photon.direction[0], 
                                            -photon.direction[1], 
                                            -photon.direction[2]))
            # Dot product gives cos(theta_p)
            cos_theta = (incoming_direction[0] * view_dir_norm[0] + 
                         incoming_direction[1] * view_dir_norm[1] + 
                         incoming_direction[2] * view_dir_norm[2])
            
            # 6. Evaluate phase function and accumulate
            phase_value = phase_function_henyey_greenstein(cos_theta)
            total_weighted_power += phase_value * photon.power
            
    # 7. Normalize by sigma_s and volume measure
    if scattering_coefficient == 0.0 or volume_measure == 0.0:
        return 0.0
        
    radiance = total_weighted_power / (scattering_coefficient * volume_measure)
    return radiance
```

**Parameters**
*   $r$: The radius of the spherical kernel [S1].
*   $\sigma_s$: The scattering coefficient of the medium [S2].

**Edge Cases and Pitfalls**
*   **Empty Kernel:** If no photons fall within the radius $r$, the summation evaluates to zero [S2].
*   **Division by Zero:** The estimate is undefined if $\sigma_s = 0$ or $r = 0$ [S2].
*   **Adaptive Kernels:** The notation assumes spatially constant query regions for simplicity, though spatially adaptive blurring kernels are possible [S2].

## Subtopics

### [Beam Query × Beam Data, 2D Blur](4555-beam-query-beam-data-2d-blur.md)
Computes accumulated in-scattered radiance along an eye ray by querying photon beams and blurring their energy in two dimensions perpendicular to the beam direction. It differs from this method by using continuous beam data instead of discrete point data and restricting the spatial blur to a 2D cross-section, thereby reducing bias for the same radius. Choose it when high accuracy in anisotropic scattering is required and computational cost allows for beam-based structures.

## Operating characteristics
*   Time and memory complexity: Not given in the sources.
*   Measured performance, scaling, strengths, limitations, and usage conditions: Not given in the sources.

## Background
The method was introduced by Jensen and Christensen in 1998 as the standard volumetric radiance estimate for photon mapping in participating media [S2]. It is based on the principle of density estimation, where radiance is approximated by the average power of photons within a local volume [S2].

## Sources
[S1] Real-time volume rendering for three-dimensional fetal ultrasound using volumetric photon mapping., https://doi.org/10.1186/s42492-024-00177-4, fetched 2026-10-26
[S2] A comprehensive theory of volumetric radiance estimation using photon points and beams, https://doi.org/10.1145/1899404.1899409, fetched 2026-10-26

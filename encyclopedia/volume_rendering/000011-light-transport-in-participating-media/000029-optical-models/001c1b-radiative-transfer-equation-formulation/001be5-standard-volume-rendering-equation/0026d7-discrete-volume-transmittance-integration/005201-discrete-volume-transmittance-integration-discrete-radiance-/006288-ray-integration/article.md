# Ray Integration

Also called: Kajiya's Volume Rendering Equation, Light Integration, Scattering Integration, Volume Lighting

## Overview
Ray Integration computes the color and brightness (energy) accumulated as light passes through the interior of a participating medium, accounting for absorption, scattering, and emission effects [S2, unofficial]. It solves the problem of determining the radiance arriving at a camera pixel by integrating the light transport equation along the viewing ray [S1, unofficial]. It provides the continuous mathematical formulation of this accumulation, which serves as the theoretical basis for discrete approximations [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A viewing ray defined by origin $\vec{o}$ and direction $\vec{d}$; the medium's extinction coefficient $\sigma(t)$ (sum of absorption and scattering); the medium's intrinsic color/intensity $c(t)$; and the entry/exit points $t_{near}$ and $t_{far}$ where the ray intersects the medium [S2, unofficial].
*   **Output:** The final color or brightness $C$ of the ray [S2, unofficial].

**Data Structures:**
The method operates on continuous functions defined along the ray parameter $t$. In implementation, these functions are sampled at discrete points or integrated over geometric primitives (e.g., tetrahedra or voxels) [S1, unofficial][S3, unofficial].

**Formulas:**
The core equation for Ray Integration is [S2, unofficial]:

$$C = \int_{t_{near}}^{t_{far}} T(t) \cdot \sigma(t) \cdot c(t) \, dt$$

Where:
*   $C$ is the final color or brightness (energy) of the ray [S2, unofficial].
*   $\sigma(t)$ is the sum of absorption and scattering coefficients at point $t$ [S2, unofficial].
*   $c(t)$ is the medium’s intrinsic color and intensity information at point $t$ [S2, unofficial].
*   $t_{near}$ and $t_{far}$ are the start and end points where the ray intersects the medium [S2, unofficial].

The transmittance $T(t)$, representing the fraction of light surviving from $t_{near}$ to $t$, is defined by the generalized Beer-Lambert Law [S2, unofficial]:

$$T(t) = \exp\left(-\int_{t_{\text{near}}}^{t} \sigma(s) \, ds\right)$$

**Steps:**
1.  For each pixel, cast a ray through the volume [S1, unofficial].
2.  Determine the intersection interval $[t_{near}, t_{far}]$ of the ray with the medium [S2, unofficial].
3.  Evaluate the extinction coefficient $\sigma(t)$ and intrinsic color $c(t)$ at points along the ray [S2, unofficial].
4.  Compute the transmittance $T(t)$ by integrating $\sigma(s)$ from $t_{near}$ to $t$ [S2, unofficial].
5.  Integrate the product $T(t) \cdot \sigma(t) \cdot c(t)$ over the interval $[t_{near}, t_{far}]$ to obtain $C$ [S2, unofficial].

**Pseudocode:**
The following pseudocode implements the continuous integration concept via numerical approximation. In practice, this integral is approximated numerically (e.g., via [Discrete Volume Transmittance Integration > Discrete Radiance Step Integration](14606-discrete-volume-transmittance-integration-discrete-radiance-.md) or specific geometric traversal) [S2, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def ray_integration(ray_origin, ray_direction, medium, num_steps):
    # 1. Determine intersection bounds
    t_near, t_far = intersect_ray_medium(ray_origin, ray_direction, medium)
    if t_near is None or t_far is None:
        return 0.0

    # 2. Initialize accumulator and transmittance
    total_radiance = 0.0
    current_transmittance = 1.0
    dt = (t_far - t_near) / num_steps

    # 3. Numerical Integration
    for i in range(num_steps):
        t = t_near + (i + 0.5) * dt
        
        # Evaluate medium properties at current point
        sigma_t = medium.extinction_coefficient(t)
        c_t = medium.intrinsic_color(t)
        
        # Update transmittance incrementally: T(t) = T(t-dt) * exp(-sigma * dt)
        current_transmittance *= math.exp(-sigma_t * dt)
        
        # Accumulate radiance contribution: T(t) * sigma(t) * c(t) * dt
        total_radiance += current_transmittance * sigma_t * c_t * dt

    return total_radiance

def intersect_ray_medium(ray_origin, ray_direction, medium):
    # Returns (t_near, t_far) or (None, None) if no intersection
    # Implementation depends on medium representation (e.g., tetrahedral mesh or voxel grid)
    return None, None
```

**Edge Cases and Pitfalls:**
*   **Analytic Solution:** Obtaining an analytic solution to the ray integration is essentially impossible for general media, necessitating approximation methods [S2, unofficial].

## Subtopics

### Emission-Only Shading and Compositing
This variant uses an emission-only optical model without light scattering, as described by Max [S3, unofficial]. Voxel densities are stored as 24-bit RGB (8-bit per channel) values indicating emission color [S3, unofficial]. The pixel color intensity $I_p$ is calculated by integrating over the volume along the ray $(\vec{o}, \vec{d})$ [S3, unofficial]:

$$I_p = E \cdot \int_{t_{min}}^{t_{max}} c(\vec{o} + \vec{d} \cdot t) \, dt$$

where $c(\vec{x})$ returns the RGB emission value at $\vec{x}$, the ray enters the volume at $\vec{o} + \vec{d} \cdot t_{min}$ and exits at $\vec{o} + \vec{d} \cdot t_{max}$, and $E$ is a user-defined emission coefficient [S3, unofficial]. Implementation iterates over all voxels the ray passes through, multiplying each voxel's emission color by the intersection distance through that voxel and summing them [S3, unofficial]. This method is not vulnerable to errors where a voxel is accidentally excluded (as can happen with equally spaced steps) and ensures the emission color's effect is proportional to the distance traveled through the voxel, not the step separation [S3, unofficial].

## Operating characteristics
*   **Complexity:** The continuous formulation is computationally intractable for direct evaluation, requiring numerical approximation [S2, unofficial].
*   **Performance:** Real-time rendering requires approximations to achieve plausible results, as exact physical integration is too costly [S2, unofficial].
*   **Strengths:** Provides the rigorous physical basis for volume rendering, correctly accounting for absorption, scattering, and emission [S2, unofficial].
*   **Limitations:** Cannot be solved analytically for general cases; requires numerical approximation [S2, unofficial].

## Background
Ray Integration was first introduced by James T. Kajiya in his 1984 Siggraph paper, "Ray Tracing Volume Densities" [S2, unofficial]. It remains a foundational concept in volume rendering, underpinning modern techniques for simulating light transport in participating media [S2, unofficial].

## Sources
[S1] The LLNL High Accuracy Volume Renderer for Unstructured Data: Capabilities, Current Limits, and Potential for ASCI/VIEWS Deployment, https://digital.library.unt.edu/ark:/67531/metadc1418933/?q=volume data compression rendering, fetched 2026-10-28 (unofficial)
[S2] GLSL Volumetric Rendering (The Rigorous, Harder Version) · Okdalto, https://okdalto.github.io/en/glsl-volumetric-rendering-rigorous/, fetched 2026-10-30 (unofficial)
[S3] Volumetric Ray Tracing with Vulkan, https://theses.liacs.nl/pdf/2018-2019-VoetterRF.pdf, fetched 2026-10-25 (unofficial)

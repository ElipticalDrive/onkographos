# Tetrahedron Edge Hiding via Exponential Extinction Fading

Also called: Exponential Extinction Fading for Tetrahedron Edges

## Overview
A technique to hide the visible geometric edges of tetrahedra in volumetric particle rendering by fading extinction exponentially with distance from the tetrahedron center [S1, unofficial]. It solves the problem of sharp, unnatural edges that appear when using constant extinction within a tetrahedron, which do not resemble real smoke or clouds [S1, unofficial]. It sets itself apart from its parent method, [Analytical Single Scattering with Constant Extinction](23093-analytical-single-scattering-with-constant-extinction.md), by introducing a spatially varying extinction profile that softens boundaries, at the cost of requiring numerical integration for scattering [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Base extinction $\sigma$, view ray direction $V$, entry point scalar distance $z_{min}$, exit point scalar distance $z_{max}$, tetrahedron center $C$, ray origin $O$, particle scale, and falloff parameter $f$ [S1, unofficial].
*   **Outputs:** Faded extinction function $\sigma_t(z)$ along the ray, and approximated scattering integral $C_{scat}$ [S1, unofficial].

**Data Structures:**
No specific complex data structures are required beyond standard ray-tetrahedron intersection data ($z_{min}, z_{max}$) and the tetrahedron center $C$ [S1, unofficial].

**Steps:**
1.  **Compute Geometry:** Calculate the distance $d$ from the entry point $P_{min} = O + z_{min}V$ to the tetrahedron center $C$, and the angle $\alpha$ between the vector $(C - P_{min})$ and the view ray $V$ [S1, unofficial].
2.  **Compute Distance to Center:** For any point $z$ along the view ray, compute the Euclidean distance $l(z)$ from $z$ to the center $C$ using the law of cosines [S1, unofficial]:
    $$l(z) = \sqrt{-2 d(z - z_{min}) \cos(\alpha) + d^2 + (z - z_{min})^2}$$
3.  **Compute Falloff Parameter:** Calculate the falloff parameter $u$ based on the particle scale and the artist-friendly falloff parameter $f$ [S1, unofficial]:
    $$u = \text{particle scale} \times f$$
4.  **Compute Faded Extinction:** Evaluate the extinction $\sigma_t(z)$ at point $z$ using the exponential fading function [S1, unofficial]:
    $$\sigma_t(z) = \sigma e^{\left( \frac{50(2d(z - z_{min}) \cos(\alpha) - d^2 - (z - z_{min})^2)}{u^2} \right)}$$
    Note that the exponent is equivalent to $-50 l(z)^2 / u^2$ [S1, unofficial].
5.  **Integrate Scattering:** Because the faded extinction function makes analytical integration of the scattering equation $C_{scat}$ impractical, use a numerical approximation method (see Subtopics) [S1, unofficial].

**Parameters:**
*   **$f$ (Falloff Parameter):** Ranges from 0 to 10. Controls the distance over which extinction fades [S1, unofficial].
    *   Typical value $f=1.6$: Eliminates hard edges for lower extinction values while maximizing tetrahedron pixel usage [S1, unofficial].
    *   Lower values (e.g., $f=1.2$): Needed for higher extinction values to eliminate edge artifacts [S1, unofficial].
    *   Performance: The falloff parameter improves performance as it decreases, taking effect around value 6 [S1, unofficial].
*   **$\sigma$ (Base Extinction):** The constant extinction value from the parent method [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Numerical Integration Artifacts:** Using Taylor series integration for the scattering integral results in visible geometric edges and objectionable firefly artifacts [S1, unofficial].
*   **Precision:** The exponential term can become very small or large depending on $u$ and $l(z)$, potentially causing underflow or overflow if not handled carefully [G].
*   **Boundary Conditions:** The formula assumes the ray intersects the tetrahedron [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(v1, v2):
    return v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2]

def compute_faded_extinction(z, z_min, origin, center, V, sigma, particle_scale, falloff_f):
    """Computes the faded extinction at scalar distance z along the view ray."""
    p_min = (origin[0] + z_min * V[0], origin[1] + z_min * V[1], origin[2] + z_min * V[2])
    vec_to_center = (center[0] - p_min[0], center[1] - p_min[1], center[2] - p_min[2])
    d = math.sqrt(dot(vec_to_center, vec_to_center))
    cos_alpha = dot(vec_to_center, V) / d
    dz = z - z_min
    l_sq = -2.0 * d * dz * cos_alpha + d * d + dz * dz
    u = particle_scale * falloff_f
    exponent = -50.0 * l_sq / (u * u)
    if exponent > 700.0:
        exponent = 700.0
    return sigma * math.exp(exponent)

def compute_optical_depth(z, z_min, origin, center, V, sigma, particle_scale, falloff_f):
    """Computes optical depth from z_min to z by numerically integrating faded extinction."""
    steps = 10
    depth = 0.0
    dz_step = (z - z_min) / steps
    for i in range(steps):
        z_sample = z_min + (i + 0.5) * dz_step
        depth += compute_faded_extinction(z_sample, z_min, origin, center, V, sigma, particle_scale, falloff_f) * dz_step
    return depth

def integrate_scattering_simpson(z_min, z_max, origin, center, V, sigma, sigma_s, particle_scale, falloff_f):
    """Approximates the scattering integral using Simpson's rule."""
    mid = (z_min + z_max) / 2.0
    tau_min = compute_optical_depth(z_min, z_min, origin, center, V, sigma, particle_scale, falloff_f)
    tau_mid = compute_optical_depth(mid, z_min, origin, center, V, sigma, particle_scale, falloff_f)
    tau_max = compute_optical_depth(z_max, z_min, origin, center, V, sigma, particle_scale, falloff_f)
    f_min = sigma_s * math.exp(-tau_min)
    f_mid = sigma_s * math.exp(-tau_mid)
    f_max = sigma_s * math.exp(-tau_max)
    return (z_max - z_min) / 6.0 * (f_min + 4.0 * f_mid + f_max)
```

## Subtopics

### Extinction Fading
A performance optimization that reduces effective extinction to allow early termination or reduced shading effort in low-extinction areas [S1, unofficial]. It sets itself apart by exposing the falloff parameter $f$ as an artist-friendly control rather than a fixed constant [S1, unofficial]. Choose it when performance is critical and some edge visibility is acceptable, or when combined with higher step counts for high extinction values [S1, unofficial]. See [Analytical Single Scattering with Constant Extinction](23093-analytical-single-scattering-with-constant-extinction.md) [S1, unofficial].

### Taylor Series Integration of Scattering
A numerical approximation method for integrating scattering $C_{scat}$ when using faded extinction, chosen because analytical integration is impractical [S1, unofficial]. It sets itself apart from Simpson's rule by using derivative-based expansion rather than polynomial interpolation [S1, unofficial]. Choose it only for experimentation, as it produces visible geometric edges and objectionable firefly artifacts [S1, unofficial]. See [Analytical Single Scattering with Constant Extinction](23093-analytical-single-scattering-with-constant-extinction.md) [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The extinction calculation is $O(1)$ per sample [G]. The scattering integration is $O(1)$ if using Simpson's rule (3 evaluations) or $O(n)$ if using Taylor series ($n$ derivatives) [G].
*   **Memory Complexity:** $O(1)$, no additional data structures required [G].
*   **Measured Performance:** The falloff parameter improves performance as it decreases, taking effect around value 6 [S1, unofficial].
*   **Strengths:** Effectively hides hard geometric edges of tetrahedra, producing more natural-looking volumetric smoke/clouds [S1, unofficial].
*   **Limitations:** Requires numerical integration for scattering, which can introduce artifacts if not done carefully (e.g., Taylor series) [S1, unofficial]. Analytical integration is not possible with the faded extinction function [S1, unofficial].
*   **When to Use:** When visual quality of particle edges is important and performance allows for numerical integration [S1, unofficial].
*   **When Not to Use:** When high extinction values are present and low falloff parameters are needed, which may require higher step counts [S1, unofficial]. When using Taylor series integration due to artifacts [S1, unofficial].

## Background
Originated in the dissertation "Volumetric Rendering of Particle" by Sandilya Jandhyala [S1, unofficial]. The method was developed to address the visible geometric edges that appear when using constant extinction within a tetrahedron, which do not resemble real smoke or clouds [S1, unofficial]. The Taylor series integration approach was explored but discarded due to artifacts, leading to the recommendation of Simpson's rule [S1, unofficial].

## Sources
[S1] PDF Volumetric Rendering of Particle, https://jysandy.github.io/Sandilya-Jandhyala-Dissertation.pdf, fetched 2026-10-29 (unofficial)

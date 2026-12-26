# Zhukov Obscurance

Also called: Ambient Occlusion (Zhukov et al.), Ambient Occlusion Approximation (Zhukov et al.), Distance Ambient Effect, Geometric Obscurance, Obscurance, Obscurance Illumination Model

## Overview
Zhukov Obscurance is a local illumination approximation that attenuates ambient light based on the distance to the nearest occluding geometry [S2, unofficial]. It generalizes standard binary ambient occlusion by replacing the visibility function with a distance suitability function $\rho(d(x, \omega))$ [S2, unofficial]. Unlike standard ambient occlusion which yields a binary 0 or 1, this method provides a smooth gradient of darkening based on proximity [S2, unofficial]. It is distinct from global illumination techniques as it ignores indirect bounces and considers only local geometry [S1, unofficial].

## How it works
**Inputs:** Surface point position $x$, surface normal $n$, decay parameter $\tau > 0$, ambient light intensity $I_a$, and diffuse reflectance $k_a(x)$ [S2, unofficial].

**Outputs:** Obscurance value $W(x) \in [0, 1]$ and final ambient intensity $I(x)$ [S2, unofficial].

**Data Structures:** Not given in the sources. Results can be stored as vertex attributes or texture maps for static scenes [S2, unofficial].

**Steps:**
1. For each direction $\omega$ in the hemisphere $\Omega$ above $n$, compute $d(x, \omega)$ as the distance to the first intersection with occluding geometry [S2, unofficial].
2. Evaluate the distance suitability $\rho(d(x, \omega)) = 1 - e^{-\tau d(x, \omega)}$ [S2, unofficial].
3. Compute the integrand $\rho(d(x, \omega)) |\omega \cdot n|$ [S2, unofficial].
4. Integrate over the hemisphere $\Omega$ and scale by $1/\pi$ to obtain $W(x, n)$ [S2, unofficial].

**Formulas:**
The obscurance value $W(x, n)$ is defined as [S2, unofficial]:
$$
W(x, n) = \frac{1}{\pi} \int_{\Omega} \rho(d(x, \omega)) |\omega \cdot n| d\omega
$$
where $W(x, n)$ ranges from 0 (fully occluded) to 1 (fully open) [S2, unofficial]. The hemisphere $\Omega$ contains all directions above the surface normal $n$ [S2, unofficial]. The distance suitability function $\rho(d)$ maps intersection distance to ambient light magnitude [S2, unofficial]. The distance $d(x, \omega)$ is the distance to the first intersection in direction $\omega$ [S2, unofficial].

The distance suitability function $\rho(d)$ is modeled as [S2, unofficial]:
$$
\rho(d) = 1 - e^{-\tau d}
$$
where $\tau$ is a positive parameter defining the decay rate [S2, unofficial]. The function satisfies $\rho(0) = 0$ (fully occluded), $\rho(+\infty) = 1$ (fully open), $\rho'(d) > 0$ (monotonically increasing), and $\rho''(d) < 0$ (monotonically decreasing derivative/smoothness) [S2, unofficial].

The final reflected intensity $I(x)$ is calculated as [S2, unofficial]:
$$
I(x) = I_a k_a(x) W(x)
$$
where $I_a$ is the ambient light intensity and $k_a(x)$ is the diffuse reflectance for ambient light [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def zhukov_obscurance(x, n, tau, raycaster):
    """
    Computes Zhukov Obscurance for a surface point.
    Args:
        x: Point position (vec3).
        n: Surface normal (vec3).
        tau: Positive decay rate parameter.
        raycaster: Function returning distance to first intersection for ray origin/direction.
    Returns:
        W: Obscurance value in [0, 1].
    """
    # The sources define W(x, n) as an exact integral over the hemisphere [S2, unofficial].
    # A numerical integration method is not specified in the sources.
    # Implementation requires evaluating: (1/pi) * integral over Omega of rho(d(x, omega)) * |omega . n| domega
    # where d(x, omega) is the distance to the first intersection in direction omega [S2, unofficial].
    # rho(d) = 1.0 - math.exp(-tau * d) [S2, unofficial].
    pass
```

**Parameters:** $\tau$ is a positive parameter defining the decay rate [S2, unofficial]. Typical values are not given in the sources [S2, unofficial].

**Edge Cases and Pitfalls:** If $d=0$, $\rho(0)=0$ correctly indicates full occlusion [S2, unofficial]. The method does not account for indirect illumination and only considers local geometry, making it not physically accurate [S1, unofficial].

## Operating characteristics
Time complexity depends on the cost of computing $d(x, \omega)$ for directions over the hemisphere and the chosen numerical integration method [G]. Memory complexity is low, as it computes values per point and can store results in texture maps or vertex attributes for static scenes [S2, unofficial]. Strengths include providing smooth, distance-based occlusion gradients and operating independently of light sources [S2, unofficial]. Limitations are that it ignores indirect illumination and only considers local geometry, making it not physically accurate [S1, unofficial]. Use it when a smooth, distance-based ambient darkening is desired for static geometry and performance is critical [S2, unofficial]. Do not use it when physically accurate global illumination is required [S1, unofficial].

## Background
Zhukov Obscurance was introduced by Zhukov, Iones, and Kronin in 1998 as an approximation for global illumination through occlusions [S1, unofficial]. It was developed to determine the occlusion of ambient light at interpolated points [S1, unofficial]. The technique was later elaborated upon by Iones et al. in 2003, who defined the distance suitability function properties and the exponential decay model [S2, unofficial]. It is used to approximate ambient light occlusion and can be pre-computed for static scenes [S2, unofficial].

## Sources
[S1] A Tile-Based Approach for Photo-Realistic Volume Rendering, http://hdl.handle.net/1794/23836, fetched 2026-10-26 (unofficial)
[S2] GPU Ray Marching for Ambient Occlusion, https://www.scribd.com/document/520755804/imm6392, fetched 2026-10-28 (unofficial)

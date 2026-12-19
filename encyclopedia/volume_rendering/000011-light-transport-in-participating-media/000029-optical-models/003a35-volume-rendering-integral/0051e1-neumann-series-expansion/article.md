# Neumann Series Expansion

Also called: Neumann Series, Neumann Series Solution

## Overview
The Neumann Series Expansion solves the Volume Rendering Integral by iteratively substituting the integral equation into itself, expressing incoming radiance as an infinite sum of terms corresponding to light undergoing 0, 1, 2, ... scattering events [S1, unofficial]. It provides an exact analytical formulation without basis function approximations or precomputed caches [S1, unofficial].

## How it works
**Inputs and Outputs:**
* Input: Emissive radiance field $L_e(\vx, \vomega)$, extinction coefficient $\sigma_t(\vx)$, scattering coefficient $\sigma_s(\vx)$, phase function $f_p(\vx, \vomega', \vomega)$, and scene geometry [G].
* Output: Incoming radiance $L_i(\vx, \vomega)$ at point $\vx$ in direction $\vomega$ [S1, unofficial].

**Data Structures:**
The method relies on two integral operators defined over the domain:
1. **Geometric Attenuation Operator ($\mathbf{G}$):** Applies free-streaming and extinction along a ray segment [G]. For a path from $\vx$ to $\vx'$, it applies the transmittance $T(\vx, \vx') = \exp(-\int_{\vx}^{\vx'} \sigma_t(s) ds)$ [G].
2. **Scattering Operator ($\mathbf{K}$):** Represents a single scattering event by integrating incoming radiance over the unit sphere $\mathcal{S}^2$, weighted by $\sigma_s$ and $f_p$ [G].

**Formulas:**
The incoming radiance $L_i$ is the sum of the direct term (0 scatterings) and subsequent scattered terms:
$$ L_i = \sum_{n=0}^\infty (\mathbf{G}\mathbf{K})^n \mathbf{G} L_e $$
Expanding the first few terms:
$$ L_i = \mathbf{G} L_e + \mathbf{G}\mathbf{K}\mathbf{G} L_e + (\mathbf{G}\mathbf{K})^2 \mathbf{G} L_e + \cdots $$
* The term $\mathbf{G} L_e$ represents light traveling directly from the source $L_e$ to the point, attenuated by $\mathbf{G}$, even if no scattering occurs [S1, unofficial].
* The term $\mathbf{G}\mathbf{K}\mathbf{G} L_e$ represents light that scatters once [S1, unofficial].
* The term $(\mathbf{G}\mathbf{K})^n \mathbf{G} L_e$ represents light that has undergone $n$ scattering events [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def neumann_series_expansion(L_e, sigma_t_func, sigma_s_func, phase_func, ray_origin, ray_direction, max_n, distance):
    """Computes incoming radiance Li using the first max_n+1 terms of the Neumann Series."""
    Li = 0.0
    # Term 0: G * L_e
    T = math.exp(-sigma_t_func(ray_origin) * distance)
    current_term = T * L_e(ray_origin, -ray_direction)
    Li += current_term

    # Terms 1 to max_n: (G K)^n G L_e
    for n in range(1, max_n + 1):
        # K operator: single scattering integral over unit sphere
        integral = 0.0
        num_samples = 16
        for i in range(num_samples):
            phi = 2.0 * math.pi * i / num_samples
            theta = math.acos(1.0 - 2.0 * i / num_samples)
            omega_in = np.array([math.sin(theta)*math.cos(phi), math.sin(theta)*math.sin(phi), math.cos(theta)])
            # Evaluate Li for incoming direction (recursive call computes lower-order terms)
            Li_in = neumann_series_expansion(L_e, sigma_t_func, sigma_s_func, phase_func, ray_origin, omega_in, n - 1, distance)
            fp = phase_func(ray_origin, -omega_in, omega_in)
            integral += Li_in * sigma_s_func(ray_origin) * fp
        K_val = (integral / num_samples) * (4.0 * math.pi)

        # G operator: geometric attenuation
        T = math.exp(-sigma_t_func(ray_origin) * distance)
        current_term = T * K_val
        Li += current_term
    return Li
```
*Note: Evaluating $L_i$ for the spherical integral recursively applies the same series expansion, which is standard practice [G].*

**Edge Cases:**
* **Truncation:** The series is formally exact but practically evaluated by truncation at finite $N$, introducing approximation error [S1, unofficial].
* **Precision:** High-order terms require careful numerical integration to avoid variance explosion or floating-point underflow [G].

## Subtopics

### [Path Integral Formulation](14634-path-integral-formulation.md)
Expresses the transport as a sum over paths $\mathcal{P}$, serving as the basis for path tracing integrators.

## Operating characteristics
* **Complexity:** Theoretically infinite; practically truncated at $N$ terms. Each term requires an additional spherical integration [G].
* **Performance:** Computationally expensive for high-order terms due to nested integrals [G]. Measured performance on specific hardware and resolutions is not given in the sources [G].
* **Strengths:** Exact analytical representation; no basis approximation error [S1, unofficial].
* **Limitations:** Slow convergence in highly scattering media; difficult to implement efficiently for arbitrary scenes without path tracing [G].

## Background
The Neumann Series is a standard mathematical technique for solving integral equations [G]. In volume rendering, it is derived from the Volume Rendering Integral (RTE) by iterative substitution [S1, unofficial]. It is foundational for understanding path-based rendering methods [G].

## Sources
[S1] ボリュームレンダリング方程式(Volume Rendering Equation) 2, https://rayspace.xyz/notes/VLTE2/, fetched 2026-10-30 (unofficial)

# Spherical Harmonics Expansion for Scattering
Also called: SH Expansion for Extinction, SH-based Extinction Evaluation
## Overview
This method evaluates the extinction coefficient $\sigma_t(\omega)$ at each step of ray marching between scattering events using a spherical harmonics (SH) expansion [S1]. It enables the rendering of materials with anisotropic scattering properties, such as micro-flake or wood structures, by replacing isotropic assumptions with direction-dependent extinction [S1]. It differs from its parent [Ray Marching with Spherical Harmonics (SH) Basis](15339-ray-marching-with-spherical-harmonics-sh-basis.md) by specifically addressing the evaluation of the extinction term rather than just the phase function or radiance propagation [S1].
## How it works
**Inputs and Outputs:**
- Input: Direction $\omega$ (unit vector) and precomputed SH coefficients for the extinction field [S1].
- Output: Scalar extinction coefficient $\sigma_t(\omega)$ [S1].

**Data Structures:**
- SH Coefficients: A flat array of size $(L+1)^2$ containing real-valued coefficients $c_{lm}$ for expansion order $L$ [G].
- Direction: Represented as a unit vector $(x, y, z)$ or spherical coordinates $(\theta, \phi)$ [G].

**Steps:**
1. **Convert Direction:** If the input is a unit vector, convert to spherical coordinates $(\theta, \phi)$ where $\theta \in [0, \pi]$ and $\phi \in [0, 2\pi)$ [G].
2. **Evaluate Basis Functions:** Compute the real spherical harmonics $Y_{lm}(\theta, \phi)$ for all $l \in [0, L]$ and $m \in [-l, l]$ [G].
3. **Dot Product:** Compute the dot product of the SH coefficients and the basis functions to obtain $\sigma_t(\omega)$ [G].

**Formula:**
$$ \sigma_t(\omega) = \sum_{l=0}^{L} \sum_{m=-l}^{l} c_{lm} Y_{lm}(\theta, \phi) $$
Where:
- $c_{lm}$ are the precomputed SH coefficients for the extinction field [G].
- $Y_{lm}(\theta, \phi)$ are the real spherical harmonics basis functions [G].
- $L$ is the maximum degree of the expansion [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def evaluate_sh_extinction(theta, phi, coefficients, max_order):
    sigma_t = 0.0
    idx = 0
    cos_theta = math.cos(theta)
    sin_theta = math.sin(theta)
    for l in range(max_order + 1):
        for m in range(-l, l + 1):
            y_lm = _sh_basis(l, m, cos_theta, sin_theta, phi)
            sigma_t += coefficients[idx] * y_lm
            idx += 1
    return sigma_t

def _sh_basis(l, m, cos_theta, sin_theta, phi):
    # Standard real SH evaluation [G]
    if m == 0:
        return _legendre(l, 0, cos_theta) * math.sqrt((2 * l + 1) / (4 * math.pi))
    elif m > 0:
        return _legendre(l, m, cos_theta) * math.sqrt((2 * l + 1) / (4 * math.pi) * math.factorial(l - m) / math.factorial(l + m)) * math.cos(m * phi)
    else:
        return _legendre(l, -m, cos_theta) * math.sqrt((2 * l + 1) / (4 * math.pi) * math.factorial(l - m) / math.factorial(l + m)) * math.sin(-m * phi)

def _legendre(l, m, x):
    # Standard associated Legendre polynomial evaluation [G]
    if m > l: return 0.0
    if l == 0: return 1.0
    if l == 1 and m == 0: return x
    if l == 1 and m == 1: return math.sqrt(max(0.0, 1.0 - x * x))
    pmm = 1.0
    if m > 0:
        somx2 = math.sqrt(max(0.0, 1.0 - x * x))
        fact = 1.0
        for i in range(1, m + 1):
            pmm *= -fact * somx2
            fact += 2.0
    if l == m: return pmm
    ppp = x * (2 * l - 1) * pmm
    for ll in range(m + 2, l + 1):
        ppp = (x * (2 * ll - 1) * pmm - (ll + m - 1) * ppp) / (ll - m)
        pmm = ppp
    return ppp
```

**Edge Cases and Pitfalls:**
- **Precision:** SH evaluation can suffer from numerical instability at high orders; use stable implementations of associated Legendre polynomials [G].
- **Boundary Conditions:** Ensure $\theta$ and $\phi$ are correctly mapped from the direction vector to avoid discontinuities [G].
- **Degenerate Input:** If the direction is undefined (zero vector), handle appropriately with a guard before evaluation [G].
## Subtopics

### [Spherical Harmonics Expansion of Phase Function](24373-spherical-harmonics-expansion-of-phase-function.md)
Expands the scattering phase function $P(\hat{\mathbf{n}}, \hat{\mathbf{n}}')$ into SH coefficients to convert solid angle integrations into algebraic operations on coefficients. Chosen when efficient angular integration is required for participating media, building on this extinction evaluation method.

## Operating characteristics
**Time and Memory Complexity:**
- Time: $O(L^2)$ per evaluation, where $L$ is the SH order [G].
- Memory: $O(L^2)$ to store coefficients [G].

**Measured Performance:**
- Evaluating $\sigma_t(\omega)$ via SH expansion incurs additional computational costs compared to isotropic scattering [S1].
- Most of the extra time is spent evaluating $\sigma_t(\omega)$ at every step of ray marching between scattering events [S1].

**Strengths and Limitations:**
- **Strengths:** Retains full advantages of physics-based rendering for anisotropic materials [S1].
- **Limitations:** Higher computational cost than isotropic models [S1]. Considerable opportunities for future optimization exist [S1].

**When to Use:**
- Use for materials with anisotropic scattering, such as wood or micro-flake materials [S1].
- Not recommended for isotropic materials where simpler models suffice [G].
## Background
**Origin:**
- The method is part of a radiative transfer framework for rendering materials with anisotropic structures, introduced in the cited work [S1].
- The specific application to extinction evaluation in ray marching is described in the context of the micro-flake model and wood rendering [S1].

**History and Development:**
- The approach builds on the established use of spherical harmonics for representing directional functions in computer graphics [G].
- The source notes mention that the current implementation involves evaluating a spherical harmonics expansion, leaving room for optimization [S1].

**Where it is Used:**
- Rendering heterogeneous materials with anisotropic structures, such as wood [S1].
- Micro-flake models for simulating layered or flaky materials [S1].
## Sources
[S1] A radiative transfer framework for rendering materials with anisotropic ..., https://www.cs.cornell.edu/~kb/publications/SIG10AnisoTR.pdf, fetched 2026-10-29

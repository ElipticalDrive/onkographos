# Spherical Harmonics Expansion of Phase Function
Also called: Phase Function SH Expansion, SH Expansion of Phase Function
## Overview
This method expands the scattering phase function $P(\hat{\mathbf{n}}, \hat{\mathbf{n}}')$ into a series of spherical harmonics to convert complex solid angle integrations into algebraic operations on expansion coefficients [S1, unofficial]. It solves the problem of efficiently evaluating the scattering integral in participating media by decoupling the angular dependence of scattering from the spatial radiance field [S1, unofficial]. Unlike direct numerical quadrature over the sphere, which scales with the number of samples, this approach reduces the integration to a sum over harmonic coefficients, enabling compact representation of the scattering operator [G]. It builds on [Spherical Harmonics Expansion for Scattering](24187-spherical-harmonics-expansion-for-scattering.md).
## How it works
**Inputs:**
- Phase function $P(\hat{\mathbf{n}}, \hat{\mathbf{n}}')$, defined for incoming direction $\hat{\mathbf{n}}'$ and outgoing direction $\hat{\mathbf{n}}$ [S1, unofficial].
- Blurred radiance field $L_{blur}(s, \mathbf{x}, \hat{\mathbf{n}}')$, representing the radiance at position $\mathbf{x}$ along ray parameter $s$ in direction $\hat{\mathbf{n}}'$ [S1, unofficial].
- Spherical harmonic basis functions $Y_{jm}(\hat{\mathbf{n}})$ [S1, unofficial].

**Outputs:**
- Phase function expansion coefficients $P_{jm}$ [S1, unofficial].
- Projected blurred radiance coefficients $L_{blur}^{jm}(s, \mathbf{x}, \hat{\mathbf{n}})$ [S1, unofficial].
- Reduced scattering integral result [S1, unofficial].

**Data Structures:**
- Coefficients $P_{jm}$ and $L_{blur}^{jm}$: Not given in the sources.

**Steps:**
1. **Expand the Phase Function:** Represent the phase function as a double sum over spherical harmonics. Since spherical harmonics form a complete orthogonal basis, the expansion is exact in the limit of infinite degree [S1, unofficial]:
   $$P(\hat{\mathbf{n}}, \hat{\mathbf{n}}') = \sum_{j=0}^\infty \sum_{m=-j}^j P_{jm} Y_{jm}(\hat{\mathbf{n}}) Y_{jm}^*(\hat{\mathbf{n}}') \quad (85)$$
   Here, $P_{jm}$ are the expansion coefficients, $Y_{jm}$ are the spherical harmonic basis functions, and $*$ denotes complex conjugation [S1, unofficial].

2. **Project the Blurred Radiance:** Compute the projection of the blurred radiance field onto the spherical harmonic basis for a fixed outgoing direction $\hat{\mathbf{n}}$ and position $\mathbf{x}$ [S1, unofficial]:
   $$L_{blur}^{jm}(s, \mathbf{x}, \hat{\mathbf{n}}) = \int d\Omega' Y_{jm}^*(\hat{\mathbf{n}}') L_{blur}(s, \mathbf{x} - \hat{\mathbf{n}} s, \hat{\mathbf{n}}') \quad (87)$$
   This integral computes the $jm$-th coefficient of the radiance field [S1, unofficial].

3. **Reduce the Solid Angle Integration:** Substitute the phase function expansion into the scattering integral. The integral over the incoming direction $\hat{\mathbf{n}}_0$ and outgoing direction $\hat{\mathbf{n}}'$ simplifies due to the orthogonality of spherical harmonics [S1, unofficial]:
   $$\int d\Omega_0 Y_{jm}^*(\hat{\mathbf{n}}_0) \int d\Omega' P(\hat{\mathbf{n}}_0, \hat{\mathbf{n}}') L_{blur}(s, \mathbf{x} - \hat{\mathbf{n}} s, \hat{\mathbf{n}}') = P_{jm} L_{blur}^{jm}(s, \mathbf{x}, \hat{\mathbf{n}}) \quad (86)$$
   This step effectively decouples the angular scattering properties (encoded in $P_{jm}$) from the spatial radiance distribution (encoded in $L_{blur}^{jm}$) [S1, unofficial].

**Parameters:**
- Maximum spherical harmonic degree $J_{max}$: Determines the resolution of the angular approximation. Not given in the sources.
- Normalization of $Y_{jm}$: Standard orthonormal normalization is assumed. Not given in the sources.

**Edge Cases and Pitfalls:**
- Truncation error, complex arithmetic handling, and boundary conditions: Not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def expand_phase_function(phase_func, quad_pts, quad_weights, max_degree):
    """Compute P_jm by projecting phase_func onto Y_jm."""
    P_jm = {}
    for j in range(max_degree + 1):
        for m in range(-j, j + 1):
            val = 0.0
            for n_prime, w in zip(quad_pts, quad_weights):
                # P(n, n') * Y_jm(n) * Y_jm*(n') integrated over dOmega'
                val += w * phase_func(n, n_prime) * Y_jm(n) * Y_jm(n_prime).conjugate()
            P_jm[(j, m)] = val
    return P_jm

def project_radiance(radiance_field, quad_pts, quad_weights, pos, ray_dir, s, max_degree):
    """Compute L_blur_jm by projecting blurred radiance onto Y_jm*."""
    L_blur_jm = {}
    offset_pos = pos - ray_dir * s
    for j in range(max_degree + 1):
        for m in range(-j, j + 1):
            val = 0.0
            for n_prime, w in zip(quad_pts, quad_weights):
                # L_blur(s, x - n*s, n') * Y_jm*(n') integrated over dOmega'
                val += w * radiance_field(offset_pos, n_prime) * Y_jm(n_prime).conjugate()
            L_blur_jm[(j, m)] = val
    return L_blur_jm

def compute_scattering(P_jm, L_blur_jm, max_degree):
    """Sum P_jm * L_blur_jm to evaluate the reduced integral."""
    total = 0.0
    for j in range(max_degree + 1):
        for m in range(-j, j + 1):
            total += P_jm[(j, m)] * L_blur_jm[(j, m)]
    return total
```
*Note: `quad_pts` and `quad_weights` are precomputed quadrature points and weights over the unit sphere [G]. `Y_jm` is a standard spherical harmonic evaluation function [G].*
## Subtopics

### [Multiple Scattering Approximation ($L_{2+}$)](24379-multiple-scattering-approximation-l-2.md)
The $L_{2+}$ approximation computes radiance contributions from multiple scattering events (second order and higher) in participating media by leveraging a spherical harmonic expansion of the phase function. It solves the problem of efficiently estimating the "blurred" radiance field that results from light scattering many times, which is computationally prohibitive to trace directly [G]. Unlike single scattering, which is computed via direct integration along the ray, $L_{2+}$ decouples the angular dependence (handled by SH coefficients $P_{jm}$ and basis functions $Y_{jm}$) from the spatial attenuation (handled by optical depth integrals), allowing for a compact integral formulation. It builds on [Spherical Harmonics Expansion of Phase Function](24373-spherical-harmonics-expansion-of-phase-function.md).

## Operating characteristics
- **Time Complexity:** The complexity scales with the number of SH coefficients, proportional to $(J_{max}+1)^2$ [G]. Each coefficient computation involves a sphere integral approximated by quadrature with $N_q$ points, costing $O((J_{max}+1)^2 N_q)$ [G]. The final summation is $O((J_{max}+1)^2)$ [G].
- **Memory Complexity:** Storage for $P_{jm}$ and $L_{blur}^{jm}$ is $O((J_{max}+1)^2)$ [G].
- **Strengths:** Reduces the dimensionality of the scattering integral from a 2D angular integral to a 1D sum over coefficients [G]. Enables efficient evaluation of scattering in complex media [G].
- **Limitations:** Requires high $J_{max}$ for accurate representation of sharp scattering peaks [G]. The blurred radiance field itself may be expensive to compute [G].
- **When to Use:** Suitable for participating media where scattering is significant and the phase function can be well-approximated by a moderate number of spherical harmonics [G].
- **When Not to Use:** Not suitable for highly anisotropic scattering with very sharp peaks unless very high $J_{max}$ is used, which may be computationally prohibitive [G]. Also not suitable if the radiance field varies rapidly in angle, requiring many coefficients [G].
## Background
The use of spherical harmonics for expanding phase functions in radiative transfer and volume rendering has a long history [G]. The specific formulation presented here, including the reduction of solid angle integrations to coefficients $P_{jm}$ and $L_{blur}^{jm}$, is detailed in [S1, unofficial]. This approach is part of a broader family of methods that use harmonic expansions to simplify the radiative transfer equation [G].
## Sources
[S1] Concepts for Volume Rendering, https://jtessen.people.clemson.edu/reports/papers_files/volumerendering.pdf, fetched 2026-10-29 (unofficial)

# Spherical Harmonics Expansion of Phase Function
Also called: Phase Function SH Expansion, SH Expansion of Phase Function
## Overview
This method expands the scattering phase function $P(\hat{\mathbf{n}}, \hat{\mathbf{n}}')$ into a series of spherical harmonics to convert complex solid angle integrations into algebraic operations on expansion coefficients [S1, unofficial]. It solves the problem of efficiently evaluating the scattering integral in participating media by decoupling the angular dependence of scattering from the spatial radiance field [S1, unofficial]. Unlike direct numerical quadrature over the sphere, which scales with the number of samples, this approach reduces the integration to a sum over harmonic coefficients, enabling compact representation of the scattering operator [G]. It builds on [Spherical Harmonics Expansion for Scattering](24187-spherical-harmonics-expansion-for-scattering.md) [S1, unofficial].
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
- Coefficients $P_{jm}$ and $L_{blur}^{jm}$: Not specified in the sources [S1, unofficial].

**Steps:**
1. **Expand the Phase Function:** Represent the phase function as a double sum over spherical harmonics [S1, unofficial]. Since spherical harmonics form a complete orthogonal basis, the expansion is exact in the limit of infinite degree [S1, unofficial]:
   $$P(\hat{\mathbf{n}}, \hat{\mathbf{n}}') = \sum_{j=0}^\infty \sum_{m=-j}^j P_{jm} Y_{jm}(\hat{\mathbf{n}}) Y_{jm}^*(\hat{\mathbf{n}}') \quad (85)$$
   Here, $P_{jm}$ are the expansion coefficients, $Y_{jm}$ are the spherical harmonic basis functions, and $*$ denotes complex conjugation [S1, unofficial].

2. **Project the Blurred Radiance:** Compute the projection of the blurred radiance field onto the spherical harmonic basis for a fixed outgoing direction $\hat{\mathbf{n}}$ and position $\mathbf{x}$ [S1, unofficial]:
   $$L_{blur}^{jm}(s, \mathbf{x}, \hat{\mathbf{n}}) = \int d\Omega' Y_{jm}^*(\hat{\mathbf{n}}') L_{blur}(s, \mathbf{x} - \hat{\mathbf{n}} s, \hat{\mathbf{n}}') \quad (87)$$
   This integral computes the $jm$-th coefficient of the radiance field [S1, unofficial].

3. **Reduce the Solid Angle Integration:** Substitute the phase function expansion into the scattering integral [S1, unofficial]. The integral over the incoming direction $\hat{\mathbf{n}}_0$ and outgoing direction $\hat{\mathbf{n}}'$ simplifies due to the orthogonality of spherical harmonics [S1, unofficial]:
   $$\int d\Omega_0 Y_{jm}^*(\hat{\mathbf{n}}_0) \int d\Omega' P(\hat{\mathbf{n}}_0, \hat{\mathbf{n}}') L_{blur}(s, \mathbf{x} - \hat{\mathbf{n}} s, \hat{\mathbf{n}}') = P_{jm} L_{blur}^{jm}(s, \mathbf{x}, \hat{\mathbf{n}}) \quad (86)$$
   This step effectively decouples the angular scattering properties (encoded in $P_{jm}$) from the spatial radiance distribution (encoded in $L_{blur}^{jm}$) [S1, unofficial].

**Parameters:**
- Maximum spherical harmonic degree $J_{max}$: Determines the resolution of the angular approximation. Not given in the sources.
- Normalization of $Y_{jm}$: Standard orthonormal normalization is assumed [G].

**Edge Cases and Pitfalls:**
- Truncation error, complex arithmetic handling, and boundary conditions: Not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def project_blurred_radiance(L_blur, ray_origin, ray_dir, s, max_degree, integrate_sphere):
    """Compute L_blur^{jm}(s, x, n) = integral Y_jm^*(n') L_blur(s, x - n*s, n') dOmega'."""
    L_blur_jm = {}
    offset_pos = ray_origin - ray_dir * s
    for j in range(max_degree + 1):
        for m in range(-j, j + 1):
            # Integrate over incoming directions n'
            # Quadrature implementation details not given in sources [G].
            val = integrate_sphere(lambda n_prime: Y_conj(j, m, n_prime) * L_blur(offset_pos, n_prime))
            L_blur_jm[(j, m)] = val
    return L_blur_jm

def reduce_scattering_integral(P_jm, L_blur_jm, max_degree):
    """Compute the reduced integral: sum_{j,m} P_jm * L_blur_jm."""
    total = 0.0
    for j in range(max_degree + 1):
        for m in range(-j, j + 1):
            total += P_jm[(j, m)] * L_blur_jm[(j, m)]
    return total
```
*Note: `integrate_sphere` performs numerical quadrature over the unit sphere [G]. `Y_conj` evaluates the complex conjugate of the spherical harmonic basis function $Y_{jm}^*(\hat{\mathbf{n}})$ [G].*
## Subtopics

### [Multiple Scattering Approximation ($L_{2+}$)](24379-multiple-scattering-approximation-l-2.md)
The $L_{2+}$ approximation computes radiance contributions from multiple scattering events (second order and higher) in participating media by leveraging a spherical harmonic expansion of the phase function. It solves the problem of efficiently estimating the "blurred" radiance field that results from light scattering many times, which is computationally prohibitive to trace directly [G]. Unlike single scattering, which is computed via direct integration along the ray, $L_{2+}$ decouples the angular dependence (handled by SH coefficients $P_{jm}$ and basis functions $Y_{jm}$) from the spatial attenuation (handled by optical depth integrals), allowing for a compact integral formulation. It builds on [Spherical Harmonics Expansion of Phase Function](24373-spherical-harmonics-expansion-of-phase-function.md).

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Not given in the sources.
- **Limitations:** Not given in the sources.
- **When to Use:** Not given in the sources.
- **When Not to Use:** Not given in the sources.
## Background
The use of spherical harmonics for expanding phase functions in radiative transfer and volume rendering has a long history [G]. The specific formulation presented here, including the reduction of solid angle integrations to coefficients $P_{jm}$ and $L_{blur}^{jm}$, is detailed in [S1, unofficial]. This approach is part of a broader family of methods that use harmonic expansions to simplify the radiative transfer equation [G].
## Sources
[S1] Concepts for Volume Rendering, https://jtessen.people.clemson.edu/reports/papers_files/volumerendering.pdf, fetched 2026-10-29 (unofficial)

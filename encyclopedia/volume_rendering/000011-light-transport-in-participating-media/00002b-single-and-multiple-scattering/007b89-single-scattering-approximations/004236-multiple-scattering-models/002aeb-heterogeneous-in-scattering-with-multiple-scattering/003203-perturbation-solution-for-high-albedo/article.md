# Perturbation Solution for High Albedo

Also called: Perturbation expansion, Series of forced conservative scattering equations

## Overview
This method computes radiance in participating media with high single-scattering albedo by expanding the solution into a series of forced conservative scattering equations [S1, S2, unofficial]. It addresses shadowing artifacts and indirect illumination in highly scattering media like clouds [S1, unofficial]. It differs from [Correction Texture for Surface Albedo](9421-correction-texture-for-surface-albedo.md) by handling volumetric multiple scattering rather than surface reflections, and from [Multiple Scattering via Volume Trace Depth](10698-multiple-scattering-via-volume-trace-depth.md) by using an analytical series expansion rather than stochastic depth tracing [S1, S2, unofficial].

## How it works
**Inputs:**
- Single-scattering albedo $\beta$ (where $\beta = 1$ denotes perfect/conservative scattering; the source notes contain a typo stating $\beta=0$ for perfect scattering, which contradicts the conservative condition $\omega_0 \to 1$ and the $\beta < 1$ expansion range) [S1, S2, unofficial].
- Source term $q(\mathbf{x})$ [S2, unofficial].
- Phase function $p(\mathbf{x}, \mathbf{n}', \mathbf{n})$ [S2, unofficial].
- Extinction coefficient $\chi(\mathbf{x})$ [S2, unofficial].

**Outputs:**
- Specific intensity $I(\mathbf{x}, \mathbf{n})$ [S2, unofficial].

**Data Structures:**
- Coefficients $I_k$ (or $Z_k$) representing the $k$-th order scattering contribution [S1, S2, unofficial].
- Spherical harmonic coefficients $I^{lm}(\mathbf{x})$ for the angular expansion [S2, unofficial].

**Steps:**
1. **Define Transport Operators:** Write the radiative transfer equation in operator notation [S2, unofficial]:
   $$ \hat{L}I + (1 - \beta) \hat{M}I = 0 $$
   where $\hat{L}I = \chi^{-1} \mathbf{n} \cdot \nabla I + I - q/\chi$ and $\hat{M}I = \frac{1}{4\pi} \int p(\mathbf{x}, \mathbf{n}', \mathbf{n}) I(\mathbf{x}, \mathbf{n}') d\Omega'$ [S2, unofficial].

2. **Series Expansion:** Expand the intensity as a power series in $\beta$:
   $$ I = \sum_{k=0}^{\infty} \beta^k I_k $$
   Substituting into the transport equation and equating powers of $\beta$ yields [S2, unofficial]:
   $$ \hat{L}I_0 + \hat{M}I_0 = 0 $$
   $$ \hat{L}I_k + \hat{M}I_k = \hat{M}I_{k-1} \quad \text{for } k \ge 1 $$
   (Note: [S1, unofficial] uses notation $Z = \sum \beta^k Z_k$ and derives $\hat{L}I_k + \hat{M}I_k = -\hat{M}I_{k-1}$, differing by a sign convention in the operator definition) [S1, S2, unofficial].

3. **Solve Conservative Case ($I_0$):** For perfect scattering, expand $I_0$ in spherical harmonics [S2, unofficial]:
   $$ I_0(\mathbf{x}, \mathbf{n}) = \sum_{l=0}^{\infty} \sum_{m=-l}^{l} I^{lm}(\mathbf{x}) Y_{lm}(\theta, \phi) $$
   Truncate the series at $l=1$ (p-wave) for computer graphics applications [S2, unofficial]. Substitute into the $k=0$ equation to obtain coupled first-order differential equations for $I^{lm}(\mathbf{x})$ [S2, unofficial]:
   $$ \sum_{l,m} \chi^{-1} \nabla I^{lm}(\mathbf{x}) \cdot \langle Y_{l'm'} | \mathbf{n} | Y_{lm} \rangle - I^{lm}(\mathbf{x}) \delta_{ll'} \delta_{mm'} + \chi^{-1} q + I^{lm}(\mathbf{x}) \langle Y_{l'm'} | p | Y_{lm} \rangle = 0 $$
   where $\langle X | O | Y \rangle = \int X^* O Y \, d\Omega$ [S2, unofficial]. Solve this system to find $I_0$ [S2, unofficial].

4. **Compute Corrections ($I_k$):** Use the previously computed $I_{k-1}$ as the source term for the equation for $I_k$ [S2, unofficial]. Iterate for $k = 1, 2, \dots$ up to a chosen truncation order [G].

5. **Reconstruct Intensity:** Sum the contributions:
   $$ I = \sum_{k=0}^{\infty} \beta^k I_k $$
   (Note: [S1, unofficial] uses notation $Z = \sum \beta^k Z_k$) [S1, unofficial].

**Parameters:**
- Truncation order $k$: Determined by required accuracy and $\beta$ [G].
- Spherical harmonic truncation $l$: Typically $l=1$ (p-wave) [S2, unofficial].

**Edge Cases:**
- The Neumann series expansion requires the spectral radius of $\hat{M}$ to be less than 1 [S2, unofficial]. If $\beta$ deviates significantly from 1, convergence may be slow [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def perturbation_high_albedo(beta, q, chi, phase_func, max_order):
    # Step 1 & 3: Solve conservative case I_0 via spherical harmonics
    # [G] Standard linear solver for coupled ODEs on a grid
    I = solve_conservative_system(q, chi, phase_func, l_max=1)
    
    # Step 2 & 4: Iterate for higher scattering orders
    for k in range(1, max_order + 1):
        # Compute M_hat * I_{k-1}
        source = compute_scattering_integral(I, chi, phase_func)
        # Solve L_hat * I_k = M_hat * I_{k-1}
        I_k = solve_forced_conservative(source, chi)
        I += (beta ** k) * I_k
        
    return I

def compute_scattering_integral(I, chi, phase_func):
    # [G] Numerical quadrature over solid angle for M_hat I
    result = 0.0
    for direction in solid_angle_samples:
        result += phase_func(direction) * I(direction)
    return result / (4.0 * pi)

def solve_conservative_system(q, chi, phase_func, l_max):
    # [G] Assembles and solves the coupled differential equations for I^{lm}
    pass

def solve_forced_conservative(source, chi):
    # [G] Solves L_hat I_k = source using standard radiative transfer solvers
    pass
```

## Subtopics

### High-Albedo Approximation
This variant specifically targets the "abnormally dark" shadowing artifacts seen in standard ray tracing for clouds with high albedo [S1, unofficial]. It treats the medium as nearly conservative, solving the $I_0$ case exactly via spherical harmonics and perturbing from there [S1, S2, unofficial]. Choose this when modeling thick, highly scattering volumes like clouds where single-scattering approximations fail to show subsurface illumination [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Depends on the number of scattering orders computed and the cost of solving the coupled differential equations for $I^{lm}$ [S1, S2, unofficial].
- **Memory Complexity:** Requires storage for spherical harmonic coefficients $I^{lm}$ and intermediate scattering terms [S2, unofficial].
- **Strengths:** Accurately models multiple scattering and shadowing in high-albedo media where other methods fail [S1, unofficial].
- **Limitations:** Complex to implement due to spherical harmonic expansions and coupled differential equations [S2, unofficial].

## Background
Originated from the need to accurately render clouds, which are scattering media with very high albedo [S1, unofficial]. Blinn (1982) suggested treating multiple scattering in this context [S1, unofficial]. The method is detailed in Shirley and Tuchman's work on volume rendering algorithms and further analyzed in mathematical models of volume rendering [S1, S2, unofficial].

## Sources
[S1] Ray Tracing for Volume Densities, https://www.scribd.com/document/746685923/ray-tracking-volume-densities, fetched 2026-10-25 (unofficial)
[S2] Volume Rendering Mathematical Models and Algorithmic Aspects, https://core.ac.uk/works/16970577, fetched 2026-10-29 (unofficial)

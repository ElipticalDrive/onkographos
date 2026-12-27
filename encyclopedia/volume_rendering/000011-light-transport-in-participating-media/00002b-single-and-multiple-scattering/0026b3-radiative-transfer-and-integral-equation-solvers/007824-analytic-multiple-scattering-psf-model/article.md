# Analytic Multiple Scattering PSF Model

Also called: 3D Scattering Point Spread Function (PSF), Analytic Multiple Scattering Model for Point Sources, RTE-based PSF model, Spherical RTE solution, Spherical Radiative Transfer Model

## Overview
The Analytic Multiple Scattering PSF Model computes the light field (radiance at any spatial location and direction) resulting from an isotropic point source immersed in a homogeneous, infinite scattering medium [S1, unofficial]. It solves the Radiative Transfer Equation (RTE) for spherically symmetric media to provide an instantaneous, closed-form solution for multiple scattering effects, avoiding the high computational cost of Monte Carlo simulations and the inaccuracies of diffusion approximations in dense or anisotropic media [S1, unofficial]. Unlike diffusion models which assume plane-parallel geometry and linear angular dependence, this model captures concave angular distributions and higher-order scattering terms, achieving less than 3% error against physical experiments and Monte Carlo ground truth [S1, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
*   $T$: Optical thickness of the medium [S1, unofficial].
*   $q$: Henyey-Greenstein phase function parameter (anisotropy) [S1, unofficial].
*   $W_0$: Single scattering albedo [S1, unofficial].
*   $I_0$: Radiant intensity of the isotropic point source [S1, unofficial].

**Output:**
*   $I(T, \mu)$: The 3D Scattering Point Spread Function, representing the angular distribution of intensities for a given optical thickness $T$ and cosine of the angle $\mu = \cos \theta$ from the radial direction [S1, unofficial].

### Data Structures
The model outputs a scalar value $I(T, \mu)$ for any query $(T, \mu)$ [S1, unofficial]. Internally, it requires:
*   Series coefficients $c_m$: Set to $1$ for all $m$ [S1, unofficial].
*   Legendre polynomials $L_m(\mu)$: Standard orthogonal polynomials [G].
*   Phase function coefficients $g_m(T, q)$: Derived from $q$ and $m$ [S1, unofficial].

### Number of Terms
The number of terms $m$ in the series expansion depends on $T$ and $q$ to achieve a desired precision (e.g., <0.1% deviation from a 500-term reference) [S1, unofficial]:
*   For $T > 2$ and small $q$: $m < 10$ is sufficient [S1, unofficial].
*   For $T \approx 1.02$ and high anisotropy ($q$ close to 1): $m \approx 200$ may be required [S1, unofficial].
*   Convergence is slower for large $q$ (close to 1) and faster for smaller $q$ [S1, unofficial].

### Formulas
The derivation begins with the spherical Radiative Transfer Equation (RTE) [S1, unofficial]:

$$
\mu \frac{\partial I}{\partial T} + \frac{1 - \mu^2}{T} \frac{\partial I}{\partial \mu} = -I(T, \mu) + \frac{1}{4\pi} \int_0^{2\pi} \int_{-1}^{+1} P(\cos \alpha) I(T, \mu') d\mu' d\phi' \quad (1)
$$

Where the scattering angle $\alpha$ is defined by:

$$
\cos \alpha = \mu \mu' + \sqrt{(1 - \mu^2)(1 - \mu'^2)} \cos(\phi - \phi') \quad (2)
$$

To solve this, the partial derivative $\frac{\partial I}{\partial \mu}$ is eliminated by integrating the RTE with respect to $\mu$ over the range $[-1, +1]$ using exact integrals rather than linear summations [S1, unofficial].

The resulting solution for the PSF is expressed as a Legendre polynomial series:

$$
I(T, \mu) = I_0 \sum_{m=0}^{\infty} c_m g_m(T, q) L_m(\mu)
$$

Where:
*   $L_m(\mu)$ is the Legendre polynomial of degree $m$ [G].
*   $c_m = 1$ for all $m$ [S1, unofficial].
*   $g_m(T, q)$ are coefficients that decay rapidly for large $T$ or small $q$ [S1, unofficial].
*   $I_0$ is the source intensity [S1, unofficial].

The initial condition requires that the radiant intensity $I_0$ be the same for all angles at the source, which necessitates $k_m = I_0$ for all particular solutions, leading to the choice $c_m = 1$ [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def legendre_polynomial(m, mu):
    """
    Computes the Legendre polynomial L_m(mu) using the standard recurrence relation.
    L_0(x) = 1
    L_1(x) = x
    (m+1)L_{m+1}(x) = (2m+1)x L_m(x) - m L_{m-1}(x)
    """
    if m == 0:
        return 1.0
    if m == 1:
        return mu
    
    l_prev2 = 1.0  # L_0
    l_prev1 = mu   # L_1
    l_curr = 0.0
    
    for i in range(2, m + 1):
        l_curr = ((2 * i - 1) * mu * l_prev1 - (i - 1) * l_prev2) / i
        l_prev2 = l_prev1
        l_prev1 = l_curr
        
    return l_curr

def compute_psf(T, mu, q, num_terms):
    """
    Computes the Analytic Multiple Scattering PSF I(T, mu).
    
    Parameters:
    T (float): Optical thickness.
    mu (float): Cosine of the angle from the radial direction.
    q (float): Henyey-Greenstein anisotropy parameter.
    num_terms (int): Number of terms in the series expansion.
    
    Returns:
    float: Radiance I(T, mu).
    """
    # Initial condition: Isotropic point source intensity I_0.
    # The result is scaled by I_0. We return the normalized PSF shape (I_0 = 1).
    I_0 = 1.0
    
    total_intensity = 0.0
    
    for m in range(num_terms):
        # Compute Legendre polynomial L_m(mu)
        L_m = legendre_polynomial(m, mu)
        
        # Compute coefficient g_m(T, q)
        # The exact analytical formula for g_m(T, q) is derived in Section 2.1 of the source.
        # The source does not provide the closed-form expression in the available snippets.
        # Implementation requires the specific analytic derivation from the full paper.
        g_m = 0.0  # Source does not give the formula.
        
        # Summation term
        # c_m = 1 for all m
        total_intensity += g_m * L_m
        
    return I_0 * total_intensity

def determine_num_terms(T, q, target_error=0.001):
    """
    Determines the number of terms m required for the series expansion.
    
    Parameters:
    T (float): Optical thickness.
    q (float): Anisotropy parameter.
    target_error (float): Desired maximum deviation (e.g., 0.001 for 0.1%).
    
    Returns:
    int: Number of terms.
    """
    # Heuristic based on source notes:
    # For T > 2 and small q, m < 10 is sufficient.
    # For T approx 1.02 and high anisotropy, m approx 200.
    
    if T > 2 and q < 0.5:
        return 10
    elif T < 1.5 and q > 0.8:
        return 200
    else:
        # Intermediate case: interpolate or use a safe default
        # The source says g_m decreases rapidly for large T or small q.
        # We can start with a moderate number and check convergence if g_m is computable.
        # Since g_m is not computable here, we use a safe upper bound for dense/anisotropic media.
        return 50
```

### Edge Cases and Pitfalls
*   **Pure Scattering Media ($W_0 = 1$):** Monte Carlo simulations do not converge for infinite pure scattering media, but the analytic model remains valid and instantaneous [S1, unofficial].
*   **High Anisotropy ($q \approx 1$):** The series converges slowly, requiring a large number of terms ($m \approx 200$) for accuracy [S1, unofficial].
*   **Small Optical Thickness:** For $T \approx 1.02$, high accuracy requires many terms [S1, unofficial].
*   **Boundary Conditions:** The model is derived for an *infinite* homogeneous medium; extensions for complex source shapes are discussed in Section 7 of the source [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(m)$, where $m$ is the number of terms in the series expansion [S1, unofficial].
*   **Memory Complexity:** $O(1)$, as it computes the value on the fly without storing large grids or photon maps [G].
*   **Measured Performance:** The analytic model computes the PSF in real-time, whereas Monte Carlo simulations (e.g., Dali renderer) took 8 hours on a 32-machine Pentium III PC cluster (256MB RAM each) with 250,000 photon samples and 150 bounces to achieve comparable accuracy [S1, unofficial].
*   **Accuracy:** The model fits observed physical experiments (milk in a Lucite sphere) to within 3% error. In contrast, the diffusion approximation ($a + b\mu$) yields 20-50% error because it fails to capture concave angular distributions [S1, unofficial].
*   **Strengths:** Instantaneous computation; accurate for multiple scattering in dense media; handles anisotropy; no stochastic noise [G].
*   **Limitations:** Derived for spherically symmetric media and isotropic point sources; convergence speed of the series depends on $q$ and $T$ [S1, unofficial].
*   **When to Use:** When real-time or offline rendering of multiple scattering in dense, homogeneous participating media is required, and the source can be approximated as a point source [G].
*   **When Not to Use:** For bounded media with complex boundaries, non-homogeneous media, or when the source geometry is highly complex and cannot be decomposed into point sources efficiently [G].

## Background
The model is based on the physics-based theory of radiative transfer, citing Chandrasekhar (1960) and Ishimaru (1978) [S1, unofficial]. The derivation solves the spherical Radiative Transfer Equation (RTE) for a homogeneous infinite medium with an isotropic point source [S1, unofficial]. It was validated against Monte Carlo simulations (Dali renderer) and physical experiments using milk in a Lucite sphere [S1, unofficial]. The model highlights the limitations of the diffusion approximation (derived for plane-parallel media) in capturing the full angular distribution of multiple scattering [S1, unofficial].

## Sources
[S1] Analytic Rendering of Multiple Scattering in Participating ..., https://www.cs.cmu.edu/~ILIM/publications/PDFs/NRN-TR04.pdf, fetched 2026-10-29 (unofficial)

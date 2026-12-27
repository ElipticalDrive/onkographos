# Microflake Model

Also called: Jakob et al. model, Physically-based microflake model, Standard Microflake Model, anisotropic microflake model

## Overview
The Microflake Model is a physically-based participating medium model that represents a material as a homogeneous cloud of microscopic, two-sided specularly reflecting flakes [S1, S2]. It solves the problem of rendering anisotropic scattering in materials like fur, fabrics, and wood by deriving direction-dependent attenuation coefficients and phase functions from a statistical Normal Distribution Function (NDF) of flake orientations [S1, S2]. Unlike heuristic anisotropic models (e.g., Kajiya-Kay) that may violate energy conservation or reciprocity, the Microflake Model satisfies Helmholtz reciprocity by construction and remains energy-conserving [S2]. It builds on [Single Scattering Approximations](5340-single-scattering-approximations.md) by providing a rigorous microscopic basis for the anisotropic Radiative Transfer Equation (RTE) [S1, S2].

## How it works
**Inputs:**
*   $\rho$: Density, total area of microflake surface per unit volume ($m^{-1}$) [S1].
*   $D(\omega_m)$: Microflake Normal Distribution Function (NDF), unit $st^{-1}$, describing the statistical orientation of flakes [S1]. Must satisfy $D(\omega) = D(-\omega)$ for two-sided flakes [S1].
*   $\alpha(\lambda)$: Wavelength-dependent albedo of the microflakes, unitless [S1].
*   $\omega$: Incoming light direction.
*   $\omega'$: Outgoing light direction.

**Outputs:**
*   $\sigma_t(\omega)$: Attenuation coefficient ($m^{-1}$) [S1].
*   $\sigma_s(\omega)$: Scattering coefficient ($m^{-1}$) [S1].
*   $f(\omega \rightarrow \omega')$: Phase function ($st^{-1}$) [S1].

**Data Structures:**
*   `NDF`: A function or data structure evaluating $D(\omega_m)$ for any direction $\omega_m$ [S1].
*   `Albedo`: A function or scalar $\alpha(\lambda)$ [S1].

**Definitions:**
*   $\langle a \cdot b \rangle$: Clamped dot product, $\max(0, a \cdot b)$ [S1].
*   $h(\omega_i, \omega_o)$: Half-vector, defined as $(\omega_i + \omega_o) / \|\omega_i + \omega_o\|$ [S2]. In the phase function derivation, the incoming direction is treated as $-\omega'$ due to convention, so the half-vector is computed between $\omega$ and $-\omega'$ [S2].

**Steps:**

1.  **Compute Attenuation Coefficient:**
    Integrate the projected area of the flakes over all orientations:
    $$ \sigma_t(\omega) = \rho \int_{S^2} D(\omega_m) \langle \omega \cdot \omega_m \rangle d\omega_m $$
    where $\omega_m$ is the microflake normal [S1].

2.  **Compute Scattering Coefficient:**
    Scale the attenuation coefficient by the albedo:
    $$ \sigma_s(\omega) = \alpha(\lambda) \sigma_t(\omega) $$
    This assumes the albedo is not view-dependent [S1].

3.  **Compute Phase Function:**
    For specular microflakes, the phase function is derived using the half-vector $\omega_h = \frac{\omega + \omega'}{\|\omega + \omega'\|}$:
    $$ f(\omega \rightarrow \omega') = \frac{\rho \alpha(\lambda) D(\omega_h)}{4 \sigma_s(\omega)} $$
    [S1].
    
    *Derivation Note:* This formula arises from aggregating the delta-function phase functions of individual two-sided flakes [S2]. The term $4|\omega \cdot m|$ in the denominator of the individual flake phase function (required to convert from solid angle measure of outgoing light to solid angle measure of particle orientation) integrates out to the $4\sigma_s(\omega)$ term in the aggregated form [S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def microflake_model(rho, ndf_func, albedo, omega_in, omega_out):
    """
    Computes the Microflake Model coefficients and phase function.
    
    Args:
        rho (float): Density (surface area per unit volume).
        ndf_func (callable): Function D(omega_m) returning the NDF value.
        albedo (float): Albedo alpha(lambda).
        omega_in (vec3): Incoming light direction.
        omega_out (vec3): Outgoing light direction.
        
    Returns:
        sigma_t (float): Attenuation coefficient.
        sigma_s (float): Scattering coefficient.
        phase (float): Phase function value.
    """
    
    # Step 1: Compute Attenuation Coefficient sigma_t
    # Sources do not give a general closed-form for sigma_t; numerical integration over the sphere is required for arbitrary D(m).
    # For a uniform distribution D(m) = 1/(4pi), sigma_t = rho / 2.
    sigma_t = rho / 2.0
    
    # Step 2: Compute Scattering Coefficient sigma_s
    sigma_s = albedo * sigma_t
    
    # Step 3: Compute Phase Function
    # Calculate half-vector
    half_vec = (omega_in[0] + omega_out[0], omega_in[1] + omega_out[1], omega_in[2] + omega_out[2])
    half_len = math.sqrt(dot(half_vec, half_vec))
    
    if half_len < 1e-6:
        # Degenerate case: omega_in == -omega_out
        # Phase function is undefined or requires limit analysis.
        # In practice, handle as zero or specific backscatter case.
        phase = 0.0
    else:
        omega_h = (half_vec[0]/half_len, half_vec[1]/half_len, half_vec[2]/half_len)
        
        # Phase function formula: f = (rho * alpha * D(omega_h)) / (4 * sigma_s)
        d_omega_h = ndf_func(omega_h)
        
        if sigma_s < 1e-6:
            phase = 0.0
        else:
            phase = (rho * albedo * d_omega_h) / (4.0 * sigma_s)
            
    return sigma_t, sigma_s, phase
```

**Edge Cases and Pitfalls:**
*   **Reciprocity:** The model satisfies Helmholtz reciprocity ($\sigma_s(\omega)f(\omega \rightarrow \omega') = \sigma_s(\omega')f(\omega' \rightarrow \omega)$) by construction [S1]. Arbitrary phase functions in anisotropic media often break this, but the microflake derivation ensures it [S1].
*   **Albedo > 1:** For non-absorbing media ($\sigma_s/\sigma_t = 1$) with strong forward scattering, the required albedo function $\alpha$ may exceed 1 in some directions to match a target phase function [S2]. While the physical interpretation is lost, the framework remains internally consistent [S2].
*   **Uniform Distribution:** If $D(m) = 1/4\pi$, the model reduces to traditional anisotropic scattering where $\sigma_s$ is constant [S2]. The phase function becomes $f_p(\cos \theta) = \frac{a\rho}{8\pi\sigma_s} \alpha(\cos(\theta/2))$ [S2].

## Subtopics

### [Microscopic Self-Shadowing Microflake Model](4746-microscopic-self-shadowing-microflake-model.md)
Extends the standard model by introducing correlations of microflake positions at a microscopic scale, accounting for self-shadowing and masking effects via a shadowing function $A(\omega)$.

### [Gaussian Fiber Distribution](6661-gaussian-fiber-distribution.md)
A specific NDF used within the Microflake Model to define statistical orientations for anisotropic media like fibers, offering efficient implementation compared to Power of Sine/Cosine distributions.

### [Anisotropic Radiative Transfer with SGGX Phase Functions](16529-anisotropic-radiative-transfer-with-sggx-phase-functions.md)
Extends the RTE to model structured micro-geometries using the SGGX representation for $D(m)$, enabling fast evaluation and linear interpolation of phase functions.

## Operating characteristics
*   **Complexity:** The evaluation of the phase function is $O(1)$ given the NDF evaluation and the pre-computed $\sigma_t(\omega)$ [S1, S2]. However, computing $\sigma_t(\omega)$ requires integrating the NDF over the sphere, which can be expensive if done per-ray without precomputation or closed-form solutions [S1, S2].
*   **Performance:** The model is physically based and energy-conserving, making it suitable for accurate offline rendering and multiple scattering simulations where heuristic models fail [S2].
*   **Strengths:** Satisfies reciprocity and energy conservation, unlike the Kajiya-Kay model [S2]. Can model a wide range of anisotropic effects by choosing different $D(m)$ [S2].
*   **Limitations:** Requires the NDF to be known or estimated [S1]. The assumption of uncorrelated flakes (in the standard model) may not hold for dense media, necessitating extensions like the Microscopic Self-Shadowing model [S1].
*   **When to use:** Rendering materials with directional scattering properties such as fur, fabrics, and wood where physical accuracy and energy conservation are important [S2].

## Background
The Microflake Model was introduced by Jakob et al. in 2010 [S1, S2]. It was developed as a physically-based alternative to heuristic reflectance models for materials with directional scattering properties, such as the Kajiya-Kay fiber model [S2]. The model draws parallels to microfacet surface models, aggregating flakes statistically to capture optical behavior [S2]. It has been used to reproduce shifting reflection patterns in wood and other anisotropic materials, and to account for multiple scattering in these media [S2].

## Sources
[S1] A new microflake model with microscopic self-shadowing for accurate volume downsampling, https://doi.org/10.1111/cgf.13346, fetched 2026-10-26
[S2] PDF A radiative transfer framework for rendering materials with anisotropic ..., https://www.cs.cornell.edu/~kb/publications/SIG10AnisoTR.pdf, fetched 2026-10-29

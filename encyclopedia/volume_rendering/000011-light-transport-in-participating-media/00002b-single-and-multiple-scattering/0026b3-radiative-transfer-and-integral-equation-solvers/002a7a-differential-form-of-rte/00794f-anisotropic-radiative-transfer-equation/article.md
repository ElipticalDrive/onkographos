# Anisotropic Radiative Transfer Equation

Also called: Derivation of Anisotropic RTE from Particle Properties, anisotropic RTE, generalized RTE for anisotropic media

## Overview
The Anisotropic Radiative Transfer Equation (RTE) describes radiance transport in participating media where interaction coefficients and scattering depend on direction, generalizing the isotropic RTE by allowing the phase function to depend on two independent directions and the attenuation/scattering coefficients to depend on the incoming direction [S1]. Unlike the isotropic RTE where the phase function depends only on the angle between directions, the anisotropic RTE requires the phase function to be a function of two independent directions, and the coefficients to vary with direction, enabling the modeling of media composed of aligned non-spherical particles such as fibers, flakes, or needles [S1].

## How it works
The method derives the macroscopic anisotropic RTE from the microscopic properties of individual non-spherical particles and their orientation distribution within a volume [S1].

**Inputs and Outputs**
*   **Inputs:**
    *   Particle density $\rho$ ($1/m^3$) [S1].
    *   Orientation distribution $D(m)$ ($1/sr$), a probability density on the sphere for particle axis direction $m$ [S1].
    *   Single-particle properties for orientation $m$:
        *   Projected area $\sigma(m, \omega)$ ($m^2$): Area of particle projection onto plane perpendicular to $\omega$ [S1].
        *   Albedo $\alpha(m, \omega)$: Probability of scattering vs absorption, range $[0, 1]$ [S1].
        *   Phase function $p(m, \omega \rightarrow \omega')$: Probability density of scattering from $\omega$ to $\omega'$ for a single particle [S1].
    *   Incident radiance field $L(\omega)$ ($W/m^2/sr$) [S1].
    *   Source term $Q(\omega)$ ($W/m^3/sr$) [S1].
*   **Outputs:**
    *   Anisotropic volume attenuation coefficient $\sigma_t(\omega)$ ($1/m$) [S1].
    *   Anisotropic volume scattering coefficient $\sigma_s(\omega)$ ($1/m$) [S1].
    *   Normalized phase function $f_p(\omega' \rightarrow \omega)$ (dimensionless) [S1].
    *   The radiance derivative $(\omega \cdot \nabla)L(\omega)$ [S1].

**Data Structures**
No specific binary data structures are defined in the source; the method relies on continuous mathematical functions over the sphere $S^2$ [S1].

**Step-by-Step Derivation**

1.  **Characterize a single isolated particle:**
    Define three functions for a non-spherical particle:
    *   $\sigma(\omega)$: Projected area onto $\omega^\perp$.
    *   $\alpha(\omega)$: Albedo when illuminated from $\omega$.
    *   $p(\omega \rightarrow \omega')$: Single-particle phase function (PDF in outgoing direction $\omega'$) [S1].

2.  **Calculate scattered intensity from a single particle:**
    For a radiance distribution $L(\omega)$, the scattered intensity $I_{\text{single}}(\omega)$ is:
    $$ I_{\text{single}}(\omega) = \int_{S^2} p(\omega' \rightarrow \omega) \alpha(\omega') \sigma(\omega') L(\omega') d\omega' \quad (3) $$
    For non-spherical particles, $p(\omega \rightarrow \omega') \neq p(\omega' \rightarrow \omega)$ [S1]. The reciprocity relation is:
    $$ p(\omega \rightarrow \omega')\alpha(\omega)\sigma(\omega) = p(\omega' \rightarrow \omega)\alpha(\omega')\sigma(\omega') \quad (4) $$
    [S1]

3.  **Characterize the volume:**
    Assume particles are rotationally symmetric about an axis and identical [S1]. Characterize the volume by:
    *   $\rho$: Particle density per unit volume [S1].
    *   $D(m)$: Probability density of particle orientations $m$ [S1].
    *   Orientation-dependent properties: $\sigma(m, \omega)$, $\alpha(m, \omega)$, $p(m, \omega \rightarrow \omega')$ [S1].

4.  **Derive attenuation change:**
    Consider a cylindrical beam of cross-sectional area $A$ along direction $\omega$ [S1]. For an infinitesimal segment $ds$ and orientation solid angle $dm$, the number of particles is $n = A ds \rho D(m) dm$ [S1]. These particles remove power from the beam [S1]. The rate of change of attenuated intensity per unit orientation solid angle is:
    $$ \frac{d^2 I_{\text{atten}}(m, \omega)}{ds dm} = A \rho \sigma(m, \omega) D(m) L(\omega) $$
    [S1]

5.  **Derive inscattering change:**
    The rate of change of inscattered intensity per unit orientation solid angle is:
    $$ \frac{d^2 I_{\text{inscat}}(\omega, m)}{ds dm} = A \rho I_{\text{single}}(m, \omega) D(m) $$
    [S1]

6.  **Integrate over all orientations:**
    Integrate over $m$ to get total changes in intensity per unit length:
    $$ \frac{dI_{\text{atten}}(\omega)}{ds} = A \left[ \rho \int_{S^2} \sigma(m, \omega) D(m) dm \right] L(\omega) $$
    $$ \frac{dI_{\text{inscat}}(\omega)}{ds} = A \left[ \rho \int_{S^2} I_{\text{single}}(m, \omega) D(m) dm \right] $$
    [S1]

7.  **Relate to radiance derivative:**
    In the limit of small $A$, the directional derivative of radiance is:
    $$ (\omega \cdot \nabla) L(\omega) = -\frac{dI_{\text{atten}}(\omega)}{A ds} + \frac{dI_{\text{inscat}}(\omega)}{A ds} $$
    [S1]

8.  **Define macroscopic coefficients:**
    Substitute the intensity changes into the radiance derivative equation to obtain the intermediate form:
    $$ (\omega \cdot \nabla) L(\omega) + \sigma_t(\omega) L(\omega) = \int_{S^2} f_a(\omega' \leftrightarrow \omega) L(\omega') d\omega' \quad (5) $$
    Where:
    *   Anisotropic volume attenuation coefficient:
        $$ \sigma_t(\omega) = \rho \int_{S^2} \sigma(m, \omega) D(m) dm \quad (6) $$
    *   Inscattering weighting function:
        $$ f_a(\omega' \leftrightarrow \omega) = \rho \int_{S^2} p(m, \omega' \rightarrow \omega) \alpha(m, \omega') \sigma(m, \omega') D(m) dm \quad (7) $$
    [S1]

9.  **Define scattering coefficient and normalized phase function:**
    Define the anisotropic volume scattering coefficient $\sigma_s(\omega)$ by integrating $f_a$ over incident directions (using reciprocity):
    $$ \sigma_s(\omega) = \rho \int_{S^2} \alpha(m, \omega) \sigma(m, \omega) D(m) dm \quad (8) $$
    [S1]
    Define the normalized phase function $f_p$:
    $$ f_p(\omega' \rightarrow \omega) = \frac{f_a(\omega' \leftrightarrow \omega)}{\sigma_s(\omega)} = \frac{\rho}{\sigma_s(\omega)} \int_{S^2} p(m, \omega' \rightarrow \omega) \alpha(m, \omega') \sigma(m, \omega') D(m) dm \quad (9) $$
    [S1]
    This ensures $\int_{S^2} f_p(\omega' \rightarrow \omega) d\omega' = 1$ [S1].

10. **Final Anisotropic RTE:**
    Substitute $\sigma_s(\omega) f_p(\omega \rightarrow \omega')$ for $f_a$ in equation (5) and add the source term $Q(\omega)$:
    $$ (\omega \cdot \nabla)L(\omega) + \sigma_t(\omega)L(\omega) = \sigma_s(\omega) \int_{S^2} f_p(\omega' \rightarrow \omega) L(\omega') d\omega' + Q(\omega) \quad (2) $$
    [S1]
    The absorption coefficient is defined as $\sigma_a(\omega) = \sigma_t(\omega) - \sigma_s(\omega)$, which expands to:
    $$ \sigma_a(\omega) = \rho \int_{S^2} (1 - \alpha(m, \omega)) \sigma(m, \omega) D(m) dm $$
    [S1]

**Pseudocode**
The following Python-like pseudocode computes the macroscopic coefficients required to solve the Anisotropic RTE, given single-particle properties and orientation distribution [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sample_uniform_sphere(n):
    """Returns n direction vectors uniformly distributed on S^2."""
    samples = []
    for i in range(n):
        z = 1.0 - 2.0 * (i + 0.5) / n
        r = math.sqrt(1.0 - z * z)
        theta = 2.0 * math.pi * (i + 0.5) / n
        samples.append((r * math.cos(theta), r * math.sin(theta), z))
    return samples

def compute_anisotropic_rte_coefficients(
    particle_density, 
    orientation_pdf, 
    projected_area_func, 
    albedo_func, 
    single_particle_phase_func,
    directions
):
    """
    Computes sigma_t, sigma_s, and f_p for the Anisotropic RTE.
    """
    sigma_t = {}
    sigma_s = {}
    f_p = {}
    
    # Numerical integration over orientation space m (sphere S^2)
    n_orientations = 1024
    orientations = sample_uniform_sphere(n_orientations)
    dm = 4.0 * math.pi / n_orientations  # Uniform weight for quadrature
    
    for omega in directions:
        # 1. Compute sigma_t(omega)
        integral_sigma_t = 0.0
        for m in orientations:
            integral_sigma_t += projected_area_func(m, omega) * orientation_pdf(m) * dm
        sigma_t[omega] = particle_density * integral_sigma_t
        
        # 2. Compute sigma_s(omega)
        integral_sigma_s = 0.0
        for m in orientations:
            integral_sigma_s += albedo_func(m, omega) * projected_area_func(m, omega) * orientation_pdf(m) * dm
        sigma_s[omega] = particle_density * integral_sigma_s
        
        # 3. Compute f_p(omega' -> omega) for all omega'
        f_p[omega] = {}
        for omega_prime in directions:
            if sigma_s[omega] == 0:
                f_p[omega][omega_prime] = 0.0
                continue
                
            integral_fp = 0.0
            for m in orientations:
                integral_fp += single_particle_phase_func(m, omega_prime, omega) * \
                               albedo_func(m, omega_prime) * \
                               projected_area_func(m, omega_prime) * \
                               orientation_pdf(m) * dm
            
            f_p[omega][omega_prime] = (particle_density / sigma_s[omega]) * integral_fp
            
    return sigma_t, sigma_s, f_p

def solve_anisotropic_rte_step(
    current_radiance, 
    sigma_t, 
    sigma_s, 
    f_p, 
    source_term, 
    direction
):
    """
    Computes the directional derivative (omega . nabla) L(omega) for one direction.
    Matches: (omega . nabla)L = -sigma_t * L + sigma_s * integral(f_p * L) + Q
    """
    # Attenuation term
    attenuation = -sigma_t[direction] * current_radiance[direction]
    
    # Inscattering term
    inscattering = 0.0
    for omega_prime in current_radiance.keys():
        inscattering += sigma_s[direction] * f_p[direction][omega_prime] * current_radiance[omega_prime]
        
    # Source term
    source = source_term[direction]
    
    # Total derivative
    dL_ds = attenuation + inscattering + source
    
    return dL_ds
```

**Parameters**
*   $\rho$: Particle density per unit volume. Unit: $1/m^3$ [S1].
*   $D(m)$: Probability density function on the sphere describing the distribution of particle orientations $m$. Unit: $1/sr$ [S1].
*   $\sigma(m, \omega)$: Projected area of a particle with orientation $m$ onto the plane perpendicular to direction $\omega$. Unit: $m^2$ [S1].
*   $\alpha(m, \omega)$: Albedo of a particle with orientation $m$ when illuminated from direction $\omega$. Range: $[0, 1]$ [S1].
*   $p(m, \omega \rightarrow \omega')$: Phase function of a single particle with orientation $m$, representing the probability density of scattering from incoming direction $\omega$ to outgoing direction $\omega'$ [S1].

**Edge Cases and Pitfalls**
*   **Normalization vs. Symmetry:** In anisotropic media, the phase function $f_p$ cannot be both normalized as a probability distribution ($\int f_p(\omega' \rightarrow \omega) d\omega' = 1$) and symmetrical (reciprocal, $f_p(\omega' \rightarrow \omega) = f_p(\omega \rightarrow \omega')$) simultaneously [S1]. The standard formulation chooses to keep $f_p$ normalized for Monte Carlo convenience, sacrificing symmetry in $f_p$ itself [S1]. Physical reciprocity is preserved via the relationship $\sigma_s(\omega) f_p(\omega' \rightarrow \omega) = \sigma_s(\omega') f_p(\omega \rightarrow \omega')$ [S1].
*   **Reciprocity Implementation:** When implementing single-particle properties, ensure the reciprocity relation $p(\omega \rightarrow \omega')\alpha(\omega)\sigma(\omega) = p(\omega' \rightarrow \omega)\alpha(\omega')\sigma(\omega')$ holds, as this is required for the macroscopic coefficients to be physically consistent [S1].
*   **Degenerate Input:** If $\sigma_s(\omega) = 0$, the phase function $f_p$ is undefined [G]. This occurs if there is no scattering (pure absorption or no particles) [G]. Guard against division by zero [G].

## Operating characteristics
*   **Complexity:** The evaluation of the inscattering term requires integrating over all incident directions $\omega'$ and all particle orientations $m$ [S1]. This is computationally expensive, typically requiring numerical quadrature over the sphere for both $\omega'$ and $m$ [S1].
*   **Memory:** Requires storing or computing $\sigma_t(\omega)$, $\sigma_s(\omega)$, and $f_p(\omega' \rightarrow \omega)$ for the relevant directions [S1].
*   **Strengths:** Accurately models media with aligned anisotropic structures (fibers, flakes, hair) where direction-dependent scattering is significant [S1].
*   **Limitations:** More complex to implement and solve than the isotropic RTE [S1]. The phase function is not symmetric, complicating some Monte Carlo sampling strategies [S1].
*   **When to use:** When rendering materials with anisotropic microstructures such as brushed metals, fabrics, hair, or biological tissue with aligned fibers [S1].
*   **When not to use:** For isotropic media (clouds, fog, milk) where the isotropic RTE suffices [S1].

## Background
The Anisotropic RTE was derived in a 2010 paper presenting a radiative transfer framework for rendering materials with anisotropic scattering [S1]. The work generalizes the standard isotropic RTE to handle media composed of non-spherical particles, such as aligned needles or flakes [S1]. It builds on the differential form of the RTE [4803-differential-form-of-rte.md] and provides the foundation for subsequent methods like the Forward Scattering Dipole Model [10173-forward-scattering-dipole-model.md] and Micro-flake Diffusion Approximation [24199-micro-flake-diffusion-approximation.md] [G].

## Sources
[S1] A radiative transfer framework for rendering materials with anisotropic scattering, https://www.cs.cornell.edu/~kb/publications/SIG10AnisoTR.pdf, fetched 2026-10-29

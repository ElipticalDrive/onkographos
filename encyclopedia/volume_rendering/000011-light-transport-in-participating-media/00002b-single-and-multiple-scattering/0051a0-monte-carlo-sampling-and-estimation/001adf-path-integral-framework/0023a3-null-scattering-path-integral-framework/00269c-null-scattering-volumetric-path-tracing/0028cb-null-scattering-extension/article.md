# Null-Scattering Extension

Also called: Homogenized density sampling, Null-scattering formulation, Null-scattering integral equation of transfer, delta scattering

## Overview
The Null-Scattering Extension is a mathematical framework that reformulates the radiative transfer equation to enable unbiased sampling in heterogeneous participating media [S1, S2]. It solves the problem of evaluating transmittance and sampling interaction points in media with arbitrary, non-invertible density distributions by introducing a fictitious "null-scattering" term [S1, S2]. Unlike standard analog methods that require explicit transmittance evaluation or equiangular sampling, this extension transforms the integro-differential equation into a pure integral equation over a homogeneous majorant medium, allowing the use of algorithms like delta tracking [S1, S2].

## How it works
The method relies on homogenizing the medium's density to a constant majorant extinction coefficient, $\sigma_{maj}$ (or $\bar{\mu}_t$), by adding a null-scattering coefficient, $\sigma_n$ (or $\mu_n$) [S1, S2]. This fictitious matter scatters light forward with unchanged direction and intensity, preserving radiance equilibrium while enabling analytical sampling of the modified transmittance [S2].

### Inputs and Outputs
*   **Inputs**:
    *   Real extinction coefficient field $\sigma_t(\mathbf{x})$ or $\mu_t(\mathbf{x})$ [S1, S2].
    *   Real absorption coefficient field $\sigma_a(\mathbf{x})$ or $\mu_a(\mathbf{x})$ [S1, S2].
    *   Real scattering coefficient field $\sigma_s(\mathbf{x})$ or $\mu_s(\mathbf{x})$ [S1, S2].
    *   Emission field $L_e(\mathbf{x}, \omega)$ [S1, S2].
    *   Scattering phase function $\rho_m(\omega, \mathbf{x}, \omega')$ [S2].
    *   Majorant coefficient $\sigma_{maj}$ (constant) [S1].
*   **Outputs**:
    *   Modified source function $L_n$ or $L^{\bar{m}}$ [S1, S2].
    *   Unbiased estimates of radiance via sampling from the majorant transmittance [S1, S2].

### Data Structures
The method does not prescribe a specific memory layout but requires access to the spatially varying coefficients $\sigma_t, \sigma_a, \sigma_s$ (or $\mu_t, \mu_a, \mu_s$) at arbitrary positions $\mathbf{x}$ along a ray [S1, S2]. The majorant $\sigma_{maj}$ is a single scalar constant [S1].

### Formulas and Definitions
1.  **Combined Extinction Coefficient**:
    The total extinction in the modified medium is the sum of the real extinction and the null-scattering density [S2]:
    $$ \bar{\mu}_t(\mathbf{x}) = \mu_t(\mathbf{x}) + \mu_n(\mathbf{x}) $$
    In the notation of [S1], this is expressed as:
    $$ \sigma_{maj} = \sigma_n + \sigma_t $$
    where $\sigma_{maj}$ is a constant majorant [S1].

2.  **Majorant Transmittance**:
    The transmittance over a distance $d$ in the homogeneous majorant medium is:
    $$ T_{maj}(p' \to p) = e^{-\sigma_{maj} d} $$
    where $d = \|p - p'\|$ is the distance between points $p'$ and $p$ [S1]. Note that [S1] defines this as $e^{-\int_0^d (\sigma_t(p+t\omega) + \sigma_n(p+t\omega)) dt}$, which simplifies to $e^{-\sigma_{maj} d}$ because $\sigma_{maj}$ is constant [S1].

3.  **Null-Scattering Integral Equation of Transfer**:
    The radiance $L_i(p, \omega)$ arriving at point $p$ from direction $\omega$ is given by [S1]:
    $$ L_i(p, \omega) = T_{maj}(p_s \to p) L_o(p_s, -\omega) + \sigma_{maj} \int_0^t T_{maj}(p' \to p) L_n(p', -\omega) dt' $$
    where $p_s$ is the surface origin, $t$ is the distance along the ray, and $L_n$ is the null-scattering source function [S1].

4.  **Null-Scattering RTE Formulation**:
    Alternatively, the Radiative Transfer Equation can be written as [S2]:
    $$ (\boldsymbol{\omega} \cdot \nabla) L(\mathbf{x}, \boldsymbol{\omega}) = -\bar{\mu}_t(\mathbf{x}) L(\mathbf{x}, \boldsymbol{\omega}) + \bar{\mu}_t(\mathbf{x}) L^{\bar{m}}(\mathbf{x}, \boldsymbol{\omega}) $$
    where $L^{\bar{m}}$ is the combined medium radiance [S2].

5.  **Combined Medium Radiance**:
    The source term $L^{\bar{m}}$ includes emission, real scattering, and null scattering contributions [S2]:
    $$ L^{\bar{m}}(\mathbf{x}, \omega) = \frac{\mu_a(\mathbf{x})}{\overline{\mu}_a(\mathbf{x})} L_e^m(\mathbf{x}, \omega) + \frac{\mu_s(\mathbf{x})}{\overline{\mu}_s(\mathbf{x})} \int_{S^2} \rho_m(\omega, \mathbf{x}, \omega') L(\mathbf{x}, \omega') d\omega' + \frac{\mu_n(\mathbf{x})}{\overline{\mu}_n(\mathbf{x})} L(\mathbf{x}, \omega) $$
    Here, $\overline{\mu}_a, \overline{\mu}_s, \overline{\mu}_n$ represent the combined absorption, scattering, and null-scattering coefficients respectively, which sum to $\bar{\mu}_t$ [S2].
    
    In the notation of [S1], the null-scattering source function $L_n$ is defined as the standard source function $L_s$ plus a third term [S1]:
    $$ L_n(p, \omega) = \frac{\sigma_a(p)}{\sigma_{maj}} L_e(p, \omega) + \frac{\sigma_s(p)}{\sigma_{maj}} \int_{S^2} p(\omega, p, \omega') L(p, \omega') d\omega' + \frac{\sigma_n(p)}{\sigma_{maj}} L(p, \omega) $$
    (Note: [S1] states the definition is incomplete in the text, but the structure implies the null-scattering term adds a fraction of the current radiance back into the source, weighted by $\sigma_n/\sigma_{maj}$ [S1]).

### Parameters
*   $\sigma_{maj}$ (or $\bar{\mu}_t$): The majorant extinction coefficient. It must be a constant value greater than or equal to the maximum real extinction coefficient in the medium [S1, S2].
*   $\sigma_n$ (or $\mu_n$): The null-scattering coefficient. It is non-negative and set such that $\sigma_{maj} = \sigma_n + \sigma_t$ (or $\bar{\mu}_t = \mu_n + \mu_t$) [S1, S2].

### Steps
1.  **Define Majorant**: Choose a constant $\sigma_{maj} \ge \max(\sigma_t(\mathbf{x}))$ for all $\mathbf{x}$ in the medium [S1].
2.  **Compute Null Coefficient**: Calculate $\sigma_n(\mathbf{x}) = \sigma_{maj} - \sigma_t(\mathbf{x})$ (or $\mu_n(\mathbf{x}) = \bar{\mu}_t(\mathbf{x}) - \mu_t(\mathbf{x})$) [S1, S2].
3.  **Sample Distance**: Sample a distance $t$ from the majorant transmittance distribution $T_{maj}(0 \to t) = e^{-\sigma_{maj} t}$ [S1, S2]. This is typically done via inverse transform sampling: $t = -\frac{\ln(\xi)}{\sigma_{maj}}$ where $\xi \in (0,1)$ [G].
4.  **Evaluate Collision**: At the sampled point $p$, determine if the collision is "real" or "null".
    *   Generate a uniform random number $\xi \in [0,1]$.
    *   If $\xi < \frac{\sigma_t(p)}{\sigma_{maj}}$ (or $\frac{\mu_t(p)}{\bar{\mu}_t(p)}$), the collision is real. Proceed with standard scattering/absorption logic using the real coefficients [S1, S2].
    *   If $\xi \ge \frac{\sigma_t(p)}{\sigma_{maj}}$, the collision is null. The ray continues in the same direction without interaction, and the process repeats from step 3 starting from the current position [S1, S2].
5.  **Estimate Radiance**: Accumulate contributions from real scattering events using the source functions $L_n$ or $L^{\bar{m}}$ [S1, S2].

### Edge Cases and Pitfalls
*   **Majorant Tightness**: If $\sigma_{maj}$ is much larger than the actual $\sigma_t$, the rejection rate for null events increases, reducing efficiency [S1, S2].
*   **Signed Densities**: [S2] mentions "signed density" $\mu_n$. If $\mu_n$ can be negative, the interpretation of probabilities changes, and standard Russian Roulette or rejection sampling may require modification [S2].
*   **Precision**: In sparse media, $\sigma_n \approx \sigma_{maj}$, leading to high rejection rates. Care must be taken to avoid numerical underflow in transmittance calculations for very large distances [S1].

## Subtopics

### [Null-Scattering Transmittance Sampling](4981-null-scattering-transmittance-sampling.md)
A technique for unbiased volumetric path tracing that handles participating media with arbitrary density distributions, including empty space, by using a constant majorant extinction coefficient $\sigma_{maj}$. It solves the problem of efficiently sampling interaction points in sparse or heterogeneous media by converting the physical transmittance integral into a modified integral over a homogeneous medium, where null events account for the difference between the majorant and the actual density. It differs from standard delta tracking by explicitly maintaining a majorant transmittance factor $T_{maj}$ and applying Russian Roulette based on the ratio of null density to the majorant, ensuring unbiased estimates even when the majorant significantly overestimates the physical extinction.

## Operating characteristics
*   **Time Complexity**: The expected number of samples (null + real) per ray segment is proportional to $\sigma_{maj} / \sigma_{t, avg}$ [S1, S2]. In sparse media, this can be high if $\sigma_{maj}$ is not tight.
*   **Memory Complexity**: Requires storage for the density fields $\sigma_t, \sigma_a, \sigma_s$ and the constant $\sigma_{maj}$ [S1, S2].
*   **Strengths**: Enables unbiased estimation in heterogeneous media where analog sampling fails due to non-invertible CDFs [S2]. Allows the use of efficient homogeneous sampling techniques [S1].
*   **Limitations**: Efficiency depends heavily on the tightness of the majorant. In media with large density variations, a loose majorant leads to many null events [S1, S2].
*   **When to Use**: When rendering heterogeneous participating media with arbitrary density functions where explicit transmittance evaluation is impossible or biased [S2].

## Background
The null-scattering extension was introduced as a generalization of the equation of transfer to allow sampling from a modified transmittance equation [S1]. It was developed to enable unbiased estimates using algorithms like delta tracking and ratio tracking [S1]. The concept of introducing fictitious matter with signed density to preserve radiance equilibrium was formalized in the context of path integral formulations [S2]. It addresses the limitations of numerical estimation of optical thickness, which can lead to biased estimates of transmittance [S2].

## Sources
[S1] Light Transport II: Volume Rendering / The Equation of Transfer, https://pbr-book.org/4ed/Light_Transport_II_Volume_Rendering/The_Equation_of_Transfer.html, fetched 2026-10-27
[S2] PDF A null-scattering path integral formulation of light transport, https://cs.dartmouth.edu/~wjarosz/publications/miller19null.pdf, fetched 2026-10-29

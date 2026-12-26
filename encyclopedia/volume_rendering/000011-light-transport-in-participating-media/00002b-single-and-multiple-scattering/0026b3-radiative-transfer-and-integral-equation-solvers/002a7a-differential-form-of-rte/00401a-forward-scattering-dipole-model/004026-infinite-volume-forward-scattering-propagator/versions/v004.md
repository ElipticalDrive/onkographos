# Infinite Volume Forward Scattering Propagator
## Overview
The Infinite Volume Forward Scattering Propagator ($G_f$) is an analytical approximation of the radiative transfer propagator for participating media that exhibit strong forward scattering [S1]. It is derived from a functional integral formulation of radiative transport, utilizing a connection to polymer physics and a modified length constraint [S1]. Unlike the Bounded Forward Scattering Propagator, which handles finite boundaries, $G_f$ assumes an infinite medium, serving as the foundational kernel for subsurface scattering calculations before boundary corrections are applied [S1]. It is distinguished from isotropic diffusion models by explicitly encoding the anisotropy of the phase function through a single scaling parameter, allowing it to capture the transition from ballistic to diffusive transport [S1]. The authors note that while the model is mathematically impressive, its evaluation is too costly for practical rendering systems [S1].

## How it works
### Inputs and Outputs
*   **Inputs**:
    *   $s$: Path length (scalar, $s > 0$) [S1].
    *   $\vec{x}, \vec{x}'$: Final and initial positions (vectors, $\mathbb{R}^3$) [S1].
    *   $\hat{\omega}, \hat{\omega}'$: Final and initial directions (unit vectors, $\mathbb{R}^3$) [S1].
    *   $\sigma_s$: Scattering coefficient (scalar, inverse length) [S1].
    *   $g$: Anisotropy factor (scalar, $0 \le g < 1$) [S1].
    *   $\sigma_a$: Absorption coefficient (scalar, inverse length) [S1].
*   **Output**:
    *   $G_f$: Propagator value (scalar, probability density) [S1].

### Data Structures
The computation relies on scalar arithmetic and 3D vector dot products [S1]. No complex data structures are required; all intermediate values are stored as scalars or 3-element arrays [S1].

### Numbered Steps
1.  Compute the reduced scattering coefficient $\sigma_s' = (1-g)\sigma_s$ and the scaling factor $p = \sigma_s'/2$ [S1].
2.  Compute the dimensionless product $u = ps$ [S1].
3.  Evaluate the hyperbolic functions $\tanh(u)$ and $\sinh(2u)$ [S1].
4.  Calculate the intermediate coefficients $A, B, C, D, E, F$ using $u$ [S1].
5.  Compute the displacement vector $\vec{r} = p(\vec{x} - \vec{x}')$ and its squared magnitude $|\vec{r}|^2$ [S1].
6.  Calculate the normalization factor $N$ using the intermediate coefficients [S1].
7.  Evaluate the exponent terms involving direction dot products and displacement [S1].
8.  Compute the final propagator value $G_f = N \exp(\text{exponent})$ [S1].

### Formulas
The propagator is calculated as:
$$ G_f(s, \vec{x}, \hat{\omega}, \vec{x}', \hat{\omega}') = N \exp\left(-C - D \hat{\omega} \cdot \hat{\omega}' + E \vec{r} \cdot (\hat{\omega} + \hat{\omega}') - F |\vec{r}|^2 - \sigma_a s\right) $$
where $\vec{r} = p(\vec{x} - \vec{x}')$ [S1].

### Parameters
The method relies on a scaling factor $p$ and several intermediate coefficients $A, B, C, D, E, F$ and normalization $N$ [S1]. All intermediate coefficients are positive and dimensionless, depending solely on the product $ps$ [S1].
1.  **Scaling Factor**:
    $$ p = \frac{\sigma_s'}{2} = \frac{(1-g)\sigma_s}{2} $$
    where $\sigma_s' = (1-g)\sigma_s$ is the reduced scattering coefficient [S1].
2.  **Intermediate Coefficients**:
    Let $u = ps$.
    $$ A = (u - \tanh(u))^{-1} $$
    $$ B = \frac{\tanh(u)}{2} $$
    $$ C = \frac{9}{2u} $$
    $$ D = 3AB^2 - \frac{3}{2 \sinh(2u)} $$
    $$ E = 3AB $$
    $$ F = \frac{3}{2}A $$
3.  **Normalization Factor**:
    $$ N = p^3 \frac{\sqrt{F}(E^2 - 2DF)}{4\pi^{5/2}(e^{E^2/F-D} - e^D)} \exp(C) $$

### Edge Cases and Pitfalls
*   **Small Path Lengths ($s \to 0$)**: As $s \to 0$, the normalization factor $N$ diverges exponentially [S1]. The term $-C$ in the exponent is explicitly included to cancel this divergence for numerical stability [S1].
*   **Short Path Limit ($ps \ll 1$)**: The propagator approaches an unscattered delta distribution [S1]. The term $-D \hat{\omega} \cdot \hat{\omega}'$ might appear to force directions apart, but it is counteracted by the displacement weight forcing $\vec{R}/s$ to align with $(\hat{\omega} + \hat{\omega}')/2$ [S1].
*   **Long Path Limit ($ps \gg 1$)**: The fluence approaches the classical time-dependent diffusion equation result, provided $s \gg |\vec{x} - \vec{x}'|$ [S1].

## Subtopics

### [Bounded Forward Scattering Propagator (Dipole Model)](10188-bounded-forward-scattering-propagator-dipole-model.md)
Extends $G_f$ to finite volumes using a virtual source to satisfy absorbing boundary conditions. Chosen when the medium is confined within a bounded geometry rather than an infinite space.

## Operating characteristics
*   **Time Complexity**: Not given in the sources [S1].
*   **Memory Complexity**: Not given in the sources [S1].
*   **Strengths**:
    *   Captures the correct qualitative behavior from ballistic (straight-line) to diffusive limits [S1].
    *   Analytically derived, ensuring consistency with the underlying physics of forward scattering [S1].
*   **Limitations**:
    *   Assumes strong forward scattering ($g$ close to 1) [Parent].
    *   The evaluation was noted as "too costly to incorporate into a practical rendering system" [S1].
*   **When to Use**: Not given in the sources [S1].
*   **When Not to Use**: Not given in the sources [S1].

## Background
The Infinite Volume Forward Scattering Propagator was introduced in the paper "A forward scattering dipole model from a functional integral approximation" [S1]. The work derives the model from a functional integral formulation of radiative transport, drawing an analogy to the partition function of a worm-like chain in polymer physics [S1]. It was developed to address the inaccuracies of isotropic diffusion models in optically dense media with strong forward scattering [Parent]. The model relies on a result by Winkler et al. [1994] regarding modified length constraints in polymer physics [S1].

## Sources
[S1] A forward scattering dipole model from a functional integral approximation, https://doi.org/10.1145/3072959.3073681, fetched 2026-10-26

# Micro-flake Diffusion Approximation

Also called: Anisotropic Diffusion Coefficients for Micro-Flakes, Derivation of M, and absorption coefficients

## Overview
The Micro-flake Diffusion Approximation applies the diffusion approximation to the Radiative Transfer Equation (RTE) for materials modeled by the micro-flake scattering model [S1]. It solves the problem of efficiently computing light transport in participating media with highly anisotropic, mirror-like scattering by replacing the full RTE with a second-order partial differential equation [S1]. It sets itself apart from its siblings by explicitly deriving the anisotropic diffusion tensor $M(x)$ and vanishing vector $V(x)$ specific to the micro-flake geometry, allowing the use of standard diffusion solvers on anisotropic distributions [S1].

## How it works
The method computes the coefficients for the anisotropic diffusion equation by taking moments of the micro-flake scattering and absorption coefficients [S1].

**Inputs:**
*   Material density $a$ (scalar) [S1].
*   Reflectance $\rho$ (scalar) [S1].
*   Albedo function $\alpha(|\cos \theta|)$ (scalar function of inclination angle) [S1].
*   Flake distribution $D(x, \omega)$ (scalar function on the sphere, often represented by spherical harmonic coefficients $a_l^m$) [S1].
*   Source terms $Q_0(x)$ and $Q_1(x)$ (scalar and vector fields) [S1].

**Outputs:**
*   Absorption coefficient moment $\mu_0[\sigma_a]$ [S1].
*   Vector coefficient $V(x) = 0$ [S1].
*   Diffusion matrix $M(x)$ [S1].
*   The diffusion equation solution $\phi(x)$ (scalar flux) [S1].

**Data Structures:**
*   **Spherical Harmonic Coefficients:** The flake distribution $D(x, \omega)$ is represented by coefficients $a_l^m$ for $l \in [0, \infty), m \in [-l, l]$ [S1]. The basis functions are real spherical harmonics $y_l^m(\omega)$ [S1]:
    $$
    y_l^m(\omega) = \begin{cases} Y_l^0(\omega), & \text{if } m = 0 \\ \sqrt{2} \operatorname{Re} Y_l^m(\omega), & \text{if } m > 0 \\ \sqrt{2} \operatorname{Im} Y_l^{-m}(\omega), & \text{if } m < 0 \end{cases}
    $$
    where $Y_l^m$ are standard complex orthonormal spherical harmonics [S1].
*   **Second Moment Matrix:** $\mu_2[D(x, \cdot)]$ is a $3 \times 3$ symmetric matrix constructed from the $l=0$ and $l=2$ coefficients of $D$ [S1].

**Steps:**

1.  **Compute the albedo integral constant $\hat{\alpha}$:**
    $$
    \hat{\alpha} := \int_0^\pi \alpha(|\cos \theta|) |\cos \theta| \sin \theta d\theta
    $$
    This represents the overall reflection from a flake under constant illumination [S1]. If $\alpha$ is constant, $\hat{\alpha} = \alpha$ [S1].

2.  **Compute the absorption coefficient moment $\mu_0[\sigma_a]$:**
    $$
    \mu_0[\sigma_a(x, \cdot)] = 2a\rho\pi (1 - \hat{\alpha})
    $$
    This is a scalar value [S1].

3.  **Determine the vector coefficient $V(x)$:**
    Due to the mirror-symmetry of the scattering and absorption coefficients and the symmetry of the integrand, $V(x)$ vanishes identically:
    $$
    V(x) = 0
    $$
    [S1].

4.  **Compute the albedo integrals $c_1$ and $c_2$:**
    $$
    c_1 = \int_0^\pi \alpha(|\cos \theta|) |\cos \theta| \sin^3 \theta d\theta
    $$
    $$
    c_2 = 2 \int_0^\pi \alpha(|\cos \theta|) |\cos \theta|^3 \sin \theta d\theta
    $$
    These satisfy $c_1, c_2 \geq 0$ and $c_1 \leq 1/2$ [S1].

5.  **Compute the second moment of the flake distribution $\mu_2[D(x, \cdot)]$:**
    Using the spherical harmonic coefficients $a_l^m$, construct the $3 \times 3$ matrix:
    $$
    \mu_2[D(x, \cdot)] = 2\sqrt{\frac{\pi}{15}} \begin{bmatrix} \sqrt{\frac{5}{3}} a_0^0 - \frac{a_2^0}{\sqrt{3}} + a_2^2 & a_2^{-2} & -a_2^1 \\ a_2^{-2} & \sqrt{\frac{5}{3}} a_0^0 - \frac{a_2^0}{\sqrt{3}} - a_2^2 & -a_2^{-1} \\ -a_2^1 & -a_2^{-1} & \sqrt{\frac{5}{3}} a_0^0 + 2\frac{a_2^0}{\sqrt{3}} \end{bmatrix}
    $$
    [S1].

6.  **Compute the diffusion matrix $M(x)$:**
    $$
    M(x) = \frac{9a\rho}{8} \left( (1 + 2c_1 + 2c_2)\mu_2[D(x, \cdot)] + (1 - 2c_1)I \right)
    $$
    where $I$ is the $3 \times 3$ identity matrix [S1].
    
    *Simplification:* If $\alpha$ is constant, $c_1 = \alpha/2$ and $c_2 = \alpha$, reducing the formula to:
    $$
    M(x) = \frac{9a\rho}{8} \left( (1 + 3\alpha)\mu_2[D(x, \cdot)] + (1 - \alpha)I \right)
    $$
    [S1].

7.  **Solve the Anisotropic Diffusion Equation:**
    The scalar flux $\phi(x)$ satisfies:
    $$
    \nabla \cdot [M(x)^{-1} (\nabla \phi(x) - 3Q_1(x))] = \frac{1}{4\pi} \mu_0[\sigma_a(x, \cdot)] \phi(x) - Q_0(x)
    $$
    [S1].
    
    The boundary condition at surface point $x$ with normal $n$ is:
    $$
    \frac{1}{4} \phi(x) + \frac{A}{2} n^T M^{-1} (\nabla \phi(x) - 3Q_1(x)) = 0
    $$
    where $A$ is a boundary constant derived from the RTE boundary conditions [S1].

**Pitfalls:**
*   **Positive Definiteness:** $M(x)$ must be positive definite for standard solution techniques [S1]. This is guaranteed if $c_1, c_2 \geq 0$, $c_1 \leq 1/2$, and $\mu_2[D(x, \cdot)]$ is positive definite [S1].

## Subtopics

### Isotropic Special Case Verification
This variant verifies that the anisotropic micro-flake diffusion model reduces to the standard isotropic diffusion equation when the flake distribution is isotropic ($D \equiv 1/4\pi$) [S1]. In this case, the second moment becomes $\mu_2[D(x, \cdot)] = \frac{1}{3} I$ and the total scattering coefficient is $\sigma_t(x, \omega) = \frac{a\rho}{2}$ [S1]. The absorption moment is $\mu_0[\sigma_a(x, \cdot)] = 4\pi\sigma_t(1 - \hat{\alpha})$ [S1]. The diffusion matrix simplifies to $M(x) = 3(\sigma_t - g\sigma_s)I = 3\sigma'_t I$, where $g$ is the asymmetry factor and $\sigma'_t$ is the reduced scattering coefficient [S1]. This confirms consistency with standard isotropic diffusion practice [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [S1]
*   **Memory Complexity:** Not given in the sources. [S1]
*   **Strengths:** Handles strong anisotropy inherent in micro-flake models without requiring many angular samples [S1]. The closed-form expression for $M(x)$ in terms of low-order spherical harmonics is computationally efficient [S1].
*   **Limitations:** Not given in the sources. [S1]
*   **When to use:** Not given in the sources. [S1]
*   **When not to use:** Not given in the sources. [S1]

## Background
The Micro-flake Diffusion Approximation was introduced by Kulla et al. in SIGGRAPH 2010 [S1]. It builds on the differential form of the RTE [Parent] and extends the diffusion approximation to handle the specific anisotropic scattering properties of the micro-flake model, which was previously not covered by standard isotropic diffusion methods [S1]. The derivation highlights the simplification of the vector term $V$ to zero and the closed-form solution for the matrix $M$ [S1].

## Sources
[S1] A radiative transfer framework for rendering materials with anisotropic scattering, https://www.cs.cornell.edu/~kb/publications/SIG10AnisoTR.pdf, fetched 2026-10-29

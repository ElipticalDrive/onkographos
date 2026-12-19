# WKB Approximation for Propagator
Also called: Tessendorf WKB propagator
## Overview
The WKB (Wentzel–Kramers–Brillouin) approximation for the propagator is a method for estimating the multiple-scattering component of light transport in participating media by approximating the path integral of the Green's function [S1]. It solves the problem of computing radiance transfer in spatially varying media where the density changes smoothly but the phase function remains uniform [S1]. It is distinguished from sibling methods by its reliance on the stationary phase approximation of the path integral formulation, specifically targeting the "most probable path" (MPP) to decouple the extinction integral from the scattering phase function [S1]. Unlike the Zonal Method which relies on precomputed tables or the Unidirectional Importance Sampling which focuses on variance reduction for specific paths, the WKB propagator provides an analytical approximation of the propagator itself [S1, 1891-zonal-method.md, 2151-unidirectional-importance-sampling-for-double-scattering.md].

## How it works
The method approximates the full path integral expression for the propagator $G$ by identifying the stationary path and integrating fluctuations around it [S1].

**Inputs:**
*   $s$: Total path length.
*   $\mathbf{x}, \mathbf{x}'$: Observation and source positions.
*   $\vec{\omega}, \vec{\omega}'$: Incoming and outgoing directions.
*   $c(\mathbf{x})$: Spatially varying extinction coefficient.
*   $b(\mathbf{x})$: Spatially varying scattering coefficient (where single scattering albedo $\omega_0 = b/c$ is smoothly varying) [S1].
*   $P_{MS}(\theta, \ell)$: Multiply-scattered phase function [S1].

**Outputs:**
*   Approximated propagator $G(s, \mathbf{x}, \vec{\omega}, \mathbf{x}', \vec{\omega}')$ [S1].

**Data Structures:**
*   The method does not require complex data structures beyond the input coefficients and the stationary path $\tilde{\gamma}_P$ [S1]. The stationary path is a function $\tilde{\gamma}_P: [0, s] \to \mathbb{R}^3$ representing the most probable trajectory [S1].

**Formulas:**
The full path integral for homogeneous materials is given by [S1]:
$$
G(s, \mathbf{x}, \vec{\omega}, \mathbf{x}', \vec{\omega}') = \int [d\vec{\beta}] [dp] \delta(\vec{\beta}(0) - \vec{\omega}') \delta(\vec{\beta}(s) - \vec{\omega}) \delta\left(\mathbf{x} - \int_0^s ds' \vec{\beta}(s')\right) \exp(-cs) \exp\left(b \int_0^s ds' Z(\vec{p}(s))\right) \exp\left(i \int_0^s ds' \vec{p}(s') \cdot \frac{d\vec{\beta}(s')}{ds'}\right)
$$
where $Z(\vec{p})$ is the Fourier transform of the normalized Gaussian phase function $P_G$ and $\vec{p}$ is the Fourier transform variable [S1].

The WKB approximation simplifies this to [S1]:
$$
G(s, \mathbf{x}, \vec{\omega}, \mathbf{x}', \vec{\omega}') \sim \exp\left\{-\int_0^s ds' c(\tilde{\gamma}_P(s'))\right\} (e^\ell - 1) P_{MS}(\theta, \ell)
$$
where:
*   $\tilde{\gamma}_P(s')$ is the stationary path (MPP) [S1].
*   $\ell$ is the optical depth along the stationary path [S1].
*   $P_{MS}(\theta, \ell)$ is the multiply-scattered phase function dependent on the scattering angle $\theta$ and optical depth $\ell$ [S1].

**Steps:**
1.  Determine the stationary path $\tilde{\gamma}_P(s')$ that satisfies the boundary conditions $\vec{\beta}(0) = \vec{\omega}'$ and $\vec{\beta}(s) = \vec{\omega}$ while minimizing the action in the path integral [S1].
2.  Compute the optical depth $\ell$ along $\tilde{\gamma}_P$:
    $$ \ell = \int_0^s c(\tilde{\gamma}_P(s')) ds' $$
3.  Evaluate the exponential extinction term:
    $$ E = \exp\left\{-\int_0^s c(\tilde{\gamma}_P(s')) ds'\right\} = e^{-\ell} $$
4.  Compute the scattering term $(e^\ell - 1) P_{MS}(\theta, \ell)$ [S1]. Note that for large optical depths, $P_{MS}$ becomes isotropic [S1].
5.  Combine terms to get the propagator approximation [S1].

**Pitfalls:**
*   The approximation assumes strongly forward-peaked phase functions [S1].
*   If the phase function allows significant backscattering, the WKB approximation is inaccurate for those components [S1]. In practice, backscattering is computed explicitly in the direct radiance component rather than via this approximation [S1].
*   The method requires the density of the material to be smoothly varying [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1]. The complexity depends on the numerical solution of the stationary path $\tilde{\gamma}_P$ [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Strengths:** Valid for spatially varying materials with smoothly varying density and uniform phase function [S1]. It provides an analytical form for the propagator [S1].
*   **Limitations:** Assumes strongly forward-peaked phase functions; not suitable for media with strong backscattering without explicit correction [S1]. Requires smooth density variations [S1].
*   **When to use:** When simulating multiple scattering in homogeneous or smoothly inhomogeneous media with forward-peaked phase functions [S1].
*   **When not to use:** When the phase function has significant backscattering components or when density variations are abrupt [S1].

## Background
The WKB approximation for the propagator was derived by Tessendorf [S1]. It is based on the path integral formulation of light transport in volumes [S1]. The method extends the homogeneous path integral expression to inhomogeneous materials under the assumption that the single scattering albedo $\omega_0 = b/c$ is smoothly varying in space [S1]. Detailed derivations of the path integral formulation can be found in Tessendorf's earlier works [S1].

## Sources
[S1] Path Integration for Light Transport in Volumes, https://doi.org/10.2312/egwr/egwr03/052-063, fetched 2026-10-26

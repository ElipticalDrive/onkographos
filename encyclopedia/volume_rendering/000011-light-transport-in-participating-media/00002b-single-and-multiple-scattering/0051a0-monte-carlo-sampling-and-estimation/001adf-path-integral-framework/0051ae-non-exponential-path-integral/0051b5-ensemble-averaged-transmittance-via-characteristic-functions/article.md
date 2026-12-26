# Ensemble-averaged transmittance via characteristic functions

Also called: CF-based transmittance, Probabilistic ensemble-averaging

## Overview
This method computes the ensemble-averaged transmittance of non-exponential media by modeling the line-averaged micro-scale density as a random variable and evaluating its characteristic function (CF) [S1]. It solves the problem of computing light transport in heterogeneous media with spatial correlations without instantiating billions of discrete particles, providing a closed-form alternative to tabulation-based approaches [S1]. Unlike the [Non-exponential transport kernel via macroscopic optical depth](14530-non-exponential-transport-kernel-via-macroscopic-optical-dep.md) which relies on macroscopic optical depth approximations, this method explicitly derives the transmittance from the probability distribution of the line-averaged extinction coefficient [S1].

## How it works
**Inputs:**
*   Distance $t$ along the ray segment [S1].
*   Medium parameters $\psi = \{\mu_\sigma, C, \beta\}$, where $\mu_\sigma$ is the mean extinction coefficient, $C$ controls the amplitude of variation, and $\beta$ is the spectral exponent [S1].
*   The probability density function (PDF) of the line-averaged micro-scale density $\bar{\sigma}_\mu(t)$, derived from the chosen stochastic model (e.g., $1/f^\beta$ noise) [S1].

**Outputs:**
*   The ensemble-averaged transmittance $\text{ff}(t)$ for a boundary-to-boundary segment of length $t$ [S1].

**Data Structures:**
*   Parameter vector $\psi$: A tuple or struct containing three floating-point values: `mu_sigma` (mean extinction), `C` (amplitude constant), and `beta` (spectral exponent) [S1].
*   Characteristic Function $\varphi$: A mathematical function mapping a complex argument to a complex value, specific to the chosen PDF of $\bar{\sigma}_\mu$ [S1].

**Steps:**
1.  **Model Micro-Scale Density:** Define the micro-scale density field $\sigma_\mu(\mathbf{x})$ as a random process, typically modeled as a 3D fractal where 1D transects are characterized by $1/f^\beta$ fractal noise [S1]. The parameter $\beta$ controls spatial correlations: $\beta=0$ is uncorrelated white noise, $\beta>0$ is positively correlated, and $\beta<0$ is negatively correlated [S1].
2.  **Determine Line-Averaged PDF:** Determine the probability density function $\text{pd}(\bar{\sigma}_\mu \mid t)$ for the line-averaged density $\bar{\sigma}_\mu(t)$ over distance $t$ given parameters $\psi$ [S1]. The variance of this distribution is controlled by $\beta$, with lower $\beta$ leading to more rapid decay of variance with distance [S1].
3.  **Identify Characteristic Function:** Identify the characteristic function $\varphi_{\bar{\sigma}_\mu(t)}(r)$ corresponding to the PDF from Step 2 [S1]. The characteristic function is defined as the Fourier transform of the PDF: $\varphi_X(r) = \langle e^{irX} \rangle$ [S1].
4.  **Evaluate Transmittance:** Evaluate the characteristic function at the imaginary argument $r = ti$ to obtain the closed-form transmittance $\text{ff}(t)$ [S1].

**Formulas:**
The ensemble-averaged transmittance is the expectation of the exponential attenuation weighted by the PDF of the line-averaged density:
$$ \text{ff}(t) = \left\langle e^{-t\bar{\sigma}_\mu(t)} \right\rangle = \int_0^\infty e^{-t\bar{\sigma}_\mu} \text{pd}(\bar{\sigma}_\mu \mid t) \, d\bar{\sigma}_\mu \quad (30) $$
Jensen's inequality states that for a random variable $X$ and a concave function $f$, $\langle f(X) \rangle \geq f(\langle X \rangle)$ [S1]. Substituting the exponential for $f$ and $\bar{\sigma}_\mu(t)$ for $X$ yields:
$$ \left\langle e^{-t \overline{\sigma}_\mu(t)} \right\rangle \geq e^{-t \langle \overline{\sigma}_\mu(t) \rangle} \quad (29) $$
This inequality becomes an equality only if $\sigma_\mu(t)$ is constant for all $t$, meaning the medium has no density fluctuations [S1]. The integral in Equation (30) is equivalent to the characteristic function $\varphi$ of the random variable $\bar{\sigma}_\mu(t)$ evaluated at $ti$:
$$ \text{ff}(t) = \varphi_{\overline{\sigma}_\mu(t)}(ti) \quad (32) $$
where $i = \sqrt{-1}$ [S1].

**Parameters:**
*   $\mu_\sigma$: Mean extinction coefficient [S1].
*   $C$: Constant controlling overall amplitude of variation [S1].
*   $\beta$: Spectral exponent, ranging from $-1$ (blue noise) to $1$ (pink noise) [S1].

**Edge Cases and Pitfalls:**
*   **Homogeneous Limit:** If $\sigma_\mu(t)$ is constant (no density fluctuations), the inequality in (29) becomes an equality, and the method reduces to standard exponential transmittance [S1].
*   **Parametric Control:** While avoiding discrete particle instantiation, parametric control can be cumbersome if the CF does not have a simple closed form or requires tabulation [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import cmath

def compute_cf_transmittance(t: float, mu_sigma: float, C: float, beta: float) -> float:
    """
    Computes ensemble-averaged transmittance by evaluating the characteristic function at r = t * i.
    """
    # Step 1: Model micro-scale density as a 1/f^beta fractal noise process [S1].
    # Step 2: Determine the PDF of the line-averaged density bar_sigma_mu(t) for distance t [S1].
    # The exact parameter mapping from psi and t to the PDF is not given in the sources.
    
    # Step 3: Identify the characteristic function phi corresponding to the PDF [S1].
    # Step 4: Evaluate the CF at the imaginary argument r = t * i [S1].
    r = t * 1j
    
    # The CF formula depends on the specific PDF chosen (e.g., Gamma or Gaussian).
    # The sources do not provide a universal CF implementation.
    # cf_value = evaluate_cf(r, pdf_parameters)
    
    # Return the real part of the CF evaluation, which corresponds to the transmittance.
    return 0.0
```

## Subtopics

### [Gamma-distributed 1/f^β noise transmittance model](14552-gamma-distributed-1-f-noise-transmittance-model.md)
Computes ensemble-averaged transmittance by modeling line-averaged micro-scale density as a Gamma-distributed random variable. It ensures strictly non-negative extinction coefficients, making it suitable for heterogeneous media with low mean extinction relative to variance.

### [Gaussian 1/f^β noise transmittance model](14555-gaussian-1-f-noise-transmittance-model.md)
Uses a Gaussian distribution for line-averaged extinction derived from $1/f^\beta$ fractal noise. It offers a simpler analytic solution but allows negative extinction values, which is a physical inconsistency.

## Operating characteristics
*   **Time Complexity:** Computational cost depends on the closed-form CF evaluation; avoids the overhead of tabulation or discrete particle instantiation [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Avoids the complexity of instantiating billions of discrete particles; provides closed-form solutions for transmittance; naturally handles spatial correlations via the spectral exponent $\beta$ [S1].
*   **Limitations:** Parametric control can be cumbersome if closed-form CFs are not available; requires careful selection of PDF to avoid unphysical negative extinction values [S1].
*   **When to use:** When rendering non-exponential media with spatial correlations and a closed-form CF is available for the chosen density distribution [S1].
*   **When not to use:** Not given in the sources.

## Background
The method was introduced in the context of a radiative transfer framework for non-exponential media [S1]. It builds on the observation that ensemble-averaged transmittance can be viewed as the expectation of the exponential attenuation over the probability distribution of the line-averaged density [S1]. The approach leverages the mathematical properties of characteristic functions to derive closed-form solutions, avoiding the need for stochastic sampling of individual scatterers [S1]. The modeling of micro-scale density as $1/f^\beta$ fractal noise follows the work of Davis and Mineev-Weinstein [S1].

## Sources
[S1] A radiative transfer framework for non-exponential media, https://doi.org/10.1145/3272127.3275103, fetched 2026-11-08

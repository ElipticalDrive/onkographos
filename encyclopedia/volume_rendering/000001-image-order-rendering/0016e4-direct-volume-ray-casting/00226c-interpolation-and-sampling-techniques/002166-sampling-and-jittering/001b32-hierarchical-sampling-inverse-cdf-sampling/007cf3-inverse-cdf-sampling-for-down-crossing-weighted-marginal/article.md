# Inverse CDF Sampling for Down-Crossing-Weighted Marginal

Also called: Exact vNDF Sampling

## Overview
This method performs exact inverse CDF sampling for the parallel component of the down-crossing-weighted marginal distribution of a Gaussian process, conditioned on observed values [S1, unofficial]. It solves the problem of generating samples from the probability density $q_z(u) \propto u r(u)^{-3}$, which arises in realization-free volume rendering using Gaussian Process Implicit Surfaces [S1, unofficial].

## How it works
**Inputs:**
*   $\bar{g}$: The observed Gaussian process value (scalar) [S1, unofficial].
*   $\mu_g, \sigma_g$: The mean and standard deviation of the underlying Gaussian process [S1, unofficial].
*   $\mu_{\tilde{g}}$: The mean of the transformed variable $\tilde{g} = -g$ [S1, unofficial].
*   $\alpha_{\text{eff}}$: An effective scale parameter [S1, unofficial].
*   $\bar{\mu}_{\perp|z}$: Conditional mean vector for the perpendicular component [S1, unofficial].
*   $\Sigma_{\perp|z}$: Conditional covariance matrix for the perpendicular component [S1, unofficial].

**Outputs:**
*   $u$: A sample from the down-crossing-weighted marginal distribution $q_z(u)$ for $u > 0$ [S1, unofficial].
*   $\mathbf{g}_\perp$: The perpendicular component sample [S1, unofficial].

**Data Structures:**
*   Scalars: $c, R, \alpha_{\text{eff}}, \beta, h, q, u$ [S1, unofficial].
*   Vectors: $\boldsymbol{\eta}, \boldsymbol{\eta}', \mathbf{g}_\perp, \bar{\mu}_{\perp|z}$ [S1, unofficial].
*   Matrices: $\Sigma_{\perp|z}$ (covariance), $\mathbf{L}$ (Cholesky factor) [S1, unofficial].

**Parameters:**
*   $c := -\mu_{\tilde{g}}$ [S1, unofficial].
*   $\alpha_{\text{eff}}$: Effective scale parameter [S1, unofficial].
*   $\beta = 1 + (\bar{g} - \mu_g)^2/(2\sigma_g^2)$: Rate parameter for the Gamma distribution of precision $\tau$ [S1, unofficial].

**Steps:**
1.  **Define the Radial Function:** Compute $r(u) := \sqrt{(u - c)^2 + \alpha_{\text{eff}}^2}$ [S1, unofficial].
2.  **Evaluate Endpoints:** Calculate $R := \sqrt{c^2 + \alpha_{\text{eff}}^2}$, where $r(0) = R$ [S1, unofficial]. The antiderivative $F(u) := \frac{c(u - c) - \alpha_{\text{eff}}^2}{\alpha_{\text{eff}}^2 r(u)}$ increases monotonically from $F(0) = -R/\alpha_{\text{eff}}^2$ to $F(\infty) = c/\alpha_{\text{eff}}^2$ [S1, unofficial].
3.  **Rescale to Uniform Draw:** Define $h := \alpha_{\text{eff}}^2 F(u)$, which ranges over $[-R, c]$ as $u$ ranges over $(0, \infty)$ [S1, unofficial]. Draw $\xi_1 \sim \text{Unif}(0, 1)$ and set $h = \xi_1(c + R) - R$ to produce a uniformly distributed $h$ [S1, unofficial].
4.  **Invert for $u$:** Let $q := u - c$ [S1, unofficial]. Squaring $h r(u) = cq - \alpha_{\text{eff}}^2$ yields the quadratic $(c^2 - h^2) q^2 - 2c\alpha_{\text{eff}}^2 q - \alpha_{\text{eff}}^2 (h^2 - \alpha_{\text{eff}}^2) = 0$ [S1, unofficial]. The discriminant simplifies to $4\alpha_{\text{eff}}^2 h^2 (R^2 - h^2)$ [S1, unofficial]. The root consistent with $r(u) > 0$ is $q = \frac{c\alpha_{\text{eff}}^2 + \alpha_{\text{eff}} h\sqrt{R^2 - h^2}}{c^2 - h^2}$ [S1, unofficial].
5.  **Numerical Evaluation:** Use the equivalent form $q = \alpha_{\text{eff}} \frac{\alpha_{\text{eff}} \sqrt{R^2 - h^2} + c h}{c\sqrt{R^2 - h^2} - \alpha_{\text{eff}}}$, which is well-defined at $h = -c$ for $c > 0$ and avoids division by zero or instability [S1, unofficial].
6.  **Perpendicular Component Sampling:** Conditioned on $\bar{g}$ and precision $\tau$, the residual $\boldsymbol{\eta} = \mathbf{g}_\perp - \bar{\mu}_{\perp|z}$ follows $p(\boldsymbol{\eta}) \propto (1 + \boldsymbol{\eta}^\top \Sigma_{\perp|z}^{-1} \boldsymbol{\eta} / (2\beta))^{-5/2}$ [S1, unofficial]. Perform a linear change of variables $\boldsymbol{\eta} = \mathbf{L}\boldsymbol{\eta}'$ where $\mathbf{L}$ is the Cholesky factor of $\Sigma_{\perp|z}$ [S1, unofficial]. Invert the CDF of the isotropic radial distribution using a substitution analogous to the parallel case to obtain radial distance $\rho$ and angle $\varphi$, then construct $\boldsymbol{\eta}' = \rho [\cos \varphi, \sin \varphi]^\top$ in 2D [S1, unofficial]. Compute $\mathbf{g}_\perp = \bar{\mu}_{\perp|z} + \boldsymbol{\eta}$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def sample_parallel(c, alpha_eff):
    """Samples u from the down-crossing-weighted marginal distribution."""
    R = math.sqrt(c**2 + alpha_eff**2)
    xi1 = np.random.uniform(0, 1)
    h = xi1 * (c + R) - R
    sqrt_term = math.sqrt(R**2 - h**2)
    denominator = c * sqrt_term - alpha_eff
    q = alpha_eff * (alpha_eff * sqrt_term + c * h) / denominator
    u = q + c
    return u

def sample_perpendicular(beta, Sigma_perp_z, mu_perp_z):
    """Samples g_perp from the perpendicular component distribution."""
    L = np.linalg.cholesky(Sigma_perp_z)
    # Isotropic radial PDF: p(rho) propto rho * (1 + rho^2 / (2*beta))^(-5/2)
    # CDF for x = rho^2: F(x) = 1 - (1 + x / (2*beta))^(-3/2) [G]
    # Inversion: x = 2*beta * ((1 - xi2)^(-2/3) - 1) [G]
    xi2 = np.random.uniform(0, 1)
    rho = math.sqrt(2 * beta * ((1 - xi2)**(-2/3) - 1))
    phi = np.random.uniform(0, 2 * math.pi)
    eta_prime = np.array([rho * math.cos(phi), rho * math.sin(phi)])
    eta = L @ eta_prime
    g_perp = mu_perp_z + eta
    return g_perp
```

**Edge Cases and Pitfalls:**
*   **Numerical Stability:** The standard root form for $q$ can be unstable at $h = -c$ for $c > 0$ [S1, unofficial]. The equivalent form provided in Eqn. (94) is used to avoid division by zero or instability [S1, unofficial].
*   **Boundary Conditions:** At $h = -R$, the formula yields $q = -c$, so $u = 0$, which matches the required lower boundary [S1, unofficial].
*   **Monotonicity:** The CDF $F(u)$ is monotonically increasing from $-R/\alpha_{\text{eff}}^2$ to $c/\alpha_{\text{eff}}^2$ as $u$ ranges from $0$ to $\infty$ [S1, unofficial].

## Subtopics

### Inverse Opacity Calculation
[Link](1099-inverse-opacity-calculation.md)

### Proposal Network Sampling
[Link](1589-proposal-network-sampling.md)

### RangeFineSampler
[Link](3141-rangefinesampler.md)

### Inverse Sampling for Fine Rays
[Link](3235-inverse-sampling-for-fine-rays.md)

### Discrete Distribution Sampler
[Link](3906-discrete-distribution-sampler.md)

### Hierarchical 3D Sampling
[Link](8510-hierarchical-3d-sampling.md)

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Not given in the sources.
*   **Strengths:** Not given in the sources.
*   **Limitations:** Not given in the sources.
*   **When to use:** Not given in the sources.
*   **When not to use:** Not given in the sources.

## Background
This method originates from the paper "Gaussian Process Implicit Surfaces as Participating Media: Realization-Free Rendering from Level-Crossing Statistics" [S1, unofficial]. The down-crossing-weighted marginal distribution arises from the level-crossing statistics of Gaussian processes [S1, unofficial].

## Sources
[S1] Gaussian Process Implicit Surfaces as Participating Media: Realization-Free Rendering from Level-Crossing Statistics, https://doi.org/10.48550/arxiv.2609.14695, fetched 2026-11-04 (unofficial)

# GPIS as Participating Medium

Also called: GPIS Transport Approximation, Realization-Free Rendering from Level-Crossing Statistics

## Overview
This method approximates the ensemble-averaged radiance of a Gaussian Process Implicit Surface (GPIS) by modeling the scene as a single anisotropic participating medium, thereby avoiding the explicit sampling of individual GPIS realizations [S1, unofficial]. It derives extinction and scattering coefficients directly from geometric level-crossing statistics of the underlying Gaussian field rather than physical density or discrete meshes [S1, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
*   **GPIS Definition:** A continuous Gaussian field $f(\mathbf{x})$ defined by its mean function $\mu_f(\mathbf{x})$ and covariance function $\kappa(\mathbf{x}, \mathbf{x}')$ [S1, unofficial].
*   **Ray:** Origin $\mathbf{o}$ and unit direction $\hat{\omega}$ [S1, unofficial].
*   **Background:** Background radiance $L_{\text{bg}}(\hat{\omega})$ [S1, unofficial].

**Outputs:**
*   **Ensemble-Averaged Radiance:** $L(\mathbf{o}, \hat{\omega})$, the expected radiance along the ray [S1, unofficial].

### Data Structures
The method relies on pointwise statistical fields evaluated at any spatial location $\mathbf{x} \in \mathbb{R}^3$, computed from the GPIS kernel $\kappa$ [S1, unofficial].
1.  **Field Mean:** Scalar field $\mu_f(\mathbf{x})$ [S1, unofficial].
2.  **Field Variance:** Scalar field $\sigma_f^2(\mathbf{x}) = \kappa(\mathbf{x}, \mathbf{x})$ [S1, unofficial].
3.  **Gradient Mean:** Vector field $\mu_{\mathbf{g}}(\mathbf{x}) = \nabla \mu_f(\mathbf{x})$ [S1, unofficial].
4.  **Gradient Covariance:** Matrix field $\Sigma_{\mathbf{g}}(\mathbf{x}) = \nabla_{\mathbf{x}} \nabla_{\mathbf{x}'} \kappa(\mathbf{x}, \mathbf{x}') \big|_{\mathbf{x}'=\mathbf{x}}$ [S1, unofficial].
5.  **Cross-Covariance:** Vector field $\sigma_{\mathbf{fg}}(\mathbf{x}) = \nabla_{\mathbf{x}'} \kappa(\mathbf{x}, \mathbf{x}') \big|_{\mathbf{x}'=\mathbf{x}}$ [S1, unofficial].

### Numbered Steps
1.  **Compute 3D Statistical Fields:** For a query point $\mathbf{x}$, evaluate the mean and derivatives of the covariance function [S1, unofficial].
    *   $\mu_f(\mathbf{x})$ is given.
    *   $\sigma_f^2(\mathbf{x}) = \kappa(\mathbf{x}, \mathbf{x})$ [S1, unofficial].
    *   $\mu_{\mathbf{g}}(\mathbf{x}) = \nabla \mu_f(\mathbf{x})$ [S1, unofficial].
    *   $\Sigma_{\mathbf{g}}(\mathbf{x}) = \nabla_{\mathbf{x}} \nabla_{\mathbf{x}'} \kappa(\mathbf{x}, \mathbf{x}') \big|_{\mathbf{x}'=\mathbf{x}}$ [S1, unofficial].
    *   $\sigma_{\mathbf{fg}}(\mathbf{x}) = \nabla_{\mathbf{x}'} \kappa(\mathbf{x}, \mathbf{x}') \big|_{\mathbf{x}'=\mathbf{x}}$ [S1, unofficial].
    The cross-covariance can also be computed via the identity $\sigma_{\mathbf{fg}}(\mathbf{x}) = \frac{1}{2} \nabla \sigma_f^2(\mathbf{x}) = \sigma_f(\mathbf{x}) \nabla \sigma_f(\mathbf{x})$ [S1, unofficial].

2.  **Compute Conditional Gradient Statistics:** Calculate the mean and covariance of the gradient conditioned on $f(\mathbf{x})=0$, representing the statistics of the surface normal direction at the implicit boundary [S1, unofficial].
    *   Conditional Mean: $\mu_{\tilde{\mathbf{g}}}(\mathbf{x}) = \mu_{\mathbf{g}}(\mathbf{x}) - \frac{\sigma_{\mathbf{fg}}(\mathbf{x})}{\sigma_f^2(\mathbf{x})} \mu_f(\mathbf{x})$ [S1, unofficial].
    *   Conditional Covariance: $\Sigma_{\tilde{\mathbf{g}}}(\mathbf{x}) = \Sigma_{\mathbf{g}}(\mathbf{x}) - \frac{\sigma_{\mathbf{fg}}(\mathbf{x}) \sigma_{\mathbf{fg}}^T(\mathbf{x})}{\sigma_f^2(\mathbf{x})}$ [S1, unofficial].
    Alternatively, using mean and variance fields directly: $\mu_{\tilde{\mathbf{g}}} = \sigma_f \nabla \left( \frac{\mu_f}{\sigma_f} \right)$ and $\Sigma_{\tilde{\mathbf{g}}} = \Sigma_{\mathbf{g}} - \nabla \sigma_f \nabla \sigma_f^T$ [S1, unofficial].

3.  **Restrict to Ray and Compute 1D Statistics:** For a ray $\mathbf{r}(t) = \mathbf{o} + t\hat{\omega}$, project the 3D statistics onto $\hat{\omega}$ to obtain scalar statistics for the 1D process $f(t) = f(\mathbf{r}(t))$ [S1, unofficial].
    *   $\mu_f(t) = \mu_f(\mathbf{r}(t))$ [S1, unofficial].
    *   $\sigma_f^2(t) = \kappa(\mathbf{r}(t), \mathbf{r}(t))$ [S1, unofficial].
    *   $\mu_g(t) = \hat{\omega}^T \mu_{\mathbf{g}}(\mathbf{r}(t))$ [S1, unofficial].
    *   $\sigma_g^2(t) = \hat{\omega}^T \Sigma_{\mathbf{g}}(\mathbf{r}(t)) \hat{\omega}$ [S1, unofficial].
    *   $\sigma_{fg}(t) = \hat{\omega}^T \sigma_{\mathbf{fg}}(\mathbf{r}(t))$ [S1, unofficial].
    Compute conditional directional derivative statistics for down-crossings:
    *   $\mu_{\tilde{g}}(t) = \mu_g(t) - \frac{\sigma_{fg}(t)}{\sigma_f^2(t)} \mu_f(t)$ [S1, unofficial].
    *   $\sigma_{\tilde{g}}^2(t) = \sigma_g^2(t) - \frac{\sigma_{fg}^2(t)}{\sigma_f^2(t)}$ [S1, unofficial].

4.  **Compute Extinction Coefficient $\chi_-(t)$:** The extinction coefficient is the instantaneous rate of down-crossings (transitions from empty $f>0$ to solid $f<0$) conditioned on the ray remaining in empty space up to $t$ [S1, unofficial].
    The exact extinction rate is defined as $\chi_-^*(t) = \lim_{\Delta t \rightarrow 0} \frac{\mathbb{P}(\text{down-crossing in } [t, t+\Delta t] \mid f(s) > 0 \ \forall s \in [0, t])}{\Delta t}$ [S1, unofficial].
    The method employs the Local-Conditioning Approximation (LCA), which discards path history and conditions only on the current point being in empty space ($f(t)>0$) [S1, unofficial]. Under LCA, $\chi_-$ is derived from the pointwise GPIS statistics, specifically $\mu_{\tilde{g}}(t)$ and $\sigma_{\tilde{g}}^2(t)$ [S1, unofficial]. The exact functional form for $\chi_-$ under LCA is not given in the sources.

5.  **Compute Phase Function $p(\hat{\omega} \rightarrow \hat{\omega}')$:** The phase function describes scattering at the surface and is derived from the distribution of surface normals at the down-crossings, determined by the conditional gradient statistics $\mu_{\tilde{\mathbf{g}}}$ and $\Sigma_{\tilde{\mathbf{g}}}$ [S1, unofficial]. The exact derivation is not given in the sources.

6.  **Solve the Radiative Transfer Equation (RTE):** The ensemble-averaged radiance $L(\mathbf{o}, \hat{\omega})$ solves the anisotropic RTE:
    $L(\mathbf{o}, \hat{\omega}) = \int_0^\infty \chi_-(t) T_-(t) \left[ \int_{S^2} p(\hat{\omega} \rightarrow \hat{\omega}') L(\mathbf{r}(t), \hat{\omega}') d\hat{\omega}' \right] dt + T_-(\infty) L_{\text{bg}}(\hat{\omega})$ [S1, unofficial].
    Transmittance $T_-(t)$ satisfies $\frac{dT_-(t)}{dt} = -\chi_-(t) T_-(t)$ with $T_-(0) = 1$ [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_3d_stats(x, mu_f_func, kappa_func):
    mu_f = mu_f_func(x)
    sigma_f_sq = kappa_func(x, x)
    mu_g = gradient(mu_f_func, x)
    Sigma_g = hessian(kappa_func, x, x)
    sigma_fg = gradient(kappa_func, x, x)
    return mu_f, sigma_f_sq, mu_g, Sigma_g, sigma_fg

def compute_conditional_stats(mu_f, sigma_f_sq, mu_g, Sigma_g, sigma_fg):
    mu_tilde_g = mu_g - (sigma_fg / sigma_f_sq) * mu_f
    Sigma_tilde_g = Sigma_g - (np.outer(sigma_fg, sigma_fg) / sigma_f_sq)
    return mu_tilde_g, Sigma_tilde_g

def project_to_ray(mu_f, sigma_f_sq, mu_g, Sigma_g, sigma_fg, r_t, omega):
    mu_f_t = mu_f
    sigma_f_sq_t = sigma_f_sq
    mu_g_t = np.dot(omega, mu_g)
    sigma_g_sq_t = np.dot(omega, np.dot(Sigma_g, omega))
    sigma_fg_t = np.dot(omega, sigma_fg)
    mu_tilde_g_t = mu_g_t - (sigma_fg_t / sigma_f_sq_t) * mu_f_t
    sigma_tilde_g_sq_t = sigma_g_sq_t - (sigma_fg_t ** 2) / sigma_f_sq_t
    return mu_f_t, sigma_f_sq_t, mu_g_t, sigma_g_sq_t, sigma_fg_t, mu_tilde_g_t, sigma_tilde_g_sq_t

def compute_extinction(mu_tilde_g_t, sigma_tilde_g_sq_t):
    # The exact LCA extinction formula is not given in the sources.
    # It is derived from pointwise GPIS statistics.
    return 0.0

def compute_phase_function(mu_tilde_g, Sigma_tilde_g, omega):
    # The exact phase function derivation is not given in the sources.
    return 0.0

def gradient(func, x):
    # Computes the gradient of func at x
    pass

def hessian(func, x, x_prime):
    # Computes the Hessian of func at x, x_prime
    pass

def solve_rte(ray_origin, ray_direction, max_depth, dt, background_radiance, mu_f_func, kappa_func):
    t = 0.0
    T_minus = 1.0
    L = 0.0
    while t < max_depth:
        r_t = ray_origin + t * ray_direction
        mu_f, sigma_f_sq, mu_g, Sigma_g, sigma_fg = compute_3d_stats(r_t, mu_f_func, kappa_func)
        mu_tilde_g, Sigma_tilde_g = compute_conditional_stats(mu_f, sigma_f_sq, mu_g, Sigma_g, sigma_fg)
        ray_stats = project_to_ray(mu_f, sigma_f_sq, mu_g, Sigma_g, sigma_fg, r_t, ray_direction)
        chi_minus = compute_extinction(ray_stats[5], ray_stats[6])
        p = compute_phase_function(mu_tilde_g, Sigma_tilde_g, ray_direction)
        # Integrate RTE: L += chi_minus * T_minus * scattering_term * dt
        # T_minus *= np.exp(-chi_minus * dt)
        t += dt
    L += T_minus * background_radiance
    return L
```

### Parameters
*   **GPIS Kernel:** Defines $\kappa(\mathbf{x}, \mathbf{x}')$ [S1, unofficial]. For stationary kernels where $\kappa(\mathbf{x}, \mathbf{x}') = \kappa(\mathbf{x} - \mathbf{x}')$, the gradient covariance simplifies to $\Sigma_{\mathbf{g}} = -(\nabla \nabla^T \kappa)(0)$ [S1, unofficial].
*   **Ray Step Size:** Not given in the sources.

### Edge Cases and Pitfalls
*   **Singular Covariance:** The conditioning formulas require $\sigma_f^2(\mathbf{x}) > 0$ [S1, unofficial]. If the field variance is zero, the conditional statistics are undefined [S1, unofficial].
*   **Non-Differentiable Paths:** The method assumes almost-surely continuously differentiable sample paths with simple zeros ($f(t)=0 \implies g(t) \neq 0$), which are standard sufficient conditions for the Kac-Rice formulas [S1, unofficial]. Without them, normals or crossing rates may be undefined and the crossing formulas need not apply [S1, unofficial].
*   **Local-Conditioning Approximation:** The LCA discards path history [S1, unofficial]. This approximation may be inaccurate in scenes with complex occlusion or high correlation lengths, where the probability of a crossing depends on previous empty space intervals [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. The method avoids the cost of sampling multiple realizations [S1, unofficial].
*   **Memory Complexity:** Not given in the sources. The method requires storing the GPIS kernel parameters and computing derivatives on the fly [S1, unofficial].
*   **Strengths:** Provides a deterministic, realization-free rendering of GPIS scenes [S1, unofficial]. Enables differentiable rendering with respect to GPIS parameters [S1, unofficial].
*   **Limitations:** The LCA approximation may not capture complex shadowing or multiple scattering effects accurately compared to explicit sampling [S1, unofficial]. The phase function derivation is non-trivial [S1, unofficial].
*   **When to Use:** When ensemble-averaged appearance is desired, or when differentiability with respect to the GPIS parameters is required [S1, unofficial].
*   **When Not to Use:** When specific realization details (e.g., sharp features of a single surface) are critical, or when the LCA approximation is known to be invalid for the scene statistics [S1, unofficial].

## Background
The method originates from the application of Kac-Rice formulas to Gaussian Process Implicit Surfaces (GPIS) for uncertainty-aware geometry processing [S1, unofficial]. It was developed to estimate the ensemble-averaged radiance of GPISes without explicit sampling, building on the work of Seyb et al. [2024] and Xu et al. [2025] [S1, unofficial]. The approach leverages the fact that a GPIS is a continuous Gaussian field, allowing the use of level-crossing statistics to derive transport coefficients [S1, unofficial].

## Sources
[S1] Gaussian Process Implicit Surfaces as Participating Media: Realization-Free Rendering from Level-Crossing Statistics, https://doi.org/10.48550/arxiv.2609.14695, fetched 2026-11-04 (unofficial)

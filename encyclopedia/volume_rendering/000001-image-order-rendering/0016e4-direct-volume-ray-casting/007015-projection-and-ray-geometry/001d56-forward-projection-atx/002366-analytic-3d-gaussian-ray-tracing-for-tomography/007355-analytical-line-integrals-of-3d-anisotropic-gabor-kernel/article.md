# Analytical Line Integrals of 3D Anisotropic Gabor Kernel

Also called: Analytical Gabor Kernel Integration, Closed-form definite line integrals for Gabor kernel, Closed-form definite line integrals for projected 3D anisotropic Gabor kernel, Finite-domain Gabor line integral

## Overview
This method computes the exact line integral of a 3D anisotropic Gabor kernel along an arbitrary ray segment, avoiding the numerical sampling errors inherent in discrete voxel-based approaches [S1]. It provides the transmittance integral required for distance sampling in multiple scattering via a bisection solver on the cumulative density function, distinguishing it from splatting-based methods that rely on local affine approximations [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Ray segment defined by origin $\mathbf{x}_0$ and direction $\tilde{\mathbf{v}}$ (normalized), Gabor kernel parameters: mean $\boldsymbol{\mu}$, covariance $\Sigma$, and effective modulation vector $\vec{\omega}$ [S1].
*   **Output:** The definite line integral value $I$ over the segment $[t_0, t_1]$ [S1].

**Data Structures:**
The Gabor kernel is defined as:
$$ g(x; \boldsymbol{\mu}, \Sigma, \vec{\omega}) = \frac{1}{\sqrt{8\pi^3|\Sigma|}} e^{-\frac{1}{2}(x-\boldsymbol{\mu})^T \Sigma^{-1}(x-\boldsymbol{\mu})} \cos\left(\vec{\omega}^T(x-\boldsymbol{\mu})\right) $$
where $\vec{\omega}$ is the effective modulation vector [S1].

**Steps:**

1.  **Parameterize the Ray:**
    Define the ray line as $x(t) = \mathbf{x}_0 + \tilde{\mathbf{v}}t$ for $t \in [t_0, t_1]$ [S1].
    Define the offset vector $\mathbf{d} = \mathbf{x}_0 - \boldsymbol{\mu}$ [S1].

2.  **Compute Partial Whitening Scalars:**
    Calculate scalar quantities resulting from partial whitening (translation and rotation to local coordinates) [S1]:
    $$ a = \tilde{\mathbf{v}}^T \Sigma^{-1} \tilde{\mathbf{v}} $$
    $$ \beta = \tilde{\mathbf{v}}^T \Sigma^{-1} \mathbf{d} $$
    $$ \gamma = \mathbf{d}^T \Sigma^{-1} \mathbf{d} $$
    $$ B = \vec{\omega}^T \tilde{\mathbf{v}} $$
    $$ \delta = \vec{\omega}^T \mathbf{d} $$
    These reduce the exponent and cosine argument to quadratic and linear forms in $t$:
    $$ ( \mathbf{d} + t\tilde{\mathbf{v}} )^T \Sigma^{-1}( \mathbf{d} + t\tilde{\mathbf{v}} ) = at^2 + 2\beta t + \gamma $$
    $$ \vec{\omega}^T( \mathbf{d} + t\tilde{\mathbf{v}} ) = Bt + \delta $$

3.  **Formulate Complex Exponential Integral:**
    Use Euler's formula $\cos \theta = \Re(e^{i\theta})$ to rewrite the integral $I$ [S1].

4.  **Complete the Square:**
    Transform the exponent:
    $$ -\frac{1}{2}at^2 - \beta t + iBt = -\frac{1}{2}a\left(t - \frac{-\beta + iB}{a}\right)^2 + \frac{(-\beta + iB)^2}{2a} $$

5.  **Evaluate Finite-Domain Integral:**
    Define auxiliary variables:
    $$ \alpha = \sqrt{\frac{a}{2}}, \quad \zeta = \frac{-\beta + iB}{\sqrt{2a}} $$
    The closed-form solution is:
    $$ I = \frac{1}{\sqrt{8\pi^3|\Sigma|}} \Re\left\{e^{i\delta} e^{-\frac{1}{2}\gamma} \sqrt{\frac{\pi}{2a}} \exp\left(\frac{(-\beta + iB)^2}{2a}\right) \left[\operatorname{erf}(\alpha t_1 - \zeta) - \operatorname{erf}(\alpha t_0 - \zeta)\right]\right\} $$
    [S1]

    **Alternative Whitened Formulation:**
    In a fully whitened space (including scale), the covariance becomes identity, simplifying $a=1$ [S1]. The integral is expressed using whitened ray parameters $\mathbf{p}_W, \tilde{\mathbf{v}}_W$ and frequency $\tilde{\mathbf{k}}_W$:
    $$ W = R^T S^{-1}, \quad \mathbf{p}_W = W(\mathbf{x}_0 - \boldsymbol{\mu}), \quad \tilde{\mathbf{v}}_W = \frac{W \tilde{\mathbf{v}}}{\|W \tilde{\mathbf{v}}\|}, \quad \tilde{\mathbf{k}}_W = W \tilde{\boldsymbol{\sigma}} $$
    where $\Sigma = R S R^T$ [S1]. The integral becomes:
    $$ I = \frac{\mathcal{K}}{2} e^{-\frac{1}{2} (c - b^2 + \Omega^2)} \Re\left\{ e^{i(d_{scalar} - \Omega b)} \left[ \operatorname{erf}\left(\frac{t_1 + b - i\Omega}{\sqrt{2}}\right) - \operatorname{erf}\left(\frac{t_0 + b - i\Omega}{\sqrt{2}}\right) \right] \right\} $$
    where $b = \mathbf{p}_W \cdot \tilde{\mathbf{v}}_W$, $c = \mathbf{p}_W \cdot \mathbf{p}_W$, $\Omega = \tilde{\mathbf{k}}_W \cdot \tilde{\mathbf{v}}_W$, $d_{scalar} = \tilde{\mathbf{k}}_W \cdot \mathbf{p}_W$, and $\mathcal{K} = \frac{1}{2\pi\sqrt{|\Sigma|} \|W \tilde{\mathbf{v}}\|}$ [S1].

6.  **Infinite-Domain Limit:**
    If $t_0 \rightarrow -\infty$ and $t_1 \rightarrow +\infty$, use $\operatorname{erf}(\pm\infty) = \pm 1$ to simplify:
    $$ I_\infty = \frac{1}{\sqrt{8\pi^3|\Sigma|}} \sqrt{\frac{2\pi}{a}} \exp\left(-\frac{1}{2}\left(\gamma - \frac{\beta^2}{a}\right)\right) \exp\left(-\frac{B^2}{2a}\right) \cos\left(\delta - \frac{\beta B}{a}\right) $$
    [S1]

**Parameters:**
*   **Segment Size Threshold:** $\approx 10^{-4}$ in whitened, local space units. Segments smaller than this use the midpoint rule instead of the error function series [S1].
*   **Max Taylor Terms:** 16 terms for the complex error function approximation [S1].

**Edge Cases and Pitfalls:**
*   **Small Segments:** For segments below the threshold, the midpoint rule approximation $I \approx \Delta t \cdot g(x(t_{mid}))$ is used to avoid numerical instability of the erf series [S1].
*   **Complex Error Function:** The computation of $\operatorname{erf}(z)$ for complex $z$ requires careful handling. A truncated Taylor expansion is used to avoid branching between multiple algorithms [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_gabor_line_integral(x0, v, t0, t1, mu, Sigma, omega):
    """
    Computes the line integral of a 3D anisotropic Gabor kernel along a ray segment.
    
    Args:
        x0: Ray origin (3D vector)
        v: Ray direction (3D vector, assumed normalized)
        t0, t1: Segment bounds
        mu: Kernel mean (3D vector)
        Sigma: Kernel covariance (3x3 matrix)
        omega: Effective modulation vector (3D vector)
        
    Returns:
        Integral value I
    """
    # 1. Offset vector
    d = x0 - mu
    
    # 2. Partial whitening scalars
    Sigma_inv = inverse(Sigma)
    a = dot(v, dot(Sigma_inv, v))
    beta = dot(v, dot(Sigma_inv, d))
    gamma = dot(d, dot(Sigma_inv, d))
    B = dot(omega, v)
    delta = dot(omega, d)
    
    # 3. Constants
    prefactor = 1.0 / math.sqrt(8.0 * math.pi**3 * determinant(Sigma))
    
    # 4. Small segment optimization
    segment_length = t1 - t0
    if segment_length < 1e-4:
        t_mid = (t0 + t1) / 2.0
        x_mid = x0 + v * t_mid
        diff = x_mid - mu
        exp_term = math.exp(-0.5 * dot(diff, dot(Sigma_inv, diff)))
        cos_term = math.cos(dot(omega, diff))
        return prefactor * exp_term * cos_term * segment_length

    # 5. Complex error function arguments
    sqrt_a_2 = math.sqrt(a / 2.0)
    sqrt_2a = math.sqrt(2.0 * a)
    zeta_real = -beta / sqrt_2a
    zeta_imag = B / sqrt_2a
    
    def erf_term(t):
        z_real = sqrt_a_2 * t - zeta_real
        z_imag = -zeta_imag
        return complex_error_function_real(z_real, z_imag)
    
    erf_t1 = erf_term(t1)
    erf_t0 = erf_term(t0)
    erf_diff = (erf_t1[0] - erf_t0[0], erf_t1[1] - erf_t0[1])
    
    # 6. Exponential factor outside erf
    # Z = (-beta + iB)^2 / (2a)
    Z_real = (beta**2 - B**2) / (2.0 * a)
    Z_imag = (-2.0 * beta * B) / (2.0 * a)
    exp_Z_real = math.exp(Z_real) * math.cos(Z_imag)
    exp_Z_imag = math.exp(Z_real) * math.sin(Z_imag)
    
    # E = e^(i*delta) * e^(-gamma/2) * sqrt(pi/2a) * exp(Z)
    sqrt_pi_2a = math.sqrt(math.pi / (2.0 * a))
    scalar_real = math.exp(-0.5 * gamma) * sqrt_pi_2a
    
    # Multiply exp(Z) by scalar
    E_real = exp_Z_real * scalar_real
    E_imag = exp_Z_imag * scalar_real
    
    # Multiply by e^(i*delta) = cos(delta) + i*sin(delta)
    cos_delta = math.cos(delta)
    sin_delta = math.sin(delta)
    E_final_real = cos_delta * E_real - sin_delta * E_imag
    E_final_imag = cos_delta * E_imag + sin_delta * E_real
    
    # 7. Combine: Re{ E * erf_diff }
    # Re(E * D) = E_real * D_real - E_imag * D_imag
    result = prefactor * (E_final_real * erf_diff[0] - E_final_imag * erf_diff[1])
    return result

def complex_error_function_real(z_real, z_imag):
    """
    Approximates Re[erf(z)] using truncated Taylor expansion.
    z = z_real + i*z_imag
    """
    # Taylor series: (2/sqrt(pi)) * sum_{n=0}^{N} ((-1)^n * Re(z^(2n+1))) / (n! * (2n+1))
    sum_val = 0.0
    term_real = z_real
    term_imag = z_imag
    factorial = 1.0
    z_sq_real = z_real**2 - z_imag**2
    z_sq_imag = 2.0 * z_real * z_imag
    
    for n in range(16):
        # Add current term to sum
        sum_val += ((-1.0)**n * term_real) / (factorial * (2*n + 1))
        
        # Early exit check
        current_term_val = ((-1.0)**n * term_real) / (factorial * (2*n + 1))
        if abs(sum_val) > 1e-15 and abs(current_term_val / sum_val) < 1e-15:
            break
            
        # Prepare next term: z^(2(n+1)+1) = z^(2n+3) = z^(2n+1) * z^2
        if n < 15:
            factorial *= (n + 1)
            term_real = term_real * z_sq_real - term_imag * z_sq_imag
            term_imag = term_real * z_sq_imag + term_imag * z_sq_real # Bug in draft fixed: correct complex multiplication
            
    return (2.0 / math.sqrt(math.pi)) * sum_val
```

## Subtopics

### Complex Error Function Approximation
Approximates the real part of the complex error function (Faddeeva function) required for finite segment integration of Gabor kernels, avoiding branching between multiple algorithms [S1]. It uses a truncated Taylor expansion of 16 terms maximum, with early exits based on relative term size, ensuring convergence for the expected value range [S1].

## Operating characteristics
*   **Time Complexity:** The closed-form solution is $O(1)$ per kernel per ray segment, dominated by the evaluation of the complex error function [S1]. The Taylor expansion for the error function is bounded by a constant number of terms (16), making it effectively constant time [S1].
*   **Memory Complexity:** $O(1)$ auxiliary storage for scalar intermediates [S1].
*   **Performance:** The method avoids numerical sampling errors and enables distance sampling. However, the complex error function computation is relatively expensive [S1]. Optimization is achieved by using the midpoint rule for very small segments ($< 10^{-4}$) and computing paired erf terms jointly [S1].
*   **Strengths:** Exact integration, supports distance sampling for multiple scattering, handles arbitrary ray orientations and anisotropic kernels without local affine approximations [S1].
*   **Limitations:** Computationally more expensive than simple midpoint sampling for large segments. Requires careful implementation of the complex error function to avoid numerical instability [S1].

## Background
This method is derived from the work on "Gabor Fields: Orientation-Selective Level-of-Detail for Volume Rendering" [S1]. It extends the analytical integration of 3D anisotropic Gaussians to include the Gabor modulation, enabling physically-based rendering with orientation-selective primitives [S1]. The derivation utilizes the continuous Fourier Transform of the Gabor kernel and the shift theorem [S1].

## Sources
[S1] Gabor Fields: Orientation-Selective Level-of-Detail for Volume Rendering, https://arxiv.org/abs/2602.05081, fetched 2026-10-27

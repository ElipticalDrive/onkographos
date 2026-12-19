# Analytic Multiple Scattering Model

Also called: Legendre Polynomial Expansion for Multiple Scattering, Spherical RTE Solution

## Overview
The Analytic Multiple Scattering Model computes the total radiance in a spherical participating medium surrounding a point light source by solving the spherical Radiative Transfer Equation (RTE) [S1, unofficial]. It differs from plane-parallel approximations by providing a direct solution for total intensity without separating reduced and diffuse components, and uses Legendre polynomial expansions rather than spherical harmonics to exploit spherical symmetry [S1, unofficial].

## How it works
**Inputs:**
*   $T$: Optical thickness ($T = \sigma R$, where $\sigma$ is extinction coefficient and $R$ is distance) [S1, unofficial].
*   $q$: Forward scattering parameter for the Henyey-Greenstein phase function ($q \in [0, 1]$) [S1, unofficial].
*   $W_0$: Single scattering albedo (ratio of scattering to extinction coefficient). Default assumption is $W_0=1$ (purely scattering) [S1, unofficial].
*   $I_0$: Radiant intensity of the point source [S1, unofficial].
*   $N$: Number of terms in the series expansion.

**Outputs:**
*   $I(T, \mu)$: Total radiance at optical thickness $T$ and direction cosine $\mu = \cos \theta$ [S1, unofficial].

**Data Structures:**
*   Legendre Polynomials $L_k(\mu)$: Evaluated recursively using standard three-term recurrence [G].
*   Coefficients $\alpha_m, \beta_m$: Precomputed based on $m$ and $q$ [S1, unofficial].

**Steps:**

1.  **Define Phase Function Expansion:**
    The phase function $P(\cos \alpha)$ is expanded using Legendre polynomials $L_k$:
    $$ P(\cos \alpha) = \sum_{k=0}^{\infty} W_k L_k(\cos \alpha) $$
    For the Henyey-Greenstein phase function:
    $$ P(\cos \alpha) = \frac{1 - q^2}{(1 + q^2 - 2q \cos \alpha)^{3/2}} $$
    The coefficients are:
    $$ W_k = (2k+1)q^k, \quad k \geq 1 $$
    $$ W_0 = 1 \quad (\text{if } W_0=1) $$
    The azimuthally averaged phase function $P^{(0)}$ is:
    $$ P^{(0)}(\mu, \mu') = \sum_{k=0}^{\infty} W_k L_k(\mu) L_k(\mu') $$
    [S1, unofficial]

2.  **Compute ODE Parameters:**
    For each term $m \geq 1$, compute:
    $$ \alpha_m = m + 1 $$
    $$ \beta_m = \frac{2m+1}{m} \left( 1 - \frac{W_{m-1}}{2m-1} \right) $$
    [S1, unofficial]

3.  **Compute Temporal Decay Functions:**
    For each $m \geq 1$, compute $g_m(T)$:
    $$ g_m(T) = I_0 e^{-\beta_m T - \alpha_m \log T} $$
    Set $g_0(T) = 0$.
    [S1, unofficial]

4.  **Superpose Solutions:**
    The total radiance is the sum:
    $$ I(T, \mu) = \sum_{m=0}^{\infty} (g_m(T) + g_{m+1}(T)) L_m(\mu) $$
    [S1, unofficial]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def legendre_polynomial(k, mu):
    """Compute Legendre polynomial L_k(mu) using standard recurrence [G]."""
    if k == 0:
        return 1.0
    if k == 1:
        return mu
    
    l_prev2 = 1.0  # L_0
    l_prev1 = mu   # L_1
    
    for i in range(2, k + 1):
        l_curr = ((2 * i - 1) * mu * l_prev1 - (i - 1) * l_prev2) / i
        l_prev2 = l_prev1
        l_prev1 = l_curr
        
    return l_prev1

def analytic_multiple_scattering(T, q, I0, num_terms):
    """
    Compute radiance I(T, mu) for a given mu using the analytic multiple scattering model.
    
    Args:
        T: Optical thickness (T > 1 required for convergence).
        q: Forward scattering parameter (0 <= q <= 1).
        I0: Radiant intensity of the point source.
        num_terms: Number of terms N in the series expansion.
        
    Returns:
        Function of mu: lambda mu: I(T, mu)
    """
    def get_W(k):
        """Return W_k coefficient. W_0 is albedo (default 1), W_k = (2k+1)q^k for k>=1 [S1, unofficial]."""
        if k == 0:
            return 1.0
        return (2 * k + 1) * (q ** k)

    # Precompute g_m values
    # g_m(T) = I0 * exp(-beta_m * T - alpha_m * log(T))
    # alpha_m = m + 1
    # beta_m = ((2m+1)/m) * (1 - W_{m-1} / (2m-1))
    # g_0 = 0 [S1, unofficial]
    
    g = [0.0] * (num_terms + 2)
    g[0] = 0.0
    
    for m in range(1, num_terms + 2):
        alpha_m = m + 1
        w_prev = get_W(m - 1)
        beta_m = (2 * m + 1) / m * (1 - w_prev / (2 * m - 1))
        
        exponent = -beta_m * T - alpha_m * math.log(T)
        g[m] = I0 * math.exp(exponent)

    def radiance(mu):
        total = 0.0
        for m in range(num_terms + 1):
            # Term: (g_m + g_{m+1}) * L_m(mu) [S1, unofficial]
            gm = g[m]
            gm1 = g[m + 1] if m + 1 < len(g) else 0.0
            lm = legendre_polynomial(m, mu)
            total += (gm + gm1) * lm
        return total

    return radiance
```

**Edge Cases and Pitfalls:**
*   **Convergence:** The series converges only for $T > 1$. For $T \leq 1$, $g_m$ does not decrease with $m$, causing divergence. Use single scattering approximation for $T \leq 1$ [S1, unofficial].
*   **Ringing:** Using a small number of terms for narrow/peaked PSFs (small $T$, high $q$) produces ringing effects [S1, unofficial].
*   **Normalization:** Flux can be arbitrarily large due to $T^2$ in the denominator. Fix by setting $c_m = \sigma^2$ or normalizing max intensity to 1 [S1, unofficial].
*   **High Anisotropy:** For $q$ close to 1 and $T \approx 1.02$, approx 200 terms are needed [S1, unofficial].

## Operating characteristics
*   **Complexity:** Not given in the sources.
*   **Performance:** For $T > 2$, fewer than 10 terms ($m < 10$) are needed for accuracy (< 0.1% deviation from 500 terms) [S1, unofficial]. For $T \approx 1.02$ and high anisotropy ($q \approx 1$), approx 200 terms are needed [S1, unofficial].
*   **Strengths:** Analytic solution avoids numerical integration errors; handles both isotropic and anisotropic scattering; valid for absorbing and purely scattering media [S1, unofficial].
*   **Limitations:** Diverges for $T \leq 1$; requires many terms for high anisotropy and small optical thickness; ringing artifacts possible with truncated series [S1, unofficial].
*   **When to use:** Spherical media with point sources where $T > 1$ and moderate anisotropy [S1, unofficial].
*   **When not to use:** Plane-parallel geometries, $T \leq 1$, or extremely high anisotropy with small $T$ without sufficient terms [S1, unofficial].

## Background
The method presents a mathematical derivation for solving the spherical RTE using Legendre polynomials [S1, unofficial]. It builds on Chandrasekhar's work [Chandrasekhar 1960] and Ishimaru's [Ishimaru 1978] for spherical RTE [S1, unofficial]. Unlike previous methods using spherical harmonics for isotropic phase functions [Marshak 1947; Elliott 1955], this method uses Legendre polynomials, which is sufficient for spherical symmetry and simplifies the math via $P^{(0)}$ expansion [S1, unofficial]. It obtains total intensity directly without separating reduced and diffuse intensity, unlike plane-parallel RTE solutions [S1, unofficial].

## Sources
[S1] Analytic Rendering of Multiple Scattering in Participating ..., https://www.cs.cmu.edu/~ILIM/publications/PDFs/NRN-TR04.pdf, fetched 2026-10-29 (unofficial)

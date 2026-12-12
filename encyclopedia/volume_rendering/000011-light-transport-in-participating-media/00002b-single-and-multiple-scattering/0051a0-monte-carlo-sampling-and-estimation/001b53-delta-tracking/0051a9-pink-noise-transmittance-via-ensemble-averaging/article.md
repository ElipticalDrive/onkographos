# Pink Noise Transmittance via Ensemble Averaging

Also called: Delta Tracking for Pink Noise, Stochastic Delta Tracking

## Overview
This method computes the macroscopic transmittance of participating media characterized by 1/f (pink) fractal noise by interpreting the non-exponential transmittance as an ensemble average of random homogeneous realizations [S1]. It builds on [Delta tracking](985-delta-tracking.md) and differs from [Ratio Tracking with Null Interactions](1044-ratio-tracking-with-null-interactions.md) and [Woodcock Tracking with Variable Majorants](1084-woodcock-tracking-with-variable-majorants.md) by explicitly exploiting the scale-invariant property of pink noise to enable unbiased delta tracking for non-exponential media [S1].

## How it works
**Inputs and Outputs**
- Input: Ray segment length $t$, noise color parameter $\beta$ (must be 1 for pink noise), and distribution parameters for the extinction coefficient $\bar{\sigma}_\mu$ [S1].
- Output: Estimated transmittance $f_{\text{pink}}(t)$ or a sampled free-flight distance [S1].

**Data Structures**
- Distribution parameters for the probability density function (PDF) of the extinction coefficient $\bar{\sigma}_\mu$ [S1].

**Numbered Steps**
1. Sample a scale factor $\bar{\sigma}_\mu$ from the distribution $pdf(\bar{\sigma}_\mu)$ [S1].
2. Multiply the macroscopic density by this factor [S1].
3. Compute the classical transmittance (or free-flight distance) through the resulting homogeneous medium using any existing unbiased distance sampling algorithm [S1].

**Formulas**
The macroscopic transmittance for pink noise is the characteristic function of the extinction coefficient distribution [S1]:
$$ f_{\text{pink}}(t) = \int_0^\infty e^{-t\bar{\sigma}_\mu} \text{pdf}(\bar{\sigma}_\mu) \, d\bar{\sigma}_\mu = \varphi_{\bar{\sigma}_\mu}(t) $$
The Monte Carlo approximation using $N$ samples is [S1]:
$$ f_{\text{pink}}(t) \approx \frac{1}{N} \sum_{i=1}^{N} e^{-t\bar{\sigma}_{\mu_i}} $$
where $\bar{\sigma}_{\mu_i}$ are drawn proportional to $pdf(\bar{\sigma}_\mu)$ [S1].
For a Gamma distributed pink noise medium, the PDF is $\text{pdf}(\bar{\sigma}_\mu) \propto \Gamma(\alpha, \alpha)$, and the analytical transmittance is $f(t) = (1 + t/\alpha)^{-\alpha}$ [S1].

**Parameters**
- $\beta$: Noise color parameter. Must be 1 for pink noise [S1].
- $N$: Number of ensemble samples. Not given in the sources.
- Distribution parameters: Specific to the heterogeneity model. For Gamma pink noise, $\alpha = C^{-\beta-1}$ where $C$ is a constant related to variance [S1].

**Edge Cases and Pitfalls**
- **Non-Pink Noise**: The method is restricted to media characterized by 1/f (pink) fractal noise ($\beta=1$) [S1]. Other noise colors, such as blue noise ($\beta=-1$), do not exhibit the scale-invariant property where $pdf(\sigma_\mu)$ is independent of $t$, making this ensemble averaging approach invalid [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def pink_noise_transmittance(t, beta, alpha, N):
    """
    Estimate transmittance for pink noise media using ensemble averaging.
    Args:
        t: Distance along the ray.
        beta: Noise color parameter (must be 1 for pink noise).
        alpha: Shape parameter for the Gamma distribution of the extinction coefficient.
        N: Number of Monte Carlo samples.
    Returns:
        Estimated transmittance.
    """
    if beta != 1:
        raise ValueError("Method restricted to pink noise (beta=1).") # [G]
    total_transmittance = 0.0
    for _ in range(N):
        # Step 1: Sample scale factor from pdf(σµ)
        sigma_mu = random.gammavariate(alpha, 1.0) # [G]
        # Step 2 & 3: Multiply density by factor and compute classical transmittance
        # Classical transmittance for homogeneous medium: exp(-t * σµ)
        total_transmittance += math.exp(-t * sigma_mu)
    return total_transmittance / N
```

## Operating characteristics
- **Time Complexity**: $O(N)$ per ray segment, where $N$ is the number of ensemble samples [S1]. In a cloud with Gamma distributed pink noise, delta tracking rendered 23x faster than regular tracking while maintaining comparable noise levels and unbiased results [S1].
- **Memory Complexity**: Not given in the sources.
- **Strengths**: Unbiased estimation for non-exponential media; leverages efficient delta tracking algorithms; 23x speedup over regular tracking in tested scenarios [S1].
- **Limitations**: Restricted to pink noise ($\beta=1$); requires sampling from the extinction coefficient distribution; performance depends on $N$ for noise reduction [S1].
- **When to Use**: When rendering participating media with 1/f fractal noise characteristics and unbiased results are required [S1].
- **When Not to Use**: For media with other noise colors (e.g., blue noise) or when exponential transmittance is sufficient [S1].

## Background
Originated in the paper "A radiative transfer framework for non-exponential media" (2019) [S1]. The method exploits the scale-invariant property of pink noise ($\beta=1$) where the distribution of extinction coefficients is independent of distance, allowing the macroscopic transmittance to be expressed as the characteristic function of the extinction coefficient distribution [S1]. This enables the use of classical delta tracking, which typically requires exponential transmittance, for a subclass of non-exponential media [S1].

## Sources
[S1] A radiative transfer framework for non-exponential media, https://doi.org/10.1145/3272127.3275103, fetched 2026-11-08

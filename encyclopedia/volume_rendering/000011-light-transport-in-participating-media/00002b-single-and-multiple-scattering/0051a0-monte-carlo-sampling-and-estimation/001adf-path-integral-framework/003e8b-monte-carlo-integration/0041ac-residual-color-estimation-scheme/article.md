# Residual Color Estimation Scheme

Also called: Bias-reducing Monte Carlo estimator, Residual Fourier coefficient estimation

## Overview
The Residual Color Estimation Scheme is a Monte Carlo integration technique designed to reduce estimation bias in Fourier coefficient calculation caused by nonuniform sampling [S1]. It sets itself apart from the standard [Monte Carlo Integration](9784-monte-carlo-integration.md) by explicitly subtracting the estimated direct current (DC) component from the signal before integration, and from the [Monte Carlo Estimator of Edge Integrals](10285-monte-carlo-estimator-of-edge-integrals.md) by focusing on spectral coefficient bias rather than edge integral estimation [S1].

## How it works
**Inputs and Outputs**
- Input: A signal function $f(x)$, a set of $T$ nonuniformly sampled points $\{x_t\}_{t=1}^T$, and a maximum degree $k_{max}$ [S1].
- Output: An array of estimated Fourier coefficients $\hat{a}_1, \dots, \hat{a}_{k_{max}}$ [S1].

**Data Structures**
- Sample points: Array of size $T$ containing $x_t$ [G].
- Estimated DC component: Scalar $\hat{A}_0$ [S1].
- Estimated coefficients: Array of size $k_{max} + 1$ containing $\hat{a}_n$ for $n = 1 \dots k_{max}$ [S1].

**Formulas**
The standard Monte Carlo estimator for the $k$-th Fourier coefficient $a_k$ is biased under nonuniform sampling due to leakage from the DC component $A_0$ [S1]:
$$ \hat{a}_k = \frac{1}{T} \sum_{t=1}^{T} f(x_t) \cos(k x_t) $$
The residual scheme subtracts the DC component $A_0$ from the signal before integration [S1]:
$$ a_k = \frac{1}{\pi} \int_{-\pi}^{\pi} (f(x) - A_0) \cos(kx) dx $$
Since $A_0$ is unknown, it is first estimated using the Monte Carlo method [S1]:
$$ \hat{A}_0 = \frac{1}{T} \sum_{t=1}^{T} f(x_t) $$
The final residual estimator substitutes $\hat{A}_0$ for $A_0$ [S1]:
$$ \hat{a}'_k = \frac{1}{T} \sum_{t=1}^{T} (f(x_t) - \hat{A}_0) \cos(k x_t) $$

**Parameters**
- $T$: Number of samples. Typical values in experiments: 10, 20, ..., 100 [S1].
- $k_{max}$: Maximum degree of the Fourier series or spherical harmonics. Typical value: 3 [S1].

**Steps**
1. Estimate the DC component $\hat{A}_0$ by averaging the signal values at all $T$ samples: $\hat{A}_0 = \frac{1}{T} \sum_{t=1}^{T} f(x_t)$ [S1].
2. For each target coefficient $k = 1 \dots k_{max}$, compute the residual estimate by subtracting the estimated DC component and previously estimated frequency components from the signal before summation [S1].
3. Iterative Refinement: If estimating multiple coefficients, perform estimation iteratively [S1]. In round 1, subtract components $1$ to $k-1$ when estimating $a_k$ [S1]. In subsequent rounds, subtract all other estimated components until the difference between adjacent rounds is small enough [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def residual_color_estimation(f, samples, k_max, tolerance=1e-6, max_iterations=5):
    """
    Estimate Fourier coefficients a_1 ... a_k_max using residual color estimation.
    
    Args:
        f: Callable function f(x).
        samples: List of T sample points x_t.
        k_max: Maximum degree of Fourier series.
        tolerance: Convergence threshold for iterative refinement.
        max_iterations: Maximum number of refinement rounds.
        
    Returns:
        List of estimated coefficients [0.0, a_1, ..., a_k_max].
    """
    T = len(samples)
    f_values = [f(x) for x in samples]
    
    # Step 1: Estimate DC component
    A0_hat = sum(f_values) / T
    
    # Initialize coefficient storage (index 0 unused)
    coeffs = [0.0] * (k_max + 1)
    
    # Step 2 & 3: Iterative estimation of coefficients 1 to k_max
    for iteration in range(1, max_iterations + 1):
        coeffs_prev = coeffs.copy()
        
        for k in range(1, k_max + 1):
            residual_sum = 0.0
            for t in range(T):
                signal_val = f_values[t] - A0_hat
                # Subtract other frequency components
                for n in range(1, k_max + 1):
                    if n == k:
                        continue
                    # Round 1: only subtract components 1 to k-1
                    # Subsequent rounds: subtract all other components
                    if iteration == 1 and n >= k:
                        continue
                    signal_val -= coeffs[n] * math.cos(n * samples[t])
                residual_sum += signal_val * math.cos(k * samples[t])
            coeffs[k] = residual_sum / T
            
        # Check convergence
        max_diff = max(abs(coeffs[k] - coeffs_prev[k]) for k in range(1, k_max + 1))
        if max_diff < tolerance:
            break
            
    return coeffs
```

**Edge Cases and Pitfalls**
- If $A_0$ is not subtracted, nonuniform sampling causes the positive and negative values of the DC term to not cancel out, leading to a bias proportional to the magnitude of $A_0$ [S1].
- The method assumes the signal can be decomposed into Fourier components. For spherical harmonics, the same scheme applies due to orthogonal completeness [S1].
- Sparse sampling ($T=10$) still yields robust results, unlike Least Squares which degrades sharply [S1].

## Operating characteristics
**Time and Memory Complexity**
- Time: The method adds one pass over the samples to compute $\hat{A}_0$ and one pass for the coefficient estimation [S1]. On an Intel i7-9700 CPU with $T=100$, the cost is $1.196 \times 10^{-4}$ s for Residual Method vs $0.978 \times 10^{-4}$ s for Original Monte Carlo [S1].
- Memory: Not given in the sources.

**Measured Performance**
- On an Intel i7-9700 CPU with $T=100$ samples: Residual Method: $1.196 \times 10^{-4}$ s, Least Squares: $1.052 \times 10^{-4}$ s, Original Monte Carlo: $0.978 \times 10^{-4}$ s [S1].
- The method effectively reduces estimation biases with acceptable computational overhead [S1].

**Strengths and Limitations**
- Strengths: Eliminates bias from the DC component $A_0$ under nonuniform sampling [S1]. Maintains robustness under sparse sampling (e.g., $T=10$), whereas Least Squares degrades sharply [S1].
- Limitations: Slightly higher computational cost than standard Monte Carlo [S1]. Performance depends on the accuracy of $\hat{A}_0$ [G].

**When to Use**
- Use when sampling is nonuniform and bias from the DC component is significant [S1].
- Use when sparse sampling is present, as it outperforms Least Squares methods [S1].

**When Not to Use**
- Avoid if computational budget is extremely tight and bias is negligible (use standard Monte Carlo) [G].
- Avoid if uniform sampling is guaranteed and bias is not a concern [G].

## Background
The Residual Color Estimation Scheme was introduced to reduce estimation bias in Fourier coefficient calculation caused by nonuniform sampling [S1]. It addresses the issue that standard Monte Carlo integration of Fourier coefficients suffers from bias when sampling is nonuniform, particularly due to the leakage from the DC component [S1]. The scheme also applies to spherical harmonics due to their orthogonal completeness [S1].

## Sources
[S1] Reducing Shape-Radiance Ambiguity in Radiance Fields with a Closed-Form Color Estimation Method, https://doi.org/10.52202/075280-2570, fetched 2026-10-26

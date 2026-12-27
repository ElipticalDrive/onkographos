# Embedded Error Norm Calculation

Also called: ODE Error Norm, RMS Error Scaling

## Overview
Embedded Error Norm Calculation computes a scalar error metric from a vector of local truncation errors and the current solution state, enabling adaptive step size control in ray marching [S1, unofficial]. It relies on the numerical integration error rather than field derivatives, differing from [Data-Dependent Error Metric for Scalar Fields](6981-data-dependent-error-metric-for-scalar-fields.md), and provides a tolerance-based acceptance criterion rather than a heuristic decay schedule like [Stepsize Annealing](7542-stepsize-annealing.md) [G].

## How it works
**Inputs:**
- `err`: Vector of local error estimates (e.g., difference between two integration orders).
- `y`: Vector of the current solution state (e.g., accumulated opacity, transmittance, or position).
- `rtol`: Relative tolerance (scalar).
- `atol`: Absolute tolerance (scalar).

**Outputs:**
- `norm`: A scalar error value representing the weighted magnitude of `err`.

**Data Structures:**
- `err`: Array of floats, length $N$ (number of components).
- `y`: Array of floats, length $N$.
- `rtol`, `atol`: Floats.

**Steps:**
1. Compute the scale factor:
   $$ s = \text{atol} + \text{rtol} $$
2. Compute the weighted error for each component:
   $$ e_i = \frac{|err_i|}{s} $$
3. Compute the RMS norm of the weighted errors:
   $$ \text{norm} = \sqrt{\frac{1}{N} \sum_{i=1}^{N} e_i^2} $$

**Parameters:**
- `rtol`: Typical value $10^{-6}$ [S1, unofficial].
- `atol`: Typical value $0$ [S1, unofficial].

**Edge Cases:**
- If $s = 0$ (both `atol` and `rtol` are zero), the division is undefined. In practice, if $s=0$, the ratio is treated as $1.0$ when $err_i \neq 0$ to prevent NaN propagation [G].
- For single-component fields ($N=1$), the norm collapses to $|err| / s$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def embedded_error_norm(err: list[float], y: list[float], rtol: float, atol: float) -> float:
    n = len(err)
    if n == 0:
        return 0.0
    
    scale = atol + rtol
    sum_sq = 0.0
    
    for i in range(n):
        if scale == 0.0:
            weighted_err = 1.0 if err[i] != 0.0 else 0.0
        else:
            weighted_err = abs(err[i]) / scale
            
        sum_sq += weighted_err * weighted_err
        
    return (sum_sq / n) ** 0.5
```

## Subtopics

### Error Bound for Approximated Opacity
This variant provides a theoretical upper bound on the error of approximated opacity $\hat{O}$ in volume rendering, derived from Lipschitz continuity of the density field [S2, unofficial]. The bound is given by $|O(t) - \hat{O}(t)| \leq \exp(-\hat{R}(t)) \left( \exp(\hat{E}(t)) - 1 \right)$, where $\hat{E}(t) = \frac{\alpha}{4\beta} \left( \sum_{i=1}^{k-1} \delta_i^2 e^{-\frac{d_i^*}{\beta}} + (t - t_k)^2 e^{-\frac{d_k^*}{\beta}} \right)$ [S2, unofficial]. It is used when rigorous error guarantees are required rather than heuristic ODE norms [G]. This method is chosen when the density field $\sigma$ is known to be Lipschitz continuous with constant $\alpha/\beta$, and step sizes $\delta_i$ and distances $d_i^*$ are available [S2, unofficial]. It differs from the standard ODE norm by providing a worst-case bound rather than an estimate based on step differences [G].

## Operating characteristics
- **Time Complexity:** $O(N)$, where $N$ is the number of components in the error vector [G].
- **Memory Complexity:** $O(1)$ auxiliary space [G].
- **Strengths:** Simple, robust, and widely applicable to any adaptive integration scheme. The RMS scaling ensures that errors in different components are balanced according to their physical significance (via `rtol` and `atol`) [G].
- **Limitations:** Requires the error vector `err` to be computed by a higher-order method or difference estimator. Does not account for spatial coherence or field smoothness directly (unlike [Data-Dependent Error Metric for Scalar Fields](6981-data-dependent-error-metric-for-scalar-fields.md)) [G].
- **When to use:** When integrating coupled ODEs in ray marching (e.g., position, opacity, transmittance) and a tolerance-based step acceptance is desired [G].
- **When not to use:** When the field has known smoothness properties that can be exploited for tighter bounds (use Error Bound for Approximated Opacity) or when heuristic step size adjustment is sufficient [G].

## Background
The Embedded Error Norm Calculation is a standard technique in numerical analysis for Ordinary Differential Equations (ODEs), particularly in Runge-Kutta methods where local error is estimated by comparing two approximations of different orders [G]. It is applied in volume rendering ray marching to provide a rigorous criterion for adaptive step size selection [S1, unofficial]. The theoretical error bound for opacity approximation, which serves as an alternative rigorous metric, was derived in the context of volume rendering neural implicit surfaces [S2, unofficial].

## Sources
[S1] rusaitis/webpic, https://github.com/rusaitis/webpic, fetched 2026-10-27 (unofficial)
[S2] Volume Rendering of Neural Implicit Surfaces, https://doi.org/10.48550/arxiv.2106.12052, fetched 2026-10-26 (unofficial)

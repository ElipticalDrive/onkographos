# First-Passage Probability Derivation


## Overview
This method computes the probability that a ray intersects a surface within a discrete interval $(t_i, t_{i+1}]$ by modeling the Signed Distance Field (SDF) along the ray as a stochastic process [S1, unofficial]. It solves the problem of deriving the first-passage-time distribution $f_{H_r}$ for the ray-surface intersection, which reformulates SDF-based volume rendering as a mixture distribution rather than using local attenuation coefficients [S1, unofficial]. It sets itself apart from standard SDF rendering by explicitly modeling zero-crossing events, including cases where the ray enters and exits the surface within a single interval [S1, unofficial].

## How it works
**Inputs:**
*   Ray parameterization $t$.
*   Stochastic SDF process $S(t)$, modeled as a martingale $M(t)$ with time change $\Theta(t)$ [S1, unofficial].
*   Discrete sampling points $t_0, t_1, \dots, t_N$ along the ray [S1, unofficial].
*   Observed SDF values $s_i = S(t_i)$ at these points (or their posterior distributions) [S1, unofficial].
*   Transition kernel parameters $\mu_{i+1|i}$ (mean) and $\sigma_{i+1|i}^2$ (variance) for $S_{i+1}$ given $S_i$ [S1, unofficial].
*   Scaling factor $\Psi_i = \Psi(t_i, t_{i+1})$ [S1, unofficial].

**Outputs:**
*   First-passage probability $P(t_i < H \leq t_{i+1})$ for each interval [S1, unofficial].
*   Survival probability $P(\mathcal{A}_i)$ (no intersection up to $t_i$) [S1, unofficial].

**Data Structures:**
*   **Interval State:** For each interval $i$, store $s_i$, $\mu_{i+1|i}$, $\sigma_{i+1|i}^2$, $\Psi_i$, and $\Omega_i$ [S1, unofficial].
*   **Survival Accumulator:** A scalar $P(\mathcal{A}_i)$ initialized to $P(\mathcal{A}_0) = 1$ [S1, unofficial].

**Definitions:**
*   $\mathcal{A}_i$: Event that the ray has not intersected the surface by $t_i$ ($\inf_{t \in (0, t_i]} S(t) > 0$) [S1, unofficial].
*   $\mathcal{B}_i$: Event that the ray intersects the surface at least once in $(t_i, t_{i+1}]$ ($\inf_{t \in (t_i, t_{i+1}]} S(t) \leq 0$) [S1, unofficial].
*   $\mathcal{B}_i^\downarrow$: Downward crossing event where $S(t_{i+1}) \leq 0$ [S1, unofficial].
*   $\mathcal{B}_i^\uparrow$: Up-down crossing event where the ray enters and exits the surface in $(t_i, t_{i+1}]$, i.e., $\inf S(t) \leq 0$ and $S(t_{i+1}) > 0$ [S1, unofficial].
*   $\Phi(x; \mu, \sigma^2)$: Cumulative Distribution Function (CDF) of a Gaussian with mean $\mu$ and variance $\sigma^2$ [S1, unofficial].
*   $\varphi(x; \mu, \sigma^2)$: Probability Density Function (PDF) of a Gaussian [S1, unofficial].
*   $\Omega_i$: Quadratic variation of the martingale $M(t)$ over $[t_i, t_{i+1}]$, defined as $\Omega_i = \int_{t_i}^{t_{i+1}} \Psi(s, t_i)^2 \tau(s)^2 ds$ [S1, unofficial].
*   $\Theta(t) = \int_{t_i}^t \Psi(s, t_i)^2 \tau(s)^2 ds$ [S1, unofficial].

**Numbered Steps:**

1.  **Initialize Survival Probability:**
    Set $P(\mathcal{A}_0) = 1$ [S1, unofficial].

2.  **Iterate over intervals $i = 0$ to $N-1$:**
    
    2.1. **Compute Downward Crossing Probability $P(\mathcal{B}_i^\downarrow | s_i)$:**
    Using the transition kernel CDF:
    $$ P(\mathcal{B}_i^\downarrow | s_i) = \Phi(0; \mu_{i+1|i}, \sigma_{i+1|i}^2) $$ [S1, unofficial]
    
    2.2. **Compute Up-Down Crossing Probability $P(\mathcal{B}_i^\uparrow | s_i)$:**
    This requires integrating over possible endpoint values $s_{i+1} > 0$:
    $$ P(\mathcal{B}_i^\uparrow | s_i) = \int_0^\infty P(\mathcal{B}_i^\uparrow | s_i, s_{i+1}) f_{S_{i+1}|S_i}(s_{i+1} | s_i) ds_{i+1} $$ [S1, unofficial]
    
    2.2.1. **Approximate Conditional Up-Down Probability $P(\mathcal{B}_i^\uparrow | s_i, s_{i+1})$:**
    Using the Reflection Principle on the Brownian bridge approximation:
    $$ P(\mathcal{B}_i^\uparrow | s_i, s_{i+1}) \approx \mathbf{1}(s_{i+1} > 0) \exp\left(-\frac{2s_i s_{i+1}}{\Omega_i \Psi_i}\right) $$ [S1, unofficial]
    where $\mathbf{1}(\cdot)$ is the indicator function [S1, unofficial].
    
    2.2.2. **Evaluate the Integral:**
    Substitute the approximation into the integral. Let $k = 2\Omega_i^{-1} \Psi_i^{-1} s_i$. The integral becomes:
    $$ P(\mathcal{B}_i^\uparrow | s_i) \approx \int_0^\infty \exp(-k s_{i+1}) \varphi(s_{i+1}; \mu_{i+1|i}, \sigma_{i+1|i}^2) ds_{i+1} $$
    This integral has a closed-form solution:
    $$ P(\mathcal{B}_i^\uparrow | s_i) \approx \exp\left(\frac{1}{2}\sigma_{i+1|i}^2 k^2 - \mu_{i+1|i} k\right) \Phi\left(\frac{\mu_{i+1|i} - \sigma_{i+1|i}^2 k}{\sigma_{i+1|i}}\right) $$ [S1, unofficial]
    
    2.3. **Compute Total Crossing Probability $P(\mathcal{B}_i | s_i)$:**
    $$ P(\mathcal{B}_i | s_i) = P(\mathcal{B}_i^\downarrow | s_i) + P(\mathcal{B}_i^\uparrow | s_i) $$ [S1, unofficial]
    
    2.4. **Compute Interval First-Passage Probability:**
    $$ P(t_i < H \leq t_{i+1}) = P(\mathcal{B}_i | s_i) P(\mathcal{A}_i) $$ [S1, unofficial]
    
    2.5. **Update Survival Probability:**
    $$ P(\mathcal{A}_{i+1}) = P(\mathcal{A}_i) (1 - P(\mathcal{B}_i | s_i)) $$ [S1, unofficial]

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def gaussian_cdf(x, mu, sigma):
    """Compute CDF of N(mu, sigma^2) at x."""
    return 0.5 * (1 + math.erf((x - mu) / (sigma * math.sqrt(2))))

def compute_up_down_crossing(s_i, mu_next, sigma_sq_next, Omega_i, Psi_i):
    """
    Computes P(B_i^up | s_i) using the closed-form integral of the 
    exponential approximation against the Gaussian transition kernel.
    """
    k = 2.0 * s_i / (Omega_i * Psi_i)
    sigma = math.sqrt(sigma_sq_next)
    # Integral of exp(-k*x) * N(x; mu, sigma^2) from 0 to inf
    # Closed form: exp(0.5 * sigma^2 * k^2 - mu * k) * Phi((mu - sigma^2 * k) / sigma)
    exponent = 0.5 * sigma_sq_next * k**2 - mu_next * k
    cdf_arg = (mu_next - sigma_sq_next * k) / sigma
    return math.exp(exponent) * gaussian_cdf(cdf_arg, 0.0, 1.0)

def compute_first_passage_probability(s_i, mu_next, sigma_sq_next, Omega_i, Psi_i):
    """
    Computes P(B_i | s_i) for a single interval.
    """
    # 1. Downward crossing probability
    p_down = gaussian_cdf(0.0, mu_next, math.sqrt(sigma_sq_next))
    
    # 2. Up-down crossing probability
    p_up = compute_up_down_crossing(s_i, mu_next, sigma_sq_next, Omega_i, Psi_i)
    
    return p_down + p_up

def render_ray_intervals(s_values, mu_nexts, sigma_sq_nexts, Omegas, Psis):
    """
    Computes first-passage probabilities for all intervals along a ray.
    """
    P_A = 1.0
    results = []
    
    for i in range(len(s_values) - 1):
        p_cross = compute_first_passage_probability(
            s_values[i], mu_nexts[i], sigma_sq_nexts[i], Omegas[i], Psis[i]
        )
        results.append(p_cross * P_A)
        P_A *= (1.0 - p_cross)
        
    return results
```

**Edge Cases and Pitfalls:**
*   **Precision:** The exponential term $\exp(-2s_i s_{i+1} / \Omega_i \Psi_i)$ can underflow if $s_i, s_{i+1}$ are large and $\Omega_i \Psi_i$ is small [S1, unofficial].
*   **Boundary Conditions:** If $s_i \leq 0$, the ray has already intersected, and the process should terminate or return opacity 1 [S1, unofficial].
*   **Small $\Delta t_i$:** The Brownian bridge approximation assumes $\Delta t_i$ is small enough that the residual $\delta(\omega)$ is $O(\Delta t_i^2)$ [S1, unofficial]. If steps are too large, the approximation fails [S1, unofficial].

## Subtopics

### Stochastic Signed Distance Processes (SSDP) Bayesian Filtering
A sequential approximation of the posterior distribution $f_{S_i|\mathcal{A}_i}$ of the signed distance process given survival history [S1, unofficial]. Since the posterior cannot be obtained in closed form, it approximates the prior via moment matching to a Gaussian and updates via Bayesian filtering using the zero-crossing probabilities derived above [S1, unofficial]. It propagates the mean $\tilde{\mu}_{i-1}$ and variance $\tilde{\sigma}_{i-1}^2$ through the transition kernel to get $\hat{\mu}_i, \hat{\sigma}_i^2$, then updates them with the likelihood of survival/no-crossing [S1, unofficial].

### Brownian Bridge Approximation for First-Passage Probability
The core approximation used to derive the up-down crossing probability [S1, unofficial]. It approximates the conditional process $Y(\omega)$ given endpoints as a Brownian bridge $B_{c'}(\omega)$ from $a$ to $b'$, neglecting the residual $\delta(\omega)$ which is $O(\Delta t_i^2)$ [S1, unofficial]. It transforms the first-passage problem into finding the probability that the infimum of the Brownian bridge is $\leq -a$ [S1, unofficial]. The Reflection Principle is then applied to compute the joint probability of crossing and ending at a specific point, yielding the exponential form [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N)$ per ray, where $N$ is the number of sampling intervals [S1, unofficial]. Each interval requires evaluating a Gaussian CDF and a constant-time closed-form expression for the up-down crossing [S1, unofficial].
*   **Memory Complexity:** $O(1)$ per ray if processed sequentially, or $O(N)$ to store interval parameters [S1, unofficial].
*   **Measured Performance:** Not given in the sources.
*   **Strengths:** Provides a physically motivated probabilistic model for SDF rendering, handling complex surface interactions (entering/exiting) more naturally than local opacity models [S1, unofficial].
*   **Limitations:** Computationally more expensive than standard SDF rendering due to the evaluation of crossing probabilities [S1, unofficial]. Relies on the validity of the stochastic process model and the small-step approximation [S1, unofficial].
*   **When to use:** When accurate modeling of surface entry/exit probabilities is critical, or when integrating with other probabilistic rendering techniques [S1, unofficial].
*   **When not to use:** For simple, smooth surfaces where standard SDF rendering is sufficient and performance is paramount [S1, unofficial].

## Background
The method originates from the paper "Stochastic Signed Distance Processes" [S1, unofficial]. It builds on the Dambis–Dubins–Schwarz theorem, which allows the martingale $M(t)$ to be viewed as a time-changed Brownian motion [S1, unofficial]. The use of the Reflection Principle for Brownian bridges is a classic result in stochastic processes (Lemma A.1 in the source) [S1, unofficial]. The approach reformulates volume rendering by treating the SDF as a stochastic process and the surface intersection as a first-passage time problem [S1, unofficial].

## Sources
[S1] Stochastic Signed Distance Processes, https://doi.org/10.48550/arxiv.2606.20856, fetched 2026-10-26 (unofficial)

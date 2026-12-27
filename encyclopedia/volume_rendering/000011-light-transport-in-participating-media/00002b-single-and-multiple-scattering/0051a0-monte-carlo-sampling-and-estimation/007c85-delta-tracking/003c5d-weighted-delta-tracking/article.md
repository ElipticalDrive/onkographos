# Weighted Delta Tracking

Also called: Free-Path-Sampling Residual Ratio Tracking, Non-bounding Delta Tracking, Weighted Monte Carlo Free-Path Sampling, WgtDeltaTracking

## Overview
Weighted Delta Tracking is a Monte Carlo free-path sampling method that estimates radiance by allowing the sampling coefficient $\bar{\mu}(\mathbf{x})$ to be smaller than the true extinction coefficient $\mu_t(\mathbf{x})$ [S2]. Unlike standard Delta Tracking, which requires a majorant to ensure unbiasedness through rejection sampling, Weighted Delta Tracking compensates for the "stretching" of the free-path probability density function (PDF) by assigning statistical weights to samples [S2]. This allows for more flexible sampling strategies and reduced average null collisions, at the cost of increased variance due to noisy weights [S2]. It is a generalization that encompasses Free-Path-Sampling Residual Ratio Tracking as a special case [S2].

## How it works
### Inputs and Outputs
**Inputs:**
- Current position $\mathbf{x}$ and direction $\omega$ [S2].
- Local extinction $\mu_t(\mathbf{x})$, absorption $\mu_a(\mathbf{x})$, and scattering $\mu_s(\mathbf{x})$ [S1].
- Null scattering coefficient $\mu_n(\mathbf{x})$ (can be negative) [S1].
- Bounding extinction coefficient function $\bar{\mu}(\mathbf{x})$ [S2].
- Emission $L_e(\mathbf{x}, \omega)$ and incoming radiance $L(\mathbf{x}, \omega)$ [S1].
- Phase function $\rho_m(\omega, \mathbf{x}, -\omega')$ and outgoing direction $\omega'$ [S1].

**Outputs:**
- Estimated radiance contribution or path throughput weight [S2].

### Data Structures
No specific complex data structures are required beyond standard scalar fields for $\mu_t, \mu_a, \mu_s, \mu_n, \bar{\mu}$ and radiance values [S2]. The method relies on uniformly distributed random numbers $\zeta, \xi \sim U[0,1]$ [S2].

### Algorithm Steps
1. **Sample Free Path:** Sample a distance $t$ from the distribution defined by $\bar{\mu}(\mathbf{x})$ [S2]. If $\bar{\mu}$ is constant along the ray, this is done analytically:
   $$ t = -\frac{\ln(1 - \zeta)}{\bar{\mu}} $$
   where $\zeta \sim U[0,1]$ [S2].

2. **Update Position:** Move the particle to the new position:
   $$ \mathbf{x} \leftarrow \mathbf{x} - t \times \omega $$
   [S2].

3. **Calculate Branching Probabilities:** Compute the probabilities for absorption ($P_a$), scattering ($P_s$), and null collision ($P_n$) using the local coefficients and the absolute value of the null coefficient to ensure non-negative probabilities [S2]:
   $$ P_a(\mathbf{x}) = \frac{\mu_a(\mathbf{x})}{\mu_t(\mathbf{x}) + |\mu_n(\mathbf{x})|} $$
   $$ P_s(\mathbf{x}) = \frac{\mu_s(\mathbf{x})}{\mu_t(\mathbf{x}) + |\mu_n(\mathbf{x})|} $$
   $$ P_n(\mathbf{x}) = \frac{|\mu_n(\mathbf{x})|}{\mu_t(\mathbf{x}) + |\mu_n(\mathbf{x})|} $$
   [S2].

4. **Select Branch:** Generate a uniform random number $\xi \sim U[0,1]$ and select the branch based on cumulative probabilities [S2]:
   - If $\xi < P_a(\mathbf{x})$: **Absorption** [S2].
   - Else if $\xi < P_a(\mathbf{x}) + P_s(\mathbf{x})$: **Scattering** [S2].
   - Else: **Null Collision** [S2].

5. **Compute Weight and Contribution:**
   The statistical weight $w(\mathbf{x})$ for the current step depends on the selected branch $\star \in \{a, s, n\}$ [S2]:
   $$ w_\star(\mathbf{x}) = \frac{\mu_\star(\mathbf{x})}{\bar{\mu}(\mathbf{x}) P_\star(\mathbf{x})} $$
   [S2].
   
   The total path throughput is accumulated as:
   $$ w(\mathbf{x}) = L_e(\mathbf{x}_k, \omega_k) w_a(\mathbf{x}_k) \prod_{j=1}^{k-1} w_j(\mathbf{x}_j) $$
   [S2].

   - **Absorption Branch:** Return the emission contribution weighted by $w_a(\mathbf{x})$ [S2]. The radiance estimate for this branch follows the form $\frac{\mu_a(\mathbf{x})}{\mu_t(\mathbf{x})} \frac{L_e(\mathbf{x}, \omega)}{P_a(\mathbf{x})}$ multiplied by the accumulated weight from previous steps [S1].
   
   - **Scattering Branch:** Compute the in-scattered radiance [S1]. The contribution follows the form $\frac{\mu_s(\mathbf{x})}{\mu_t(\mathbf{x})} \frac{\rho_m(\omega, \mathbf{x}, -\omega') L(\mathbf{x}, \omega')}{P_{\text{MC}}(\omega') P_s(\mathbf{x})}$ [S1]. The weight $w_s(\mathbf{x})$ is applied to the throughput [S2]. Recursively call the tracking method for the new direction $\omega'$ [S2].
   
   - **Null Collision Branch:** The radiance continues unchanged [S2]. The weight $w_n(\mathbf{x})$ is applied to the throughput [S2]. Recursively call the tracking method from the new position $\mathbf{x}$ in the same direction $\omega$ [S2].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def weighted_delta_tracking(x, omega, accumulated_weight, mu_t_func, mu_a_func, mu_s_func, mu_n_func, bar_mu_func, phase_sample_func):
    """
    Performs one step of Weighted Delta Tracking.
    
    Args:
        x: Current position vector.
        omega: Current direction vector.
        accumulated_weight: Throughput weight from previous steps.
        mu_t_func, mu_a_func, mu_s_func, mu_n_func: Callable functions evaluating local coefficients at a position.
        bar_mu_func: Callable function evaluating the bounding extinction coefficient.
        phase_sample_func: Callable function sampling an outgoing direction given incoming direction and position.
        
    Returns:
        Estimated radiance contribution.
    """
    # 1. Sample free path distance t from distribution defined by bar_mu(x)
    bar_mu = bar_mu_func(x)
    if bar_mu <= 0:
        return 0.0
    zeta = random.uniform(0.0, 1.0)
    t = -math.log(1.0 - zeta) / bar_mu
    
    # 2. Update position
    x_new = [x[i] - t * omega[i] for i in range(len(x))]
    
    # 3. Evaluate local coefficients
    mu_t = mu_t_func(x_new)
    mu_a = mu_a_func(x_new)
    mu_s = mu_s_func(x_new)
    mu_n = mu_n_func(x_new)
    
    # 4. Calculate branching probabilities
    denom = mu_t + abs(mu_n)
    if denom == 0:
        return 0.0
    P_a = mu_a / denom
    P_s = mu_s / denom
    P_n = abs(mu_n) / denom
    
    # 5. Select branch
    xi = random.uniform(0.0, 1.0)
    
    if xi < P_a:
        # Absorption Branch
        w_a = mu_a / (bar_mu * P_a)
        new_weight = accumulated_weight * w_a
        return new_weight
    elif xi < P_a + P_s:
        # Scattering Branch
        w_s = mu_s / (bar_mu * P_s)
        new_weight = accumulated_weight * w_s
        omega_prime = phase_sample_func(omega, x_new)
        return weighted_delta_tracking(x_new, omega_prime, new_weight, mu_t_func, mu_a_func, mu_s_func, mu_n_func, bar_mu_func, phase_sample_func)
    else:
        # Null Collision Branch
        w_n = abs(mu_n) / (bar_mu * P_n)
        new_weight = accumulated_weight * w_n
        return weighted_delta_tracking(x_new, omega, new_weight, mu_t_func, mu_a_func, mu_s_func, mu_n_func, bar_mu_func, phase_sample_func)
```

### Parameters
- $\bar{\mu}(\mathbf{x})$: The bounding extinction coefficient function. It does not need to be a majorant ($\bar{\mu}(\mathbf{x}) \ge \mu_t(\mathbf{x})$ is not required) [S2].
- $\mu_t^c(\mathbf{x})$ and $\bar{\mu}^r(\mathbf{x})$: Components of $\bar{\mu}$ in the Residual Ratio Tracking special case. Typically set to constants such as $\text{avg}(\mu_t(\mathbf{x}))$ and $\max(|\mu_t^r(\mathbf{x})|)$ respectively [S2].

### Edge Cases and Pitfalls
- **Non-bounding Majorant:** If $\bar{\mu}(\mathbf{x}) < \mu_t(\mathbf{x})$, the factor $\frac{\mu_t(\mathbf{x}) + |\mu_n(\mathbf{x})|}{\mu_t(\mathbf{x})}$ (implicit in the weight) is greater than 1 [S1]. This causes the weight and variance to grow exponentially with distance [S1].
- **Negative Null Coefficients:** If $\mu_n(\mathbf{x})$ is negative, the throughput alternates sign upon null collisions, leading to noisy weights and increased variance [S2].
- **Extreme Weights:** If the distribution of sampled free paths (determined by $\bar{\mu}$) differs drastically from the true free-path distribution, extreme weights can occur, resulting in high variance [S2].
- **Variance Explosion:** Variance increases rapidly with non-bounding $\bar{\mu}(\mathbf{x})$ [S2].

## Operating characteristics
- **Time Complexity:** The number of steps depends on the ratio of $\mu_t$ to $\bar{\mu}$ [S2]. If $\bar{\mu}$ is a tight majorant, the number of null collisions is minimized [S2]. If $\bar{\mu}$ is non-bounding, the number of steps may be lower, but the variance is higher [S2].
- **Strengths:** Removes the requirement for a majorant, allowing for more flexible sampling strategies and potentially fewer null collisions if $\bar{\mu}$ is chosen to be smaller than $\mu_t$ [S2].
- **Limitations:** Increased variance due to noisy weights, especially when $\bar{\mu}$ is significantly smaller than $\mu_t$ or when $\mu_n$ is negative [S2].
- **When to Use:** When finding a tight majorant is difficult or when a non-bounding $\bar{\mu}$ is desirable to reduce null collisions, and variance can be managed [S2].
- **When Not to Use:** When high precision is required and variance explosion from non-bounding $\bar{\mu}(\mathbf{x})$ is unacceptable [S2].

## Background
Weighted Delta Tracking was introduced by Cramer [1978] and Galtier et al. [2013] as a way to remove the burden of finding tight majorants on $\mu_t(\mathbf{x})$ [S2]. It is based on the observation that the radiative transfer equation can be solved even if the free-path-sampling coefficient is not a majorant, provided that mathematically valid branching probabilities are defined [S2]. It is a special case of the more general Ratio Tracking framework [S2]. Free-Path-Sampling Residual Ratio Tracking, discussed by Novák et al. [2014], is a specific implementation of Weighted Delta Tracking [S2].

## Sources
[S1] Progressive null-tracking for volumetric rendering, https://www.yiningkarlli.com/projects/progressivenulltracking/progressivenulltracking.pdf, fetched 2026-10-29
[S2] PDF Spectral and Decomposition Tracking for Rendering Heterogeneous Volumes, https://media.disneyanimation.com/uploads/production/publication_asset/158/asset/SpectralAndDecompositionTracking.pdf, fetched 2026-10-30

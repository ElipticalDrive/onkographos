# Rejection Sampling for Arbitrary Media

Also called: Rejection sampling for transmittance, Unbiased distance sampling for arbitrary media

## Overview
Rejection Sampling for Arbitrary Media is an unbiased Monte Carlo technique to sample the distance to the next interaction point in heterogeneous participating media, avoiding the bias of classic ray marching [S1]. It handles arbitrary extinction distributions by using a constant upper bound for rejection steps to handle heterogeneity [S1].

## How it works
**Inputs:**
- $x_0$: The starting position of the ray [S1].
- $\omega$: The ray direction vector, used in the spatial evaluation $\sigma_t(x_0 + t\omega)$ [S1].
- $\sigma_t$: A constant extinction coefficient upper bound such that $\sigma_t \ge \sigma_t(x)$ for all $x$ along the ray [S1].
- $\sigma_t(x)$: The spatially varying extinction coefficient function, evaluated at arbitrary points along the ray [S1].

**Outputs:**
- $t$: The sampled distance to the next interaction point, distributed according to the target density $p(t) = \sigma_t(x_0 + t\omega)e^{-K(t)}$, where $K(t) = \int_0^t \sigma_t(x_0 + t'\omega) dt'$ [S1].

**Data Structures:**
- No specific data structures are required beyond the ability to evaluate $\sigma_t(x)$ at arbitrary points along the ray [S1].

**Steps:**
1. Initialize the accumulated distance $t \leftarrow 0$ [S1].
2. Sample a candidate step length $t_i$ from an exponential distribution with rate $\sigma_t$: $t_i = -\ln(u_1) / \sigma_t$, where $u_1 \sim \mathcal{U}[0,1)$ [S1].
3. Update the accumulated distance: $t \leftarrow t + t_i$ [S1].
4. Evaluate the extinction coefficient at the candidate position $x_{\text{cand}} = x_0 + t\omega$: $\sigma_{\text{eval}} = \sigma_t(x_{\text{cand}})$ [S1].
5. Generate a uniform random number $u_2 \sim \mathcal{U}[0,1)$ [S1].
6. Check the rejection condition: if $u_2 \le \sigma_{\text{eval}} / \sigma_t$, accept the sample and return $t$ [S1].
7. If rejected, repeat from Step 2 [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sample_distance(x0, omega, sigma_t_max, sigma_t_func):
    """
    Unbiased distance sampling for arbitrary media using rejection sampling.
    
    Args:
        x0 (Point): Starting position.
        omega (Direction): Ray direction.
        sigma_t_max (float): Constant upper bound for extinction coefficient.
        sigma_t_func (function): Function evaluating sigma_t(x) at position x.
        
    Returns:
        float: Distance to the next interaction point.
    """
    t = 0.0
    while True:
        u1 = rand()
        t_step = -log(u1) / sigma_t_max
        t += t_step
        x_cand = x0 + t * omega
        sigma_eval = sigma_t_func(x_cand)
        u2 = rand()
        if u2 <= sigma_eval / sigma_t_max:
            return t
```

**Parameters:**
- $\sigma_t$: The constant extinction coefficient upper bound. It must satisfy $\sigma_t \ge \sigma_t(x)$ for all $x$ along the ray [S1]. A larger $\sigma_t$ increases the number of iterations but remains unbiased [S1]. Determining the global supremum $\sup_{x \in V} \sigma_t(x)$ during preprocessing is common, though determining the maximum along a single ray is more complex [S1].

**Edge Cases and Pitfalls:**
- Choosing a $\sigma_t$ larger than the true supremum increases the number of iterations in the rejection loop without introducing bias [S1].
- The method assumes the ability to evaluate $\sigma_t(x)$ at arbitrary points along the ray [S1].
- Precision issues may arise if $\sigma_t(x)$ varies over many orders of magnitude; using a tight upper bound minimizes variance [G].

## Subtopics

### [Transport Kernel Evaluation and Sampling](14528-transport-kernel-evaluation-and-sampling.md)
An unbiased Monte Carlo procedure for determining the next interaction point in participating media, supporting both volume scattering and surface interactions. It generalizes standard distance sampling by allowing arbitrary non-exponential extinction distributions (e.g., Gamma-distributed media) while maintaining the efficiency of delta tracking. Unlike Rejection Sampling for Arbitrary Media, which relies on rejection steps to handle heterogeneity, this method uses a pre-computed base medium model to sample optical depth directly, inverting it to find physical distance, and adjusting weights based on surface proximity.

## Operating characteristics
- **Time Complexity:** The expected number of iterations depends on the ratio of the upper bound $\sigma_t$ to the actual extinction coefficient $\sigma_t(x)$ [S1].
- **Memory Complexity:** Minimal, requiring only storage for the current distance and random numbers [S1].
- **Strengths:** Unbiased result for arbitrary media distributions [S1]. Simple to implement [S1].
- **Limitations:** Can be inefficient if the upper bound $\sigma_t$ is much larger than the actual extinction coefficient along the ray, leading to many rejections [S1]. Not suitable for media where $\sigma_t(x)$ cannot be evaluated efficiently [S1].
- **When to use:** When unbiased sampling is required for heterogeneous media and the extinction coefficient can be evaluated at arbitrary points [S1].

## Background
The method was introduced by Colvins in 1968 [S1]. It provides an unbiased alternative to the biased classic ray marching algorithm [S1]. It is used in global illumination algorithms for participating media to correctly sample the distance to the next interaction point [S1].

## Sources
[S1] Unbiased Global Illumination with Participating Media, http://www.uni-ulm.de/fileadmin/website_uni_ulm/iui.inst.100/institut/Papers/ugiwpm.pdf, fetched 2026-10-30

# Adaptive Ray Marching for GPIS Intersection
Also called: Adaptive Ray Marching for GPIS, Adaptive Ray-GPIS Intersection, GP Root Finding Algorithm, GPIS rendering, GPIS-ray intersection, Gaussian Process Implicit Surface (GPIS) Ray Intersection

## Overview
Adaptive Ray Marching for GPIS Intersection is a geometric tracing algorithm that marches along a ray with adaptive step sizes to locate the first zero crossing of a Gaussian Process Implicit Surface (GPIS) [S1]. It solves the problem of efficiently finding isosurface intersections in probabilistic implicit fields by drastically reducing the number of expensive GP samples compared to fixed discretization methods [S1]. Unlike fixed-step approaches, it dynamically adjusts the step size based on statistical bounds of the GP mean and covariance to ensure the probability of missing a root remains below a user-specified tolerance [S1].

## How it works
**Inputs:**
- Ray origin $\mathbf{x}_0$ and direction $\boldsymbol{\omega}$ [S1].
- GPIS model defined by mean function $\mu(\mathbf{x})$, covariance function $k(\mathbf{x}, \mathbf{y})$, and their derivatives [S1].
- Tolerance parameter $\eta$ (default $0.001$) [S1].
- Lipschitz constant of the mean $\Lambda_\mu$ [S1].
- Uniform bound on covariance $\sigma$ (where $\sigma^2 = \sup_{\mathbf{x}} |k(\mathbf{x})|$) [S1].
- Uniform bound on the second derivative of the covariance $M$ (where $M = \sup_{\mathbf{x}, \mathbf{y}} \left| \frac{\partial^2 k}{\partial \mathbf{x} \partial \mathbf{y}}(\mathbf{x}, \mathbf{y}) \right|$) [S1].
- Constants $C_\eta$ and $Q_\eta$ derived from $\eta$ and the ratio $\sqrt{M}/\Lambda_\mu$ [S1].
- Minimum step size $\Delta_{\min}$ [S1].
- Maximum ray distance $t_{\max}$ [G].

**Outputs:**
- Intersection distance $\tau$ along the ray, or $\perp$ if no intersection occurs within $t_{\max}$ [S1].
- Intersection point $\mathbf{x}_\tau = \mathbf{x}_0 + \tau\boldsymbol{\omega}$ [G].
- Surface normal $\mathbf{n}_s = \frac{\nabla f(\mathbf{x}_\tau)}{\|\nabla f(\mathbf{x}_\tau)\|}$ [S1].

**Data Structures:**
- Sets $X$ and $V$ storing conditioning points and values for the Online Gaussian Process Sampler [S1]. Each entry in $X$ is a 3D position $\mathbf{x}$, and each entry in $V$ is the corresponding sampled value $v = f(\mathbf{x})$ [S1].

**Assumptions:**
- The mean $\mu$ and covariance $k$ are continuously differentiable [S1].
- $\mu$ is Lipschitz-continuous with constant $\Lambda_\mu$ [S1].
- $k$ and its second derivative are uniformly bounded by $\sigma^2$ and $M$ respectively [S1].

**Algorithm Steps:**
1. Initialize ray parameter $t_0 \leftarrow 0$ [S1].
2. Sample initial value $v_0 \leftarrow \text{OnlineSampler}(f, \mathbf{x}_0)$ and store $\mathbf{x}_0$ in $X$, $v_0$ in $V$ [S1].
3. Loop for $i = 0, 1, 2, \dots$:
   a. Calculate adaptive step size $\Delta_i$ using Equation 18 [S1].
   b. Determine next distance $t_{i+1} \leftarrow \min(t_{\max}, t_i + \Delta_i)$ [S1].
   c. Compute next position $\mathbf{x}_{i+1} \leftarrow \mathbf{x}_0 + t_{i+1} \boldsymbol{\omega}$ [S1].
   d. Sample next value $v_{i+1} \leftarrow \text{OnlineSampler}(f, \mathbf{x}_{i+1} \mid X, V)$ [S1].
   e. Update conditioning sets $X \leftarrow X \cup \{\mathbf{x}_{i+1}\}$ and $V \leftarrow V \cup \{v_{i+1}\}$ [S1].
   f. Check for zero crossing: If $v_i v_{i+1} \leq 0$, find the root $t$ using a bracketed solver within $[t_i, t_{i+1}]$ and return $t$ [S1].
   g. Check termination: If $t_i \geq t_{\max}$, break the loop and return $\perp$ [S1].

**Formulas:**
The step size $\Delta_i$ is chosen such that the probability of missing a root in $[t_i, t_i + \Delta_i]$ is no more than $\eta$ [S1]. Assuming $f(t_i) > 0$, the lower bound of $f$ on the interval is given by [S1]:
$$
\inf_{[t_i, t_{i+1}]} f \geq \mu(t_i) - \Lambda_\mu \Delta_i - Q_\eta \sigma
$$
$$
\inf_{[t_i, t_{i+1}]} f \geq f(t_i) - (\Lambda_\mu + C_\eta \sqrt{M}) \Delta_i
$$
with probability no less than $1 - \eta$ [S1].

The step size $\Delta_i$ is calculated as [S1]:
$$
\Delta_i = \max \left( \frac{|\mu(t_i)| - Q_\eta \sigma}{\Lambda_\mu}, \frac{|f(t_i)|}{\Lambda_\mu + C_\eta \sqrt{M}}, \Delta_{\min} \right)
$$
This value is clamped to a lower bound $\Delta_{\min}$ to ensure a zero crossing is eventually found [S1].

**Parameters:**
- $\eta$: User-specified tolerance for the probability of missing a root. Typical value: $0.001$ [S1].
- $C_\eta$: Constant controlling tail probability $\eta$. For $\eta = 0.001$, $C_\eta \approx 4.5$ [S1].
- $Q_\eta$: Constant controlling tail probability $\eta$, depending on $\sqrt{M}/\Lambda_\mu$. For $\eta = 0.001$, $Q_\eta \approx 4.1$ when $\sqrt{M}/\Lambda_\mu = 1$ and $Q_\eta \approx 5.4$ when $\sqrt{M}/\Lambda_\mu = 1000$ [S1].
- $\Lambda_\mu$: Lipschitz constant of the mean function $\mu$, defined as $\sup_{\mathbf{x} \neq \mathbf{y}} |\mu(\mathbf{x}) - \mu(\mathbf{y})| / \|\mathbf{x} - \mathbf{y}\|$ [S1].
- $\sigma$: Uniform bound on the covariance function $k$, defined as $\sup_{\mathbf{x}} |k(\mathbf{x})|$ [S1].
- $M$: Uniform bound on the second derivative of the covariance function, defined as $\sup_{\mathbf{x}, \mathbf{y}} \left| \frac{\partial^2 k}{\partial \mathbf{x} \partial \mathbf{y}}(\mathbf{x}, \mathbf{y}) \right|$ [S1].

**Pitfalls:**
- If the interval $[t_i, t_{i+1}]$ is chosen too large, multiple zero crossings may exist within it, causing errors in root finding [S1]. The adaptive step size limits this risk [S1].
- Overly aggressive step sizes (e.g., doubling the adaptive step size) can cause the algorithm to skip zero crossings, leading to visible rendering errors and missed intersections [S1].
- Probabilistic bounds are conservative in high-variance regions, which can limit step sizes and reduce speedups in complex scenes [S1].
- The algorithm assumes the mean $\mu$ and covariance $k$ are continuously differentiable, $\mu$ is Lipschitz-continuous, and $k$ and its second derivative are uniformly bounded [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def adaptive_ray_marching_gpis(x0, omega, gp_model, eta, Lambda_mu, sigma, M, Delta_min, t_max):
    """
    Finds the first zero crossing of a GPIS along a ray.
    
    Args:
        x0: Ray origin (3D vector).
        omega: Ray direction (normalized 3D vector).
        gp_model: Object providing mean, covariance, gradient, and online sampling.
        eta: Tolerance for missing root (default 0.001).
        Lambda_mu: Lipschitz constant of mean.
        sigma: Uniform bound on covariance.
        M: Uniform bound on second derivative of covariance.
        Delta_min: Minimum step size.
        t_max: Maximum ray distance.
        
    Returns:
        tau: Intersection distance, or None if no intersection.
        n_s: Surface normal.
    """
    # Precompute constants based on eta and ratio sqrt(M)/Lambda_mu
    C_eta = 4.5 
    ratio = (M ** 0.5) / Lambda_mu
    if ratio <= 1:
        Q_eta = 4.1
    elif ratio >= 1000:
        Q_eta = 5.4
    else:
        # Interpolate or use exact formula from supplemental doc [G]
        Q_eta = 4.1 
        
    # Initialize
    t_i = 0.0
    x_i = x0
    v_i = gp_model.sample_online(x_i)
    X = [x_i]
    V = [v_i]
    
    while True:
        # Calculate adaptive step size Delta_i
        val_mu = gp_model.mean(x_i)
        val_f = v_i
        
        # Bound 1: based on mean
        bound1_num = abs(val_mu) - Q_eta * sigma
        delta1 = bound1_num / Lambda_mu if bound1_num > 0 else float('inf')
            
        # Bound 2: based on sampled value
        denom2 = Lambda_mu + C_eta * (M ** 0.5)
        delta2 = abs(val_f) / denom2 if denom2 > 0 else float('inf')
            
        # Choose step size using max as per source Eq. 18
        Delta_i = max(delta1, delta2, Delta_min)
        
        # Advance
        t_next = min(t_max, t_i + Delta_i)
        x_next = x0 + t_next * omega
        v_next = gp_model.sample_online(x_next, X, V)
        X.append(x_next)
        V.append(v_next)
        
        # Check for root crossing
        if v_i * v_next <= 0:
            # Bracketed root solver (e.g., bisection or Dekker-Brent) [S1]
            tau = bracketed_root_solver(lambda t: gp_model.sample_online(x0 + t * omega, X, V), t_i, t_next)
            
            # Compute normal at intersection
            grad_f = gp_model.gradient(x0 + tau * omega)
            grad_norm = (sum(g**2 for g in grad_f)) ** 0.5
            n_s = [g / grad_norm for g in grad_f]
            
            return tau, n_s
            
        # Check termination
        if t_next >= t_max:
            return None, None
            
        # Update for next iteration
        t_i = t_next
        v_i = v_next
        x_i = x_next
```

## Subtopics

### [Coarse-to-Fine Volume Maximum Search](4657-coarse-to-fine-volume-maximum-search.md)
A sibling method that uses a hierarchical grid to find volume maxima. It is chosen when rendering volumetric data rather than implicit surfaces, and does not rely on GP statistical bounds for step sizing [G].

## Operating characteristics
- **Time Complexity:** The method reduces the number of GP samples by a cubic factor compared to fixed discretization [S1]. The number of steps depends on the smoothness of the GP; smoother surfaces allow larger steps [G].
- **Memory Complexity:** Requires storing the history of samples for the Online Gaussian Process Sampler [S1]. The size of the history grows with the number of steps, but is generally much smaller than the full GP kernel matrix required for batch sampling [S1].
- **Strengths:** Drastically reduces computation by taking large, conservative steps [S1]. Provides probabilistic guarantees on not missing roots [S1].
- **Limitations:** Requires precomputed or analytically computable bounds ($\Lambda_\mu, \sigma, M$) [S1]. Relies on the Online GP Sampler, which has its own computational cost per sample [S1].
- **When to use:** Rendering GPIS where the GP model is available and bounds are known [G].
- **When not to use:** When the GP bounds are unknown or difficult to compute, or when the GP is not continuously differentiable [S1].

## Background
The method was introduced in "Adaptive Ray Marching for Rendering Gaussian Process Implicit Surfaces" [S1]. It addresses the high computational cost of rendering GPIS by replacing fixed-step ray marching with an adaptive approach that leverages the statistical properties of the Gaussian Process to determine safe step sizes [S1]. The approach builds on the Online Gaussian Process Sampler to allow efficient incremental sampling along the ray [S1].

## Sources
[S1] Adaptive Ray Marching for Rendering Gaussian Process Implicit Surfaces, https://doi.org/10.1145/3799902.3811101, fetched 2026-10-28

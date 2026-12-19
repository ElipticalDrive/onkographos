# Stochastic Signed Distance Processes (SSDP)

Also called: Probabilistic Surface Rendering, Stochastic Signed Distance Process (SSDP)

## Overview
Stochastic Signed Distance Processes (SSDP) reformulate SDF-based volume rendering as probabilistic surface rendering by modeling the Signed Distance Field (SDF) along each ray as a stochastic process [S1, unofficial]. Unlike VolSDF and NeuS, which map SDF values to local attenuation coefficients assuming independent particle transport, SSDP derives first-passage probabilities directly, handling spatially correlated geometry where the hazard rate depends on past survival history [S1, unofficial]. It sets itself apart by replacing the deterministic SDF value with a first-passage-time distribution $f_{H_r}$ derived from a time-inhomogeneous Ornstein–Uhlenbeck process, enabling uncertainty quantification and robust surface reconstruction [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$; $N+1$ sampling points $\{t_i\}_{i=0}^N$ along the ray; observed pixel color $\mathbf{c}_r$; neural network parameters $\theta$ (mean field $\mu_\theta$), $\phi$ (stochastic coefficients $\kappa_\phi, \tau_\phi$), $\psi$ (color field $\hat{\mathbf{c}}_\psi$); initial variance scalar $\sigma_0^2$; homogeneous scale $b$ [S1, unofficial].
*   **Outputs:** Marginal pixel color distribution $f_{\mathbf{C}_r}(\mathbf{c}_r)$; rendered color $\hat{\mathbf{c}}_r$ (via expectation or sampling); gradients for network optimization [S1, unofficial].

**Data Structures:**
*   **Neural Fields:**
    *   $\mu_\theta(\mathbf{x})$: MLP predicting deterministic mean SDF at position $\mathbf{x}$ [S1, unofficial].
    *   $\kappa_\phi(\mathbf{r}(t), \mathbf{d})$: MLP predicting mean-reversion rate [S1, unofficial].
    *   $\tau_\phi(\mathbf{r}(t), \mathbf{d})$: MLP predicting diffusion coefficient [S1, unofficial].
    *   $\hat{\mathbf{c}}_\psi(\mathbf{r}(t), \mathbf{d})$: MLP predicting expected color [S1, unofficial].
*   **State Variables (per ray, per interval):**
    *   $S_i$: Realization of stochastic process at $t_i$ [S1, unofficial].
    *   $P(S_i > 0)$: Probability of survival up to $t_i$ [S1, unofficial].
    *   $P(t_i < H_r \leq t_{i+1})$: First-passage probability for interval $i$ [S1, unofficial].

**Numbered Steps:**

1.  **Initialize Stochastic Process:**
    Set initial variance $\sigma_0^2$ as a learnable scalar [S1, unofficial]. Assume $R_r(t_0) \sim \mathcal{N}(0, \sigma_0^2)$, implying $\mathbb{E}[R_r(t_0)] = 0$ [S1, unofficial]. The initial state $S_0$ is drawn from $\mathcal{N}(\mu_0, \sigma_0^2)$ where $\mu_0 = \mu_\theta(\mathbf{r}(t_0))$ [S1, unofficial].

2.  **Compute Transition Kernel Parameters:**
    For each interval $[t_i, t_{i+1})$ with length $\Delta t_i = t_{i+1} - t_i$:
    *   Query neural fields for $\kappa_i = \kappa_\phi(\mathbf{r}(t_i), \mathbf{d})$ and $\tau_i = \tau_\phi(\mathbf{r}(t_i), \mathbf{d})$ [S1, unofficial].
    *   Query mean field for $\mu_i = \mu_\theta(\mathbf{r}(t_i))$ and $\mu_{i+1} = \mu_\theta(\mathbf{r}(t_{i+1}))$ [S1, unofficial].
    *   Compute decay factor: $\alpha_i = \exp(-\kappa_i \Delta t_i)$ [S1, unofficial].
    *   Compute mean shift: $\beta_i = \mu_{i+1} - \alpha_i \mu_i$ [S1, unofficial].
    *   Compute variance: $\gamma_i = \frac{\tau_i^2 (1 - \alpha_i^2)}{2\kappa_i}$ [S1, unofficial].

3.  **Calculate First-Passage Probabilities:**
    The probability that the ray intersects the surface within $(t_i, t_{i+1}]$ given it has not intersected prior to $t_i$ is derived via Bayesian filtering [S1, unofficial]. The transition kernel is Gaussian:
    $$ S_{i+1} \mid S_i = s_i \sim \mathcal{N}(\alpha_i s_i + \beta_i, \gamma_i) $$
    The first-passage probability $P(t_i < H_r \leq t_{i+1})$ is computed by integrating the joint density of $S_i > 0$ and $S_{i+1} \leq 0$ over the region $s_i > 0, s_{i+1} \leq 0$ [S1, unofficial]. This involves decomposing the crossing probability into downward and up-down crossing components to handle the Markovian nature of the SDF [S1, unofficial].

4.  **Compute Conditional Color Distributions:**
    For each interval $i$, compute the foreground conditional color distribution assuming independent Laplace distributions per RGB channel:
    $$ f_{\mathbf{C}_r|H_r}(\mathbf{c}_r | t_i) = \prod_{k \in \{\mathbf{R}, \mathbf{G}, \mathbf{B}\}} \frac{1}{2b} \exp\left(-\frac{|\mathbf{c}_r^{(k)} - \hat{\mathbf{c}}_r^{(k)}(t_i)|}{b}\right) $$
    where $\hat{\mathbf{c}}_r^{(k)}(t_i) = \hat{\mathbf{c}}_\psi(\mathbf{r}(t_i), \mathbf{d})^{(k)}$ and $b$ is a fixed constant [S1, unofficial].

5.  **Compute Background Term:**
    Model the unbounded background using a separate NeRF [S1, unofficial]. The background term is:
    $$ f_{\mathbf{C}_r|H_r}(\mathbf{c}_r | \infty) P(H_r > t_N) $$
    where $P(H_r > t_N)$ is the probability that the ray does not intersect the surface over $(t_0, t_N]$ [S1, unofficial].

6.  **Marginalize to Get Pixel Color Distribution:**
    Approximate the marginal pixel color distribution by summing foreground and background terms:
    $$ f_{\mathbf{C}_r}(\mathbf{c}_r) \approx \sum_{i=0}^{N-1} f_{\mathbf{C}_r|H_r}(\mathbf{c}_r | t_i) P(t_i < H_r \leq t_{i+1}) + f_{\mathbf{C}_r|H_r}(\mathbf{c}_r | \infty) P(H_r > t_N) $$
    The rendered color is typically the expectation of this distribution or used to compute the negative log-likelihood loss $\mathcal{L}_{\text{nlml}}^{(r)}(\mathbf{c}_r) = -\log f_{\mathbf{C}_r}(\mathbf{c}_r)$ for optimization [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def norm_cdf(x, mu, sigma):
    return 0.5 * (1.0 + math.erf((x - mu) / (sigma * math.sqrt(2.0))))

def norm_pdf(x, mu, sigma):
    return (1.0 / (sigma * math.sqrt(2.0 * math.pi))) * math.exp(-0.5 * ((x - mu) / sigma)**2)

def ssdp_render(ray_o, ray_d, t_samples, mu_net, kappa_net, tau_net, color_net, sigma0_sq, b, c_obs):
    """
    Renders a single ray using Stochastic Signed Distance Processes.
    
    Args:
        ray_o: Ray origin (3,)
        ray_d: Ray direction (3,)
        t_samples: Array of N+1 sample positions (N+1,)
        mu_net: Function returning mu(x)
        kappa_net: Function returning kappa(r(t), d)
        tau_net: Function returning tau(r(t), d)
        color_net: Function returning color(r(t), d)
        sigma0_sq: Initial variance scalar
        b: Laplace scale parameter
        c_obs: Observed pixel color (3,)
        
    Returns:
        rendered_color: Expected color (3,)
        loss: Negative log-likelihood (scalar)
    """
    N = len(t_samples) - 1
    mu_vals = [mu_net(ray_o + t * ray_d) for t in t_samples]
    
    # Track variance of S_i across intervals
    sigma_sq = sigma0_sq
    survival_prob = 1.0
    first_passage_probs = []
    foreground_color = [0.0, 0.0, 0.0]
    log_likelihood_terms = []

    for i in range(N):
        t_i = t_samples[i]
        t_next = t_samples[i+1]
        dt = t_next - t_i
        
        kappa_i = kappa_net(ray_o + t_i * ray_d, ray_d)
        tau_i = tau_net(ray_o + t_i * ray_d, ray_d)
        
        alpha_i = math.exp(-kappa_i * dt)
        beta_i = mu_vals[i+1] - alpha_i * mu_vals[i]
        # Handle degenerate case where kappa_i -> 0
        gamma_i = (tau_i**2 * (1 - alpha_i**2)) / (2 * kappa_i) if kappa_i > 1e-8 else tau_i**2 * dt
        
        # Compute first-passage probability P(t_i < H <= t_{i+1})
        # The exact Bayesian filtering derivation is not provided in the source.
        # We approximate the integral of P(S_{i+1} <= 0 | S_i = s) * P(S_i = s) ds for s > 0 [G].
        fp_prob = 0.0
        num_samples = 50
        s_max = max(mu_vals[i] + 5 * math.sqrt(sigma_sq), 10.0)
        ds = s_max / num_samples
        for k in range(num_samples):
            s = (k + 0.5) * ds
            if s > s_max: break
            cond_prob = norm_cdf(0.0, alpha_i * s + beta_i, math.sqrt(gamma_i))
            weight = norm_pdf(s, mu_vals[i], math.sqrt(sigma_sq))
            fp_prob += cond_prob * weight * ds
            
        first_passage_probs.append(fp_prob)
        survival_prob -= fp_prob
        
        # Update variance for next step: Var(S_{i+1}) = alpha_i^2 * Var(S_i) + gamma_i
        sigma_sq = alpha_i**2 * sigma_sq + gamma_i
        
        # Accumulate foreground color (expectation of Laplace is location parameter)
        c_pred = color_net(ray_o + t_i * ray_d, ray_d)
        for ch in range(3):
            foreground_color[ch] += c_pred[ch] * fp_prob
            
        # Log-likelihood term for optimization
        ll = 0.0
        for ch in range(3):
            ll += -math.log(1.0 / (2.0 * b)) - abs(c_obs[ch] - c_pred[ch]) / b
        log_likelihood_terms.append(fp_prob * ll)

    # Background term
    c_bg = color_net(ray_o + t_samples[-1] * ray_d, ray_d)
    bg_ll = 0.0
    for ch in range(3):
        bg_ll += -math.log(1.0 / (2.0 * b)) - abs(c_obs[ch] - c_bg[ch]) / b
    log_likelihood_terms.append(survival_prob * bg_ll)
    
    rendered_color = foreground_color
    for ch in range(3):
        rendered_color[ch] += c_bg[ch] * survival_prob
        
    loss = -sum(log_likelihood_terms)
    return rendered_color, loss
```

**Parameters:**
*   $b$: Homogeneous scale parameter for the Laplace distribution. Fixed constant [S1, unofficial].
*   $\sigma_0^2$: Initial variance of the residual process $R_r(t_0)$. Single learnable scalar shared across all rays [S1, unofficial].
*   $\kappa_r(t), \tau_r(t)$: Mean-reversion rate and diffusion coefficient, predicted by view-dependent neural fields [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** The exponential decay $\alpha_i$ can underflow for large $\kappa_i \Delta t_i$ [S1, unofficial].
*   **Boundaries:** The first-passage probability calculation requires careful handling of the boundary $S_i = 0$ [S1, unofficial].
*   **Degenerate Input:** If $\kappa_i = 0$, the variance formula $\gamma_i = \tau_i^2(1 - \alpha_i^2)/2\kappa_i$ becomes undefined. The limit as $\kappa_i \to 0$ yields $\gamma_i = \tau_i^2 \Delta t_i$ [G].

## Subtopics

### [First-Passage Probability Derivation](24507-first-passage-probability-derivation.md)
Computes the probability that a ray intersects a stochastic surface within a discrete interval $(t_i, t_{i+1}]$, given that it has not intersected prior to $t_i$. It serves as the core probabilistic engine for VolSDF rendering, replacing the deterministic SDF value with a first-passage-time distribution $f_{H_r}$ derived from the stochastic process $S_r(t)$. It distinguishes itself from standard volume rendering by explicitly modeling the surface as a zero-crossing event of a continuous stochastic process, decomposing the crossing probability into downward and up-down crossing components to handle the Markovian nature of the SDF.

## Operating characteristics
*   **Time Complexity:** $O(MN)$ for $M$ rays and $N$ samples per ray, enabling parallel rendering across rays [S1, unofficial].
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Experiments on DTU and MobileBrick datasets demonstrate outperformance in surface reconstruction and uncertainty quantification compared to baselines [S1, unofficial].
*   **Strengths:** Handles spatially correlated geometry better than exponential-transport models; provides uncertainty quantification; parallelizable [S1, unofficial].
*   **Limitations:** Requires derivation of first-passage probabilities which may be computationally intensive if not approximated; relies on neural fields for stochastic coefficients [S1, unofficial].
*   **When to Use:** When accurate surface reconstruction with uncertainty estimates is needed, especially for spatially correlated geometry [S1, unofficial].
*   **When Not to Use:** When computational efficiency is paramount and spatial correlation is negligible (standard volume rendering may suffice) [S1, unofficial].

## Background
*   **Origin:** Introduced by Hiroki Sakuma and Masatoshi Okutomi from the Institute of Science Tokyo [S1, unofficial].
*   **History:** Developed to address the limitation of exponential transport in NeuS and VolSDF, which assume independent particle collisions [S1, unofficial]. SSDP reformulates SDF-based volume rendering as probabilistic surface rendering, showing that NeuS arises as a special case [S1, unofficial].
*   **Usage:** Multi-view surface reconstruction, digital twins for robotics and autonomous driving [S1, unofficial].

## Sources
[S1] Stochastic Signed Distance Processes, https://doi.org/10.48550/arxiv.2606.20856, fetched 2026-10-26 (unofficial)

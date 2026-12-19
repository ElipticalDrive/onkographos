# Recursive Control Variates for Inverse Rendering

Also called: CV-PS, CV-PSS, RCV, Recursive Control Variates, Recursive Control Variates and Correlated Sampling

## Overview
Recursive Control Variates (RCV) is a gradient estimator for physically based differentiable rendering that reduces variance and bias in inverse rendering by leveraging information from previous optimization steps [S1, S2]. It exploits the high correlation between consecutive renderings in gradient descent, where scene changes are minuscule, to recursively compound variance reduction across the optimization sequence [S2]. Unlike prior methods requiring tens to hundreds of samples per pixel to mitigate bias, RCV achieves up to 10× higher rendering efficiency by allowing low-sample primal renderings while maintaining accurate gradients [S1, S2].

## How it works
**Inputs and Outputs:**
- **Inputs:** Current scene parameters $\theta_n$, previous control variate estimate $\langle F_{n-1} \rangle_{\text{CV}}$, previous primal rendering re-evaluated with current samples $\langle F_{n-1} \rangle_n$, running statistics (mean, variance, covariance) from Welford’s algorithm, and sample generation state (for CV-PSS) or light paths (for CV-PS) [S1, S2].
- **Outputs:** Current control variate estimate $\langle F_n \rangle_{\text{CV}}$, updated statistics, and the gradient estimate for the loss function [S2].

**Data Structures:**
- **Running Statistics:** Maintained per color channel [S2]. Fields: `count` (integer), `mean` (float), `M2` (float, sum of squared differences), `cov_M2` (float, sum of cross-products for covariance) [G].
- **Control Variate State:** $\langle F_{n-1} \rangle_{\text{CV}}$ (image buffer), $\alpha_{n-1}$ (scalar weight) [S1, S2].
- **Sample State (CV-PSS only):** Random number generator state vector [S1].

**Numbered Steps:**

1. **Initialize:** For $n=0$, set $\langle F_0 \rangle_{\text{CV}} := \langle F_0 \rangle_0$, where $\langle F_0 \rangle_0$ is the primal rendering using sample set 0 [S1, S2]. Initialize Welford statistics with $\langle F_0 \rangle_0$ [S1, S2].

2. **Primal Rendering (Current):** Render the scene with parameters $\theta_n$ using sample set $n$ to obtain $\langle F_n \rangle_n$ [S1, S2].
    - *CV-PSS:* Reset the random number generator state to match the end state of the previous iteration's second pass, then render twice [S1]. The first pass yields $\langle F_n \rangle_n$. The second pass yields $\langle F_{n-1} \rangle_n$ (previous parameters re-evaluated with current samples) [S2].
    - *CV-PS:* Reuse sampled light paths from $\langle F_{n-1} \rangle_{n-1}$ [S2]. Use BSDF adapters to evaluate the new BSDF parameters on the same path vertices [S2]. Compute $\langle F_n \rangle_n$ and $\langle F_{n-1} \rangle_n$ in a single kernel pass [S2].

3. **Estimate Statistics:** Update running estimates of $\text{Var}[\langle F_{n-1} \rangle_n]$, $\text{Var}[\langle F_{n-1} \rangle_{\text{CV}}]$, and $\text{Cov}[\langle F_n \rangle_n, \langle F_{n-1} \rangle_n]$ using an exponentially weighted variant of Welford’s algorithm [S1, S2].
    - *Note:* Statistics must be updated *after* computing $\langle F_n \rangle_{\text{CV}}$ to ensure $\alpha_n$ is statistically independent of $\langle F_{n-1} \rangle_{n-1}$, reducing bias [S1, S2].

4. **Compute Control Weight:** Calculate $\alpha_n$ using the estimated statistics:
    $$ \alpha_n = \frac{\text{Cov}[\langle F_n \rangle_n, \langle F_{n-1} \rangle_n]}{\text{Var}[\langle F_{n-1} \rangle_n] + \text{Var}[\langle F_{n-1} \rangle_{\text{CV}}]} $$
    Clamp $\alpha_n$ to $[0, 1]$ to prevent negative correlation exploitation and aid convergence when statistics are immature [S1, S2].

5. **Compute Control Variate Estimate:** Update the control variate:
    $$ \langle F_n \rangle_{\text{CV}} = \langle F_n \rangle_n + \alpha_n (\langle F_{n-1} \rangle_{\text{CV}} - \langle F_{n-1} \rangle_n) $$
    This combines the current primal rendering with the difference between the previous control variate and the previous primal rendering re-evaluated with current samples [S1, S2].

6. **Compute Gradient:** Estimate the gradient of the loss $L$ with respect to parameters $\theta$:
    $$ \langle \partial_\theta L(F_\theta, I_{\text{ref}}) \rangle = \langle \partial_\theta F_\theta \rangle_{\text{PRB}} \cdot \partial L(\langle F_\theta \rangle_{\text{CV}}, I_{\text{ref}}) $$
    where $\langle \partial_\theta F_\theta \rangle_{\text{PRB}}$ is the gradient of the forward rendering estimated using Path Replay Back-propagation (PRB), and $\partial L$ is the derivative of the loss function with respect to the control variate estimate [S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def recursive_control_variate_step(n, theta_n, theta_n_minus_1, prev_F_cv, prev_F_n, stats, sample_state, I_ref, decay=0.95):
    """
    One step of the Recursive Control Variate gradient estimator.
    
    Args:
        n: Current iteration index.
        theta_n: Current scene parameters.
        theta_n_minus_1: Scene parameters from iteration n-1.
        prev_F_cv: Control variate estimate from iteration n-1.
        prev_F_n: Primal rendering from iteration n-1, re-evaluated with samples n.
        stats: Dictionary containing running mean, M2, cov_M2 for variance/covariance estimation.
        sample_state: Random number generator state (used in CV-PSS).
        I_ref: Reference image for loss computation.
        decay: Exponential weighting factor for Welford's algorithm [G].
        
    Returns:
        F_cv: New control variate estimate.
        grad: Gradient estimate.
        stats: Updated statistics.
        sample_state: Updated sample state (if CV-PSS).
    """
    
    # Step 2: Primal Rendering
    # CV-PSS: Reset RNG state to match end of previous iteration's 2nd pass
    # CV-PS: Reuse paths with BSDF adapters
    F_n = render_scene(theta_n, sample_state)
    F_prev_n = render_scene(theta_n_minus_1, sample_state)
    
    # Step 3 & 4: Compute Control Weight using lagged statistics
    cov_Fn_Fprev_n = stats['cov_M2'] / stats['count']
    var_Fprev_n = stats['var_M2'] / stats['count']
    var_Fprev_cv = stats['var_cv_M2'] / stats['count']
    
    denominator = var_Fprev_n + var_Fprev_cv
    alpha_n = cov_Fn_Fprev_n / denominator if denominator > 0 else 0.0
    alpha_n = max(0.0, min(1.0, alpha_n))  # Clamp to [0, 1]
    
    # Step 5: Compute Control Variate Estimate
    F_cv = F_n + alpha_n * (prev_F_cv - F_prev_n)
    
    # Step 6: Compute Gradient
    grad_F = compute_prb_gradient(theta_n, sample_state)
    dL_dF = loss_derivative(F_cv, I_ref)
    grad = grad_F * dL_dF
    
    # Step 3 (cont): Update Statistics AFTER evaluating F_cv
    stats = update_exponential_welford(stats, F_n, F_prev_n, F_cv, alpha_n, decay)
    
    return F_cv, grad, stats, sample_state

def render_scene(theta, sample_state):
    """Standard path tracing or volume rendering step using theta and sample_state."""
    pass

def compute_prb_gradient(theta, sample_state):
    """Path Replay Back-propagation gradient estimation."""
    pass

def loss_derivative(F_cv, I_ref):
    """Computes derivative of loss L(F, I_ref) with respect to F_cv."""
    pass

def update_exponential_welford(stats, F_n, F_prev_n, F_cv, alpha_n, decay):
    """Exponentially weighted Welford update for mean, variance, and covariance [G]."""
    w = 1.0 - decay
    count = stats['count'] + 1
    stats['count'] = count
    
    # Update means
    mean_Fn = stats['mean_Fn']
    stats['mean_Fn'] = (1 - w) * mean_Fn + w * F_n
    mean_Fprev_n = stats['mean_Fprev_n']
    stats['mean_Fprev_n'] = (1 - w) * mean_Fprev_n + w * F_prev_n
    mean_Fprev_cv = stats['mean_Fprev_cv']
    stats['mean_Fprev_cv'] = (1 - w) * mean_Fprev_cv + w * F_cv
    
    # Update variances and covariance using exponential Welford recurrence [G]
    stats['var_M2'] = (1 - w) * (stats['var_M2'] + w * (F_n - mean_Fn) * (F_n - stats['mean_Fn']))
    stats['var_cv_M2'] = (1 - w) * (stats['var_cv_M2'] + w * (F_cv - mean_Fprev_cv) * (F_cv - stats['mean_Fprev_cv']))
    stats['cov_M2'] = (1 - w) * (stats['cov_M2'] + w * (F_n - mean_Fn) * (F_prev_n - mean_Fprev_n))
    
    return stats
```

**Parameters:**
- **Control Weight $\alpha_n$:** Clamped to $[0, 1]$ [S1, S2].
- **Sample Count:** Can be very low (e.g., 1–4 samples/pixel) because the control variate reduces noise [S2].
- **Loss Function:** L2 loss yields unbiased derivatives; other losses (L1, etc.) require the control variate to reduce bias [S2].

**Edge Cases and Pitfalls:**
- **Large Scene Changes:** If parameters change significantly between steps, correlation drops, $\alpha_n \to 0$, and previous information is discarded [S1].
- **Bias from Correlation:** $\alpha_n$ is correlated with $\langle F_{n-1} \rangle_{\text{CV}}$. Updating statistics *after* computing $\langle F_n \rangle_{\text{CV}}$ mitigates bias from $\langle F_{n-1} \rangle_{n-1}$ but not from all prior iterates [S1, S2].
- **Geometric Optimization:** Moving/deforming surfaces break path reuse in CV-PS and correlation in CV-PSS [S2].
- **Denoising:** Applying denoisers to primal images adds bias. Denoising the control variate estimate is preferred [S2].

## Subtopics

### [Heuristic Control Weights for Recursive Control Variates](11578-heuristic-control-weights-for-recursive-control-variates.md)
Heuristic Control Weights are simplified strategies for setting the control weight $\alpha_n$ in Recursive Control Variates for Inverse Rendering [11549-recursive-control-variates-for-inverse-rendering.md] without computing dynamic statistics. They serve as baseline heuristics to understand the failure modes of naive weight selection, contrasting with the adaptive weight update in [Recursive Control Variate Gradient Estimator](22686-recursive-control-variate-gradient-estimator.md).

### [Recursive Control Variate Gradient Estimator](22686-recursive-control-variate-gradient-estimator.md)
The Recursive Control Variate (CV) gradient estimator is a method for differentiable volume rendering that reduces variance and bias in non-L2 loss optimization by combining Path Replay Backpropagation (PRB) for the rendering derivative with a recursive control variate for the primal image estimate. It sets itself apart from standard estimators by exploiting the redundancy in primal rendering where consecutive gradient descent steps cause minuscule changes in the scene, leading to high correlation between subsequent renderings.

### Gradient Noise Reduction Pipeline
A two-stage post-processing and sampling strategy for differentiable Monte Carlo rendering that mitigates stochastic noise and gradient discontinuities to enable stable inverse optimization [S4]. It applies variance reduction strategies (importance/stratified sampling) during path tracing and gradient smoothing algorithms to handle discontinuities from occlusions and reflections [S4].

### CV-PSS (Primary Sample Space Control Variate)
A control variate implementation that reuses uniform random variates from primary sample space by re-seeding the sample generator to match the state from the previous iteration's second rendering pass [S1]. It performs two renderings per iteration, doubling the primal rendering cost (approx. 1/3 of total PRB cost) [S1]. It suffers from loss of correlation when scene parameters (roughness, IOR, extinction) affect path geometry [S1].

### CV-PS (Path Space Control Variate)
A sample reuse strategy using Path Space. It reuses sampled light paths instead of uniform variates, using BSDF adapters to evaluate two BSDFs with different parameters on the same path [S2]. It reduces primal rendering overheads from 2× to 1.6× compared to CV-PSS and allows fusing computation into a single GPU kernel [S2]. It requires extending media sampling to use a majorant bounding both states [S2].

## Operating characteristics
- **Time Complexity:** Constant per iteration, $O(1)$ relative to history length, as it only uses the immediate previous control variate [S1, S2].
- **Memory Complexity:** Constant, $O(1)$ storage for running statistics and previous image buffers [S1, S2].
- **Performance:** Primal rendering efficiency improves by a factor of up to 10 compared to prior work [S1, S2]. Allows using only a few samples per pixel (e.g., 1–4) instead of tens to hundreds [S2].
- **Scaling:** Noise reduction is proportional to correlation; unbounded potential as optimization reaches steady state, equivalent to rendering with a larger sample count without linear cost increase [S2].
- **Strengths:** Reduces variance and bias in gradients; enables stable optimization with low sample counts; works with non-L2 losses by reducing bias [S1, S2].
- **Limitations:** Requires small changes between optimization steps [S1, S2]. Geometric optimization is not supported in current implementations [S2]. CV-PSS doubles primal rendering cost [S1]. CV-PS requires BSDF adapters and majorant sampling for media [S2].
- **When to Use:** Inverse rendering with differentiable volume rendering where scene parameters change slowly between iterations [S1, S2].
- **When Not to Use:** When scene parameters change drastically between steps, or for geometric optimization involving moving/deforming surfaces [S1, S2].

## Background
Recursive Control Variates for Inverse Rendering was introduced by Baptiste Nicolet, Fabrice Rousselle, Jan Novák, Alexander Keller, Wenzel Jakob, and Thomas Müller in 2023 [S1, S2]. It builds on the theory of control variates [Fieller and Hartley 1954] and previous work on correlated sampling in differentiable rendering [Rousselle et al. 2016]. The method addresses the bias and variance issues in physically based differentiable rendering (PBDR) where gradient descent leads to high correlation between subsequent renderings [S1, S2]. It is implemented in Mitsuba 3, combined with PRB for textured surfaces/homogeneous volumes and DRT for heterogeneous volumes [S2].

## Sources
[S1] Recursive Control Variates for Inverse Rendering, https://doi.org/10.1145/3592139, fetched 2026-10-27
[S2] Recursive Control Variates for Inverse Rendering, https://research.nvidia.com/labs/rtr/publication/nicolet2023recursive/, fetched 2026-11-08
[S3] 基于物理的可微渲染综述, https://www.cjig.cn/zh/article/doi/10.11834/jig.230715/, fetched 2026-10-30
[S4] Physics Based Differentiable Rendering for Inverse Problems and Beyond, https://doi.org/10.52783/jes.7210, fetched 2026-10-26

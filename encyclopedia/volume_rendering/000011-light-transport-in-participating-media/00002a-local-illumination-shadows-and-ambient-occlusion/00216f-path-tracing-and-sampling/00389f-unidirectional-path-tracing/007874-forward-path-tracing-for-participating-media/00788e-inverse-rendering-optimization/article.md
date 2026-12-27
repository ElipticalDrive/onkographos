# Inverse Rendering Optimization

Also called: Gradient-based Inverse Rendering

## Overview
Inverse Rendering Optimization is an optimization framework that retrieves unknown scene parameters $\mathcal{M}$ (such as extinction coefficients or BRDFs) by minimizing the appearance loss between forward model predictions and ground-truth measurements [S1, unofficial]. It differs from standard forward path tracing by computing gradients of the rendering equation with respect to scene parameters, enabling iterative refinement of the scene model rather than just estimating radiance [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Scene parameters $\mathcal{M}$ (e.g., extinction coefficient $\beta$, BRDF), ground-truth intensity measurements $I^{\text{gt}}$, and a forward rendering technique $\mu_d$ (e.g., forward path tracing for participating media) [S1, unofficial].
*   **Outputs:** Optimized scene parameters $\hat{\mathcal{M}}$ [S1, unofficial].

**Data Structures:**
*   $\mathcal{M}$: Vector of unknown parameters $m_v$ for $v \in \{1, \dots, N_u\}$ [S1, unofficial].
*   $I^{\text{gt}}$: Vector of $N_d$ ground-truth intensity measurements [S1, unofficial].
*   $\mathcal{F}(\mathcal{M})$: Vector of forward model measurements, where $\mathcal{F}_d(\mathcal{M})$ corresponds to pixel $d$ [S1, unofficial].
*   $\{\bar{\mathbf{x}}^i\}_{i=1}^N$: Set of $N$ sampled light paths [S1, unofficial].

**Formulas:**
The forward model measurement for pixel $d$ is defined as the path integral [S1, unofficial]:
$$ \mathcal{F}_d(\mathcal{M}) \triangleq \int_{\mathcal{P}} f_d(\bar{x}|\mathcal{M}) d\bar{x} \quad (40) $$
where $f_d(\bar{x}|\mathcal{M})$ is the multiple contribution function (MCF) for pixel $d$ given parameters $\mathcal{M}$ [S1, unofficial].

The appearance loss is defined as [S1, unofficial]:
$$ \mathcal{L}(\mathcal{M}|I^{\text{gt}}) = \frac{1}{2} \|\mathcal{F}(\mathcal{M}) - I^{\text{gt}}\|^2 = \frac{1}{2} \sum_{d=1}^{N_d} |\mathcal{F}_d(\mathcal{M}) - I_d^{\text{gt}}|^2 \quad (41) $$

The optimization target is [S1, unofficial]:
$$ \hat{\mathcal{M}} = \arg \min_{\mathcal{M}} \mathcal{L}(\mathcal{M} | \mathbf{I}^{\text{gt}}) \approx \mathcal{M}^* \quad (42) $$

To solve this using gradient-based optimization, the gradient of the loss with respect to parameter $m_v$ is required [S1, unofficial]:
$$ \frac{\partial \mathcal{L}(\mathcal{M} | \mathbf{I}^{\text{gt}})}{\partial m_v} = \sum_{d=1}^{N_d} [\mathcal{F}_d(\mathcal{M}) - \mathbf{I}_d^{\text{gt}}] \frac{\partial \mathcal{F}_d(\mathcal{M})}{\partial m_v} \quad (43) $$

The term $[\mathcal{F}_d(\mathcal{M}) - \mathbf{I}_d^{\text{gt}}]$ is the estimation error, obtained by running the forward model [S1, unofficial]. The term $\frac{\partial \mathcal{F}_d(\mathcal{M})}{\partial m_v}$ is the derivative of the forward model [S1, unofficial].

This derivative is computed using the Path Score Function (PSF) $S_{v,d}(\bar{\mathbf{x}} | \mathcal{M})$ [S1, unofficial]:
$$ S_{v,d}(\bar{\mathbf{x}} | \mathcal{M}) \triangleq \frac{\partial}{\partial m_v} W_d(\mathbf{x}_{B-1}, \mathbf{x}_B) + \sum_{b=0}^{B-1} \frac{\partial}{\partial m_v} g_b(\mathbf{x}_{b-1}, \mathbf{x}_b, \mathbf{x}_{b+1}) / W_d(\mathbf{x}_{B-1}, \mathbf{x}_B) \quad (44) $$
where $W_d$ and $g_b$ are terms in the PSF formulation whose partial derivatives with respect to $m_v$ are required for the equations to be well-defined [S1, unofficial]. The derivative of the forward model with respect to parameter $m_v$ is given by the path integral [S1, unofficial]:
$$ \frac{\partial \mathcal{F}_d(\mathcal{M})}{\partial m_v} = \int_{\mathcal{P}} f_d(\bar{\mathbf{x}} | \mathcal{M}) \cdot S_{v,d}(\bar{\mathbf{x}} | \mathcal{M}) d\bar{\mathbf{x}} \quad (45) $$

**Numbered Steps:**
1.  Initialize scene parameters $\mathcal{M}$ [G].
2.  For each optimization iteration:
    a. Sample $N$ light paths $\{\bar{\mathbf{x}}^i\}_{i=1}^N$ according to the rendering technique $\mu_d(\bar{\mathbf{x}} | \mathcal{M})$ [S1, unofficial].
    b. For each pixel $d$, compute the forward model estimate $\mathcal{F}_d(\mathcal{M})$ using Monte Carlo integration over the sampled paths: $\frac{1}{N} \sum_{i=1}^N \frac{f_d(\bar{\mathbf{x}}^i|\mathcal{M})}{\mu_d(\bar{\mathbf{x}}^i|\mathcal{M})}$ [S1, unofficial].
    c. Compute the estimation error $[\mathcal{F}_d(\mathcal{M}) - \mathbf{I}_d^{\text{gt}}]$ [S1, unofficial].
    d. For each parameter $m_v$, estimate the derivative $\frac{\partial \mathcal{F}_d(\mathcal{M})}{\partial m_v}$ by Monte Carlo integrating the PSF over the sampled paths: $\frac{1}{N} \sum_{i=1}^N \frac{f_d(\bar{\mathbf{x}}^i|\mathcal{M})}{\mu_d(\bar{\mathbf{x}}^i|\mathcal{M})} S_{v,d}(\bar{\mathbf{x}}^i|\mathcal{M})$ [S1, unofficial].
    e. Compute the gradient of the loss $\frac{\partial \mathcal{L}}{\partial m_v}$ using Eq. (43) [S1, unofficial].
    f. Update $\mathcal{M}$ using a gradient-based optimizer (e.g., SGD, Adam) [G].
3.  Return $\hat{\mathcal{M}}$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def inverse_rendering_optimization(scene_params, ground_truth, num_iterations, num_paths, sample_paths_fn):
    """
    Optimizes scene parameters to match ground truth images using gradient-based inverse rendering.
    
    Args:
        scene_params: Initial scene parameters M.
        ground_truth: Vector of ground-truth intensity measurements I_gt.
        num_iterations: Number of optimization steps.
        num_paths: Number of light paths N to sample per iteration.
        sample_paths_fn: Function that returns N paths sampled from mu_d(M).
        
    Returns:
        Optimized scene parameters M_hat.
    """
    M = list(scene_params)
    N_d = len(ground_truth)
    N_u = len(scene_params)
    
    for iteration in range(num_iterations):
        paths = sample_paths_fn(M, num_paths)
        
        forward_estimates = [0.0] * N_d
        gradients = [0.0] * N_u
        
        for d in range(N_d):
            # Estimate forward model F_d(M) via Monte Carlo integration
            F_d = 0.0
            for path in paths:
                f_d = path.mcf # [G] Multiple Contribution Function f_d(x|M)
                mu_d = path.density # [G] Sampling density mu_d(x|M)
                F_d += f_d / mu_d
            F_d /= num_paths
            forward_estimates[d] = F_d
            
            # Compute estimation error
            error = F_d - ground_truth[d]
            
            # Estimate derivative dF_d/dm_v for each parameter v
            for v in range(N_u):
                dF_d_dm_v = 0.0
                for path in paths:
                    f_d = path.mcf
                    mu_d = path.density
                    S_v_d = path.psf[v] # [G] Path Score Function S_{v,d}(x|M) for parameter v
                    dF_d_dm_v += (f_d / mu_d) * S_v_d
                dF_d_dm_v /= num_paths
                
                # Accumulate gradient of loss w.r.t m_v
                gradients[v] += error * dF_d_dm_v
        
        # Update parameters using gradient descent [G]
        learning_rate = 0.01
        for v in range(N_u):
            M[v] -= learning_rate * gradients[v]
            
    return M
```

**Parameters:**
*   $N$: Number of light paths sampled per iteration. Not given in the sources.
*   Learning rate: Not given in the sources.

**Edge Cases and Pitfalls:**
*   The PSF formulation requires knowing the partial derivative of the SCFs with respect to $m_v$ [S1, unofficial].
*   Precision issues may arise if the estimation error is small or the derivative is noisy [G].
*   Degenerate input: If the forward model estimate is zero or near-zero, gradients may be unstable [G].

## Operating characteristics
*   **Time Complexity:** Depends on the number of optimization iterations, the number of parameters $N_u$, the number of pixels $N_d$, and the number of paths $N$ per iteration [G]. Each iteration requires $O(N_u \cdot N_d \cdot N)$ operations for gradient estimation [G].
*   **Memory Complexity:** Stores scene parameters, ground truth, and sampled paths [G]. Not given in the sources.
*   **Strengths:** Enables recovery of scene parameters from observed images [S1, unofficial]. Uses existing forward path tracing infrastructure [S1, unofficial].
*   **Limitations:** Computationally expensive due to repeated forward tracing and gradient estimation [S1, unofficial]. Requires differentiable SCFs [S1, unofficial].
*   **When to use:** When the goal is to retrieve scene parameters (e.g., extinction coefficient, BRDF) from ground-truth measurements [S1, unofficial].

## Background
Inverse rendering optimization is based on the work of Loeub et al. (2020) and builds upon the Path Score Function (PSF) introduced by Shem-Tov et al. (2020) [S1, unofficial]. It addresses the problem of retrieving 3D models of medium extinction coefficients or estimating surface BRDFs from pixel measurements [S1, unofficial].

## Sources
[S1] Accelerating Inverse Rendering By Using a GPU and Reuse of Light Paths, https://doi.org/10.48550/arxiv.2110.00085, fetched 2026-10-26 (unofficial)

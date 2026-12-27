# Hybrid Loss Gradient

Also called: Gradient Computation under Sparse Supervision, Sparse Gradient Estimation

## Overview
The Hybrid Loss Gradient computes gradients for sparse optimization in volume rendering and 3D Gaussian Splatting [S1, unofficial]. It stabilizes training under sparse pixel supervision by combining a pixel-wise Charbonnier $\ell_1$ term with a tile-level sparse Normalized Cross-Correlation (NCC) term [S1, unofficial]. It sets itself apart from dense optimization by maintaining gradient alignment with the full objective through importance sampling, and from pure photometric losses by incorporating structural consistency via NCC [S1, unofficial]. It builds on [Sparse Normalized Cross-Correlation (NCC) Loss](15693-sparse-normalized-cross-correlation-ncc-loss.md) [S1, unofficial].

## How it works
**Inputs:**
- $x$: Predicted pixel value [S1, unofficial].
- $y$: Ground truth pixel value [S1, unofficial].
- $\epsilon$: Small constant for numerical stability [S1, unofficial].
- Tile-level statistics: $\mu_x, \mu_y$ (means) and $\sigma_x^2, \sigma_y^2$ (variances) computed from sampled pixels within a tile [S1, unofficial].
- Historical gradient magnitudes: $E[|\nabla \ell_1|]$ and $E[|\nabla \ell_{NCC}|]$ [S1, unofficial].
- $\lambda, \tau_{ncc}$: Balancing parameters [S1, unofficial].

**Outputs:**
- Combined gradient $\frac{\partial L}{\partial x}$ [S1, unofficial].

**Data Structures:**
- Tile statistics are maintained per tile for the current batch of sampled pixels [S1, unofficial].
- Running averages for gradient magnitudes are maintained per parameter or globally [S1, unofficial].

**Steps:**
1. **Compute Pixel-wise $\ell_1$ Gradient:** Calculate the gradient of the Charbonnier loss [S1, unofficial].
2. **Compute Tile-level NCC Gradient:** Calculate the gradient of the sparse NCC loss, which measures correlation between prediction and ground truth within a tile [S1, unofficial].
3. **Adaptive Balancing:** Compute the balance coefficient $\lambda_{\tau_{ncc}}$ using the ratio of expected gradient magnitudes [S1, unofficial].
4. **Combine Gradients:** Compute the final hybrid gradient by weighting the $\ell_1$ and NCC gradients [S1, unofficial].

**Formulas:**
- Pixel-wise $\ell_1$ gradient: $\frac{\partial \ell_1}{\partial x} = \frac{x - y}{\sqrt{(x - y)^2 + \epsilon^2}}$ [S1, unofficial].
- Tile-level NCC gradient: $\frac{\partial \ell_{NCC}}{\partial x} = - \frac{x - \mu_x}{\sqrt{\sigma_x^2 + \epsilon}} \frac{y - \mu_y}{\sqrt{\sigma_y^2 + \epsilon}}$ [S1, unofficial].
- Balance coefficient: $\lambda_{\tau_{ncc}} = \text{clip}\left(\frac{E[|\nabla \ell_1|]}{E[|\nabla \ell_{NCC}|] + \epsilon}, 0, 1\right)$ [S1, unofficial].
- Combined gradient: $\frac{\partial L}{\partial x} = \lambda_{\tau_{ncc}} \frac{\partial \ell_1}{\partial x} - (1 - \lambda_{\tau_{ncc}}) \frac{\partial \ell_{NCC}}{\partial x}$ [S1, unofficial].

**Parameters:**
- $\epsilon$: Small constant, value not given in sources [S1, unofficial].
- $\lambda, \tau_{ncc}$: Balancing parameters, values not given in sources [S1, unofficial].

**Edge Cases:**
- Division by zero in NCC gradient if $\sigma_x^2 + \epsilon = 0$ or $\sigma_y^2 + \epsilon = 0$ is prevented by $\epsilon$ [S1, unofficial].
- If $E[|\nabla \ell_{NCC}|]$ is zero, the clip function handles the division by adding $\epsilon$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_hybrid_gradient(x, y, mu_x, mu_y, sigma_x_sq, sigma_y_sq, eps, mean_grad_l1, mean_grad_ncc):
    # Step 1: Pixel-wise L1 gradient
    grad_l1 = (x - y) / math.sqrt((x - y)**2 + eps**2)
    
    # Step 2: Tile-level NCC gradient
    norm_x = (x - mu_x) / math.sqrt(sigma_x_sq + eps)
    norm_y = (y - mu_y) / math.sqrt(sigma_y_sq + eps)
    grad_ncc = - (norm_x * norm_y)
    
    # Step 3: Adaptive balancing
    ratio = mean_grad_l1 / (mean_grad_ncc + eps)
    lambda_tau_ncc = max(0.0, min(1.0, ratio))
    
    # Step 4: Combine
    grad_L = lambda_tau_ncc * grad_l1 - (1 - lambda_tau_ncc) * grad_ncc
    
    return grad_L
```

## Subtopics

### Convergence Stability under Sparse Optimization
A structured sparse optimization scheme ensuring stochastic gradients remain aligned with the dense objective by using importance sampling weights [S1, unofficial]. It combines error-guided hard sampling and age-aware stable sampling to prioritize informative pixels while periodically revisiting under-sampled regions [S1, unofficial]. The gradient estimator is $\hat{g} = \frac{1}{|S|} \sum_{i \in S} w(i) \nabla \ell_i(\theta)$, where $w(i) = 1/p(i)$ for ideal importance sampling, ensuring $E[\hat{g}] \propto \nabla L(\theta)$ [S1, unofficial]. It also uses a moment-damped LM update with adaptive diagonal damping through the Adam second moment to improve local conditioning under sparse gradients [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Reduced compared to dense optimization due to sparse pixel sampling. The sampling rate $r_{tile}$ and view number $K_t$ are scheduled to decrease over time, reducing computation as optimization converges [S1, unofficial].
- **Memory Complexity:** Lower memory usage due to processing only sampled pixels per tile [S1, unofficial].
- **Performance:** Accelerates 3D Gaussian Splatting training without noticeable convergence degradation. Tested on NVIDIA RTX 5090 GPU [S1, unofficial].
- **Strengths:** Stabilizes training under sparse supervision, preserves fine details via NCC, and reduces computational cost [S1, unofficial].
- **Limitations:** Requires careful tuning of sampling schedules and balancing parameters. Performance may vary with scene complexity and sampling density [S1, unofficial].
- **When to use:** When training 3D Gaussian Splatting or similar radiance field methods with sparse supervision to save computation while maintaining quality [S1, unofficial].
- **When not to use:** When dense supervision is available and computational resources are not a constraint, or when the scene has very low texture variation making NCC less effective [S1, unofficial].

## Background
Originated in the TurboGS paper (2026) by Höllein et al., which accelerates 3D Gaussian Splatting via error-guided sparse pixel sampling and optimization [S1, unofficial]. It addresses the challenge of stable optimization when only a subset of pixels is used for gradient computation [S1, unofficial].

## Sources
[S1] TurboGS: Accelerating 3D Gaussian Splatting via Error-Guided Sparse Pixel Sampling and Optimization, https://doi.org/10.48550/arXiv.2606.15924, fetched 2026-10-29 (unofficial)

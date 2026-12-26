# Temporal 3D Gaussian Splatting

Also called: Li et al

## Overview
Temporal 3D Gaussian Splatting extends static 3D Gaussian Splatting to handle dynamic scenes by parameterizing Gaussian attributes as functions of time [S1]. It solves the problem of modeling emerging, vanishing, or moving content that static splatting cannot represent [S1]. It sets itself apart from sibling methods by using explicit temporal radial basis functions for opacity and polynomial functions for motion and rotation, rather than neural deformation fields or canonical space mappings [S1]. It builds on [Dynamic and Temporal Modeling](9265-dynamic-and-temporal-modeling.md) [G].

## How it works
**Inputs:** A sequence of training images with known camera poses and timestamps $t$ [S1].
**Outputs:** A set of 3D Gaussians with time-dependent attributes [S1].

**Data Structures:**
Each Gaussian stores a base color $\mathbf{c}_{\text{base}}$, a view-related feature vector $\mathbf{f}_{\text{view}}$, a time-related feature vector $\mathbf{f}_{\text{time}}$, parameters for polynomial motion and rotation, base opacity $\alpha$, scale $\mathbf{s}$, and temporal parameters including center time $t'_i$, width $\sigma_i$, and a static/dynamic flag $g_i$ [S1][S2, unofficial]. The width is stored as $\sigma_i = \text{clip}(\exp(\rho_i), \sigma_{\min}, \sigma_{\max})$ [S2, unofficial].

**Formulas:**
*   Polynomial motion/rotation: $\mathbf{p}(t) = \sum_{k=0}^{N} \mathbf{a}_k t^k$ [G]. The exact degree $N$ and coefficient initialization are not given in the sources.
*   Color residual: $\mathbf{c}_{\text{res}} = \text{MLP}([\mathbf{f}_{\text{view}}, \mathbf{f}_{\text{time}}])$ [S1].
*   Final color: $\mathbf{c}(t, \mathbf{v}) = \mathbf{c}_{\text{base}} + \mathbf{c}_{\text{res}}$ [S1].
*   Temporal opacity weight: $w_i(t) = \exp\left(-\frac{1}{2} \left(\frac{t - t'_i}{\sigma_i + \epsilon}\right)^2\right)$ [S2, unofficial].
*   Effective opacity: $o_i(t) = -(1 - g_i) + g_i w_i(t) o_i$ [S2, unofficial].

**Method Steps:**
1.  **Temporal Opacity Modeling:** A temporal radial basis function modulates opacity to model content that emerges or vanishes over time [S1]. The exact functional form is not specified in the sources [G].
2.  **Motion and Rotation Parameterization:** Polynomial functions model the motion and rotation of 3D Gaussians over time [S1].
3.  **Color Representation:** Spherical harmonics are replaced by a feature-based approach [S1]. The final color is computed by adding an MLP-computed residual to the base color [S1].
4.  **Optimization and Initialization:** Optimization iterates between static and dynamic phases [S1]. New 3D Gaussians are sampled at under-optimized positions based on training error and coarse depth [S1]. The loss function includes temporal smoothness loss and KNN rigid loss [S1]. Adaptive timestep scaling is applied during optimization [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def evaluate_polynomial(coeffs, t):
    """Evaluates a polynomial of time t given coefficient vectors [G]."""
    result = coeffs[0]
    for k in range(1, len(coeffs)):
        result += coeffs[k] * (t ** k)
    return result

def apply_mlp(features, W1, b1, W2, b2):
    """Standard 2-layer feedforward network with ReLU activations [G]."""
    h1 = [max(0.0, sum(f * w for f, w in zip(features, W1[j])) + b1[j]) for j in range(len(b1))]
    h2 = [max(0.0, sum(h * w for h, w in zip(h1, W2[j])) + b2[j]) for j in range(len(b2))]
    return h2

def temporal_rbf(t, center, width, eps=1e-4):
    """Standard Gaussian radial basis function with epsilon guard [G]."""
    return math.exp(-0.5 * ((t - center) / (width + eps)) ** 2)

def compute_color(base_color, view_feat, time_feat, W1, b1, W2, b2):
    combined = list(view_feat) + list(time_feat)
    residual = apply_mlp(combined, W1, b1, W2, b2)
    return [base_color[i] + residual[i] for i in range(len(base_color))]

def compute_position(position_coeffs, t):
    return evaluate_polynomial(position_coeffs, t)

def compute_rotation(rotation_coeffs, t):
    raw_q = evaluate_polynomial(rotation_coeffs, t)
    norm = math.sqrt(sum(x**2 for x in raw_q))
    return [x / norm for x in raw_q]

def compute_effective_opacity(base_opacity, t, t_center, t_width, g_i):
    weight = temporal_rbf(t, t_center, t_width)
    return -(1 - g_i) + g_i * weight * base_opacity
```

## Subtopics

### Soft Temporal Support
A mechanism to assign a positive temporal duration to dynamic Gaussians so they smoothly appear and disappear, modeling visibility changes and occlusions [S2, unofficial]. It defines a temporal weight $w_i(t)$ and effective opacity $o_i(t)$ [S2, unofficial]. The temporal weight is computed as $w_i(t) = \exp\left(-\frac{1}{2} \left(\frac{t - t'_i}{\sigma_i + \epsilon}\right)^2\right)$, where $\epsilon$ prevents division by zero [S2, unofficial]. The effective opacity is defined as $o_i(t) = -(1 - g_i) + g_i w_i(t) o_i$, where $g_i=1$ for dynamic Gaussians and $g_i=0$ for static ones [S2, unofficial]. During rendering, the original opacity $o_i$ is replaced with $o_i(t)$ in the standard alpha compositing process [S2, unofficial]. The temporal duration parameter is stored as $\sigma_i = \text{clip}(\exp(\rho_i), \sigma_{\min}, \sigma_{\max})$ [S2, unofficial]. This temporal window is differentiable with respect to $\nu_i, a_i, t'_i$, and $\rho_i$ [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Explicitly models emerging and vanishing scene content [S1]. Replaces spherical harmonics with MLPs for a potentially more flexible color representation [S1].
*   **Limitations:** Relies on polynomial functions for motion, which may not capture complex non-linear dynamics as effectively as neural deformation fields [S1]. The specific implementation details of the temporal RBF and MLP are not fully specified in the provided notes [G].

## Background
The method originated from Li et al. [78], as cited in [S1]. It is part of the broader effort to extend 3D Gaussian Splatting to dynamic scenes, following the shared family principles of temporal parameterization and rendering with dynamics [S1].

## Sources
[S1] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S2] Mobile-4DGS: Unified Static-Dynamic Real-time Mobile Gaussian Splatting, https://arxiv.org/abs/2610.05289, fetched 2026-10-29 (unofficial)

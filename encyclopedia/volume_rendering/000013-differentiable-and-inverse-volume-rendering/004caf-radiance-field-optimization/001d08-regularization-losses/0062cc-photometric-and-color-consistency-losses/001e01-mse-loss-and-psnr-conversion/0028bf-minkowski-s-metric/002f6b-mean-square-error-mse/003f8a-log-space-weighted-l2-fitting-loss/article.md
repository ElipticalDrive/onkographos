# Log-Space Weighted L2 Fitting Loss


## Overview
A regularization loss function used in radiance-field optimization to fit scattering phase functions, designed to handle asymmetric directional importance [S1, unofficial]. It differs from standard MSE by operating in log-space and applying directional weights to prioritize specific angular regions, such as backward scattering [S1, unofficial].

## How it works
The method computes a weighted L2 loss on the logarithm of predicted and target phase function values, with angular weights that account for spherical integration and backward scattering bias [S1, unofficial].

### Inputs and Outputs
- **Inputs**: Predicted phase function $\phi(\theta)$, target phase function $\phi_{\text{Mie}}(\theta)$, and angle array $\theta$ [S1, unofficial].
- **Outputs**: Scalar loss value $E_{\text{AS}}$ [S1, unofficial].

### Data Structures
- **Values**: Floating-point arrays [G]. Inputs must be strictly positive for the logarithm [G]. If non-positive values are possible, a small epsilon is added before logging, or the loss is masked [G].

### Formulas and Steps
$$E_{\text{AS}} = \sum_{\theta} |\cos(\theta)| \sin(\theta) \cdot (\log \phi(\theta) - \log \phi_{\text{Mie}}(\theta))^2$$

Where:
- $\phi(\theta)$: Predicted phase function value at angle $\theta$ [S1, unofficial].
- $\phi_{\text{Mie}}(\theta)$: Target Mie scattering phase function value [S1, unofficial].
- $|\cos(\theta)| \sin(\theta)$: Angular weight [S1, unofficial]. $\sin(\theta)$ accounts for sphere integration, and $|\cos(\theta)|$ increases the influence of backward directions ($\theta \approx \pi$) and forward directions ($\theta \approx 0$) [S1, unofficial].

1. Compute the logarithm of the predicted and target phase function values [G].
2. Calculate the difference between the log-transformed values [G].
3. Compute the angular weight for each angle $\theta$ as $|\cos(\theta)| \sin(\theta)$ [S1, unofficial].
4. Multiply the squared log-difference by the angular weight [G].
5. Sum the weighted squared differences over all angles to obtain the loss $E_{\text{AS}}$ [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def log_space_weighted_l2_directional(phi_pred, phi_target, angles):
    eps = 1e-8
    loss = 0.0
    for p_pred, p_target, theta in zip(phi_pred, phi_target, angles):
        p_pred = max(p_pred, eps)
        p_target = max(p_target, eps)
        log_diff = math.log(p_pred) - math.log(p_target)
        weight = abs(math.cos(theta)) * math.sin(theta)
        loss += weight * (log_diff ** 2)
    return loss
```

### Parameters
- **$\epsilon$**: Not given in the sources [S1, unofficial].
- **Loss Weight**: Not given in the sources [S1, unofficial].

### Edge Cases and Pitfalls
- **Log of Zero/Negative**: Standard L2 on log-transformed values diverges if predictions or targets are $\le 0$ [G].
- **Precision**: Floating-point underflow in log-space may occur for very small phase values; clamping mitigates this [G].

## Subtopics

### [Gradient-weighted L2 Loss](17259-gradient-weighted-l2-loss.md)
A regularization technique for differentiable volume rendering that stabilizes training on high dynamic range and noisy raw images [G]. It approximates the gradient of a tonemapped loss by weighting the standard L2 residual by the derivative of the tone curve, dynamically suppressing gradients in bright regions and enhancing supervision in dark regions [G]. It sets itself apart from standard MSE by addressing the inadequacy of uniform weighting in scenes with large intensity variations [G].

## Operating characteristics
- **Time Complexity**: $O(N)$ where $N$ is the number of angular samples [G].
- **Memory Complexity**: $O(N)$ to store intermediate residuals and weights [G].
- **Strengths**: Stabilizes fitting in high dynamic range conditions; handles asymmetric directional importance [S1, unofficial].
- **Limitations**: Requires positive inputs for log-space variants; sensitive to $\epsilon$ choice [G].
- **When to Use**: Fitting scattering phase functions with angular bias [S1, unofficial].
- **When Not to Use**: When data contains non-positive values without masking [G].

## Background
The directional log-space L2 loss was introduced in the context of approximating Mie scattering functions for fog and cloud rendering, where maintaining accurate mean cosine and backward scattering influence is critical [S1, unofficial].

## Sources
[S1] An Approximate Mie Scattering Function for Fog and Cloud Rendering, https://research.nvidia.com/labs/rtr/approximate-mie/publications/approximate-mie.pdf, fetched 2026-10-27 (unofficial)

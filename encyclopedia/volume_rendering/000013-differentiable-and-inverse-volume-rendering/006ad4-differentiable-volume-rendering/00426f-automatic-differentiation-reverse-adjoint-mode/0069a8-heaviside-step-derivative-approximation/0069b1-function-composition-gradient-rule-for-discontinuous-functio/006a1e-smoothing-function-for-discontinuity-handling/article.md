# Smoothing Function for Discontinuity Handling

Also called: Activation Function, DiffeRT2d smoothing, Differentiable Ray Tracing Discontinuity Smoothing, Discontinuity Smoothing for Differentiable Ray Tracing, Smoothing Local Discontinuities

## Overview
This method replaces discontinuous Boolean checks, such as occlusion tests and convergence criteria in ray tracing, with continuous, differentiable approximations to enable gradient-based optimization [S1]. It differs from [Adelta (Autodiff for Discontinuous Programs)](20434-adelta-autodiff-for-discontinuous-programs.md) by modifying the forward function itself via parameterized smoothing rather than using a specialized backward pass or delta-rule approximation for the gradient [S1].

## How it works
**Inputs and Outputs:**
- Input: A scalar value $x$ representing a comparison difference (e.g., distance residual, coordinate difference) and a smoothing parameter $\alpha \in \mathbb{R}^+$ [S1].
- Output: A scalar value $s(x; \alpha) \in [0, 1]$ representing the smoothed weight or probability of the condition being true [S1].

**Data Structures:**
The method operates on scalar values or element-wise on arrays [S1]. No complex layouts, fields, or bit packing are required [S1].

**Numbered Steps:**
1. Identify discontinuous functions in the ray tracing logic, such as occlusion conditions modeled by a unit step function $\theta(x)$, where $\theta(x) = 1$ if $x > 0$ and $0$ otherwise [S1].
2. Replace any conditional check (e.g., $x_0 > x_1$) with the smoothed function $s(x_0 - x_1; \alpha)$ [S1].
3. For convergence checks in iterative path finding, compare the loss function to zero using the smoothing function $s(\text{loss}; \alpha)$ instead of a strict zero-check [S1].
4. Select a base smoothing function that satisfies constraints C1-C4 [S1].
5. Scale the input by $\alpha$ before applying the base function: $s(x; \alpha) = s(\alpha x)$ [S1].

**Formulas:**
The general scaling rule is defined as [S1]:
$$ s(x; \alpha) = s(\alpha x) $$
where $s$ denotes the base smoothing function, $x$ is the input difference, and $\alpha$ is the sharpness parameter [S1].

Two specific implementations satisfy all constraints [S1]:
1. **Sigmoid:**
   $$ \text{sigmoid}(x; \alpha) = \frac{1}{1 + e^{-\alpha x}} $$
   This function is smooth but computationally more expensive [S1].
2. **Hard Sigmoid:**
   $$ \text{hard\_sigmoid}(x; \alpha) = \frac{\text{relu6}(\alpha x + 3)}{6} $$
   where
   $$ \text{relu6}(x) = \min(\max(0, x), 6) $$
   This function is computationally cheaper but has a non-continuous derivative at $x = \pm 3/\alpha$ [S1].

**Constraints:**
The smoothing function $s(x; \alpha)$ must satisfy four constraints [S1]:
1. **Bounds (C1):** $\lim_{x \to -\infty} s(x; \alpha) = 0$ and $\lim_{x \to +\infty} s(x; \alpha) = 1$ [S1].
2. **Monotonicity (C2):** $s(\cdot; \alpha)$ must be monotonically increasing to prevent local minima in minimization problems [S1].
3. **Center (C3):** $s(0; \alpha) = 1/2$ [S1].
4. **Symmetry (C4):** $s(x; \alpha) - s(0; \alpha) = s(0; \alpha) - s(-x; \alpha)$, ensuring symmetry around the origin [S1].

**Parameters:**
- $\alpha$: A positive real parameter ($\alpha > 0$) controlling the sharpness of the transition [S1]. As $\alpha$ increases, the function approaches the discontinuous step function; small $\alpha$ provides heavy smoothing [S1].
- Typical values: Not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def relu6(x):
    """Clamps x to the range [0, 6]."""
    if x < 0.0:
        return 0.0
    elif x > 6.0:
        return 6.0
    else:
        return x

def hard_sigmoid(x, alpha):
    """Computes the hard sigmoid smoothing function."""
    scaled_x = alpha * x
    y = scaled_x + 3.0
    val = relu6(y)
    return val / 6.0

def sigmoid(x, alpha):
    """Computes the sigmoid smoothing function."""
    exponent = -alpha * x
    if exponent > 700.0:
        return 1.0
    elif exponent < -700.0:
        return 0.0
    else:
        return 1.0 / (1.0 + math.exp(exponent))

def smooth_check(condition_value, alpha, method='hard_sigmoid'):
    """Replaces a discontinuous boolean check with a smooth approximation."""
    if method == 'sigmoid':
        return sigmoid(condition_value, alpha)
    elif method == 'hard_sigmoid':
        return hard_sigmoid(condition_value, alpha)
    else:
        raise ValueError("Unknown method")
```

**Edge Cases and Pitfalls:**
- The hard sigmoid has a non-continuous derivative at $x = \pm 3/\alpha$, which may affect gradient quality compared to the smooth sigmoid [S1].
- The parameter $\alpha$ must be positive [S1].
- The output is interpreted as a Boolean via a threshold: values close to 1 map to true, values close to 0 to false, and intermediate values represent uncertainty [S1].
- Precision limits in exponential evaluation require guards for large negative exponents [G].

## Subtopics

### Logistic Prior Smoothing (Sigmoid Approximation)
A differentiable rendering technique where the Heaviside step function is smoothed by adding noise drawn from a Logistic distribution, resulting in a Sigmoid activation function [S2, unofficial]. The mathematical formulation is $sigmoid(x) = E[H(x + Z)]$ where $Z \sim Logistic(0, 1)$ [S2, unofficial]. SoftRas uses this approach for rasterization smoothing, replacing Z-buffering with softmax for aggregation [S2, unofficial]. This strategy is historically linked to OpenDR and SoftRas, which employ similar smoothing priors [S2, unofficial].

## Operating characteristics
- **Time Complexity:** The hard sigmoid is computationally cheaper than the sigmoid due to the absence of exponential operations [S1].
- **Memory Complexity:** Minimal, as it operates on scalars or element-wise arrays [S1].
- **Measured Performance:** Not given in the sources.
- **Scaling:** Increasing $\alpha$ progressively sharpens the approximation toward the discontinuous step function [S1].
- **Strengths:** Enables gradient-based optimization in ray tracing by eliminating zero-gradient regions caused by discontinuities [S1]. The parameter $\alpha$ allows progressive insertion of objects or refinement of the solution [S1].
- **Limitations:** The hard sigmoid lacks continuous differentiability at specific points [S1]. The choice of smoothing function involves a trade-off between computational cost and gradient smoothness [S1].
- **When to use:** When performing gradient-based optimization on ray tracing problems involving occlusion or convergence checks [S1].
- **When not to use:** When exact differentiability is required at all points and computational cost is not a primary concern (use sigmoid instead) [S1].

## Background
The method originates from the work on Fully Differentiable Ray Tracing for radio network optimization [S1]. It was introduced in the paper "Fully Differentiable Ray Tracing via Discontinuity Smoothing for Radio Network Optimization" (2024) [S1]. The technique is implemented in the DiffeRT2d Python package and toolbox [S1]. The term "activation function" is used in the ML community and the DiffeRT2d package to refer to this smoothing function [S1]. The framework is applicable to both 2D and 3D scenes [S1].

## Sources
[S1] Fully Differentiable Ray Tracing via Discontinuity Smoothing for Radio Network Optimization, https://doi.org/10.23919/eucap60739.2024.10501570, fetched 2026-10-29
[S2] Differentiable Rendering with Perturbed Optimizers, https://core.ac.uk/works/403056225, fetched 2026-10-29 (unofficial)

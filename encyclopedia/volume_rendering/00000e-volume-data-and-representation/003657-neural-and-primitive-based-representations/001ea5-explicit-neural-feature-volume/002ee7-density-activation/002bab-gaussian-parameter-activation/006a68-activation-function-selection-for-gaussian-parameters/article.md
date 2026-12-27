# Activation Function Selection for Gaussian Parameters

Also called: Choice of activation function applied to Gaussian intensity parameters, Gaussian Parameter Activation Functions, Intensity Activation Functions, Sigmoid for Intensity, Exponential for Scaling, Softmax vs Sigmoid Activation Ablation

## Overview
This method defines the specific non-linear transformations applied to raw neural network outputs (pre-activations) to produce valid Gaussian intensity and scaling parameters [S1]. It solves the problem of ensuring physical validity (non-negative scales, bounded intensities) while optimizing reconstruction quality [G]. It is distinguished from sibling methods by ablation studies showing that sigmoid outperforms tanh for intensity parameters [S1], exponential performs slightly better than sigmoid for scaling [S1], and sigmoid yields lower Chamfer Distance than softmax in surface reconstruction contexts [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** Raw pre-activation values $z$ from the network for intensity and scaling parameters [S1].
*   **Output:** Transformed intensity and scaling parameters from the raw pre-activations [S1].

**Data Structures:**
*   The raw outputs are typically stored as floating-point tensors [G]. No specific bit-packing is mandated by the activation choice itself, but the output values must be interpreted as continuous real numbers [G].

**Steps:**
1.  **Intensity Activation:** Apply the sigmoid function to the raw intensity pre-activation $z_I$ [S1].
    $$ I = \sigma(z_I) = \frac{1}{1 + e^{-z_I}} $$
    This maps the output to $(0, 1)$, suitable for intensity/opacity representation [G].
2.  **Scaling Activation:** Apply the exponential function to the raw scaling pre-activation $z_S$ [S1].
    $$ s = \exp(z_S) $$
    This maps the output to $(0, \infty)$, which is required for valid Gaussian covariance scales [G].

**Parameters:**
*   None specific to the activation function itself [G].

**Edge Cases and Pitfalls:**
*   **Tanh for Intensity:** Using the hyperbolic tangent (tanh) activation for intensity parameters leads to significantly worse reconstruction performance compared to sigmoid [S1]. Tanh outputs values in $(-1, 1)$, which may require additional shifting/scaling and introduces optimization difficulties for bounded positive quantities like intensity/opacity [G].
*   **Softmax for Scaling/Intensity:** Softmax forces the network to softly select a specific resolution or distribute values across a set, resulting in higher Chamfer Distance (0.74) compared to Sigmoid (0.65) in surface reconstruction contexts [S2].
*   **Numerical Stability:** Large learning rates for scaling parameters can cause numerical instability (NaN values) during optimization, though this is a training hyperparameter issue rather than an activation function flaw [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def activate_intensity(z_I: float) -> float:
    """Applies sigmoid activation to intensity pre-activation. Returns value in (0, 1)."""
    return 1.0 / (1.0 + math.exp(-z_I))

def activate_scaling(z_S: float) -> float:
    """Applies exponential activation to scaling pre-activation. Returns value in (0, inf)."""
    return math.exp(z_S)
```

## Subtopics

### Intensity Activation
Applies sigmoid to raw intensity outputs [S1]. It is distinguished from tanh by significantly better reconstruction quality [S1]. Choose it for standard intensity/opacity regression [G]. See [Gaussian Parameter Extraction](18825-gaussian-parameter-extraction.md) [G].

### Scaling Activation
Applies exponential to raw scaling outputs [S1]. It is distinguished from sigmoid by slightly better performance, though both are comparable [S1]. Choose it for standard scale regression [G]. See [Gaussian Parameter Extraction](18825-gaussian-parameter-extraction.md) [G].

### Softmax Activation
Distributes values across a set to softly select a resolution [S2]. It is distinguished from sigmoid by higher Chamfer Distance (0.74 vs 0.65) [S2]. Avoid it for single-value parameter regression [G]. See [Gaussian Parameter Extraction](18825-gaussian-parameter-extraction.md) [G].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per parameter [G]. Sigmoid and exponential are standard mathematical operations with negligible overhead [G].
*   **Memory Complexity:** $O(1)$ additional memory per parameter [G].
*   **Measured Performance:**
    *   **Intensity:** Sigmoid outperforms tanh significantly [S1].
    *   **Scaling:** Exponential performs slightly better than sigmoid, but the difference is small [S1].
    *   **Surface Reconstruction:** Sigmoid yields a Chamfer Distance of 0.65, while Softmax yields 0.74 [S2].
*   **Strengths:** Ensures physical validity (positivity for scales, boundedness for intensity) [G].
*   **Limitations:** Tanh is a poor choice for intensity [S1]. Softmax is suboptimal for single-value parameter regression [G].
*   **When to use:** Standard practice for 3D Gaussian Splatting and related explicit neural feature volume methods [G].
*   **When not to use:** Do not use tanh for intensity or softmax for single-value scaling/intensity unless specific multi-class or multi-resolution selection is required [S1, S2].

## Background
This method originates from ablation studies on activation functions for Gaussian parameters in sparse-view CT reconstruction [S1] and hash-encoded neural surface reconstruction [S2]. The specific comparison of sigmoid vs. tanh for intensity and sigmoid vs. exponential for scaling is detailed in "3DGR-CT: Sparse-view CT reconstruction with a 3D Gaussian representation" [S1]. The comparison of sigmoid vs. softmax in the context of hash-encoded neural surface reconstruction is detailed in "Spatially-Adaptive Hash Encodings for Neural Surface Reconstruction" [S2].

## Sources
[S1] 3DGR-CT: Sparse-view CT reconstruction with a 3D Gaussian representation, https://doi.org/10.1016/j.media.2025.103585, fetched 2026-10-26
[S2] Spatially-Adaptive Hash Encodings for Neural Surface Reconstruction, https://doi.org/10.1109/wacv61041.2025.00293, fetched 2026-10-26

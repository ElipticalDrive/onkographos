# Sigmoid Function with Jacobian

Also called: Logistic Function, Logistic Sigmoid, Sigmoid Function, Sigmoid derivative

## Overview
Computes the logistic sigmoid function and its first derivative (Jacobian) for a given scalar input [S2, unofficial]. It maps real-valued inputs to the interval $(0, 1)$, providing a smooth, differentiable approximation of a step function [G]. It is specifically used in differentiable rendering for soft boundary evaluation, such as determining if a pixel lies inside a triangle [S1].

## How it works
**Inputs and outputs:**
- Input: A scalar value $x \in \mathbb{R}$.
- Outputs: A tuple $(s, j)$ where $s$ is the sigmoid value and $j$ is the derivative value [S2, unofficial].

**Data structures:**
- No complex data structures; operates on scalar floats [G].

**Steps:**
1. Compute the exponential term $e^{-x}$ [G].
2. Compute the sigmoid value $s = \frac{1}{1 + e^{-x}}$ [S2, unofficial].
3. Compute the Jacobian (derivative) $j = s(1 - s)$ [S2, unofficial].

**Formulas:**
$$ s = \sigma(x) = \frac{1}{1 + e^{-x}} $$
$$ j = \sigma'(x) = s(1 - s) $$

**Parameters:**
- None. The standard logistic sigmoid has no adjustable parameters [G].

**Edge cases and pitfalls:**
- **Numerical Stability:** For large positive $x$, $e^{-x}$ underflows to $0$, yielding $s \approx 1$ [G]. For large negative $x$, $e^{-x}$ overflows, causing division by zero or infinity if not handled [G]. In practice, implementations often clamp $x$ or use the identity $\sigma(x) = \frac{e^x}{1+e^x}$ for $x < 0$ to maintain precision [G].
- **Gradient Vanishing:** As $|x| \to \infty$, $j \to 0$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sigmoid_with_jacobian(x: float) -> tuple:
    # Compute sigmoid with numerical stability guard
    if x >= 0:
        z = math.exp(-x)
        s = 1.0 / (1.0 + z)
    else:
        z = math.exp(x)
        s = z / (1.0 + z)
    
    # Compute Jacobian (derivative)
    j = s * (1.0 - s)
    
    return s, j
```

## Subtopics

### [Inverse Sigmoid Function](7961-inverse-sigmoid-function.md)
Computes the inverse of the sigmoid function (logit) for a given input tensor. Unlike the parent [Sigmoid Function with Jacobian](6497-sigmoid-function-with-jacobian.md) which maps reals to probabilities, this method performs the reverse transformation [G].

## Operating characteristics
- **Time Complexity:** $O(1)$ per sample. Requires one exponential and a few arithmetic operations [G].
- **Memory Complexity:** $O(1)$. No lookup table storage is required; it is computed on the fly [G].
- **Strengths:** Fully differentiable, allowing gradient-based optimization in differentiable renderers [S1]. Simple to implement [G].
- **Limitations:** Fixed shape without adjustable parameters [G]. Cannot model multi-modal distributions or specific feature ranges as flexibly as parameterized alternatives [G].
- **When to use:** When a smooth, differentiable soft threshold is needed, particularly in differentiable rendering pipelines [S1].
- **When not to use:** When specific control over the width or center of the transition region is required [G].

## Background
The logistic sigmoid function, denoted as $FL(x)$, corresponds to the logistic distribution [S1]. It has become a popular choice in differentiable renderers for softly evaluating geometric boundaries, such as determining if a pixel lies inside a triangle or the occupancy of a pixel given a set of faces [S1]. It is frequently referred to as "the" sigmoid in modern literature, though this is a specific case of the more general sigmoid terminology [S1].

## Sources
[S1] GenDR: A Generalized Differentiable Renderer, https://doi.org/10.1109/cvpr52688.2022.00397, fetched 2026-10-26
[S2] wanmeihuali/taichi_3d_gaussian_splatting, https://github.com/wanmeihuali/taichi_3d_gaussian_splatting, fetched 2026-10-27 (unofficial)

# Surface SDF Loss
## Overview
The Surface SDF Loss is a regularization term applied during the training of Signed Distance Field (SDF) networks to penalize predicted distance values at specified surface points [S1, unofficial]. It operates alongside the [SDF Loss](17752-sdf-loss.md) by adding a penalty term to the total loss function, distinguishing it from occupancy-based or smoothness regularization methods [S1, unofficial][S2]. Builds on [Regularization and Gradient Losses](17793-regularization-and-gradient-losses.md) [G].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of 3D query points $\mathbf{x}$ (labeled `surface_sdf` in the source) and a weighting factor $\lambda$ [S1, unofficial].
*   **Output:** A scalar loss value $\mathcal{L}_{surface\_sdf}$ [S1, unofficial].

**Data Structures:**
*   **Query Points:** A list or tensor of $N$ points $\mathbf{x}_i \in \mathbb{R}^3$ [G].
*   **Network:** A function $f_\theta(\mathbf{x})$ returning a scalar SDF prediction [G].

**Steps:**
1. Verify the input point set is not `None` or empty [S1, unofficial].
2. Evaluate the SDF network at each query point to obtain predictions $s_i = f_\theta(\mathbf{x}_i)$ [G].
3. Compute the mean of the absolute predictions: $\frac{1}{N} \sum_{i=1}^{N} |s_i|$ [S1, unofficial].
4. Multiply the result by the weighting factor $\lambda$ to produce $\mathcal{L}_{surface\_sdf}$ [S1, unofficial].

**Formula:**
$$ \mathcal{L}_{surface\_sdf} = \lambda \cdot \frac{1}{N} \sum_{i=1}^{N} |f_\theta(\mathbf{x}_i)| $$

**Parameters:**
*   $\lambda$: Weighting factor for the loss term. In the cited implementation, $\lambda = 0.0$ [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Zero Weighting:** When $\lambda = 0.0$, the loss evaluates to zero and contributes nothing to the gradient update [S1, unofficial].
*   **Missing Input:** If the point set is `None`, the loss computation is skipped entirely [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def surface_sdf_loss(f_theta, surface_sdf, lambda_weight=0.0):
    """
    Compute the Surface SDF Loss.
    
    Args:
    f_theta: Neural network function predicting SDF values.
    surface_sdf: List or tensor of query points in the exterior region.
    lambda_weight: Weighting factor for the loss. Default is 0.0.
    
    Returns:
    Scalar loss value.
    """
    if surface_sdf is None or len(surface_sdf) == 0:
        return 0.0
    # Evaluate SDF network at query points
    s = [f_theta(x) for x in surface_sdf]
    # Compute mean absolute SDF value
    mean_abs_s = sum(abs(val) for val in s) / len(s)
    # Apply weighting factor
    loss = mean_abs_s * lambda_weight
    return loss
```

## Subtopics

### Track-SDF Regularizer
The Track-SDF Regularizer is a variant used in the context of Directional Distance Fields (DDF) and SDFs [S2]. It constrains DDF predictions to be consistent with SDF surface predictions by enforcing that points predicted by DDF lie close to the SDF zero-level set [S2]. It is applied only to the DDF model, not the SDF model [S2]. The loss is computed as $\mathcal{L}_{ts}(d) = \|f_s(p+dr)\|_1$, where $(p, r)$ are point-direction tuples pointing to a surface, and $d$ is the predicted directional distance for these tuples [S2].

## Operating characteristics
*   **Time Complexity:** $O(N)$, where $N$ is the number of sampled points [G].
*   **Memory Complexity:** $O(N)$, for storing the query points and their SDF values [G].
*   **Measured Performance:** Not given in the sources [G].
*   **Scaling:** Not given in the sources [G].
*   **Strengths:** Provides a direct geometric penalty on predicted distance magnitudes at specified locations [S1, unofficial].
*   **Limitations:** In the cited implementation, the loss is inactive due to a zero weighting factor ($\lambda = 0.0$) [S1, unofficial].
*   **When to Use:** When training SDF networks and a direct penalty on surface distance magnitudes is required [S1, unofficial].
*   **When Not to Use:** When the loss is intended to be disabled or when other regularization methods are sufficient [S1, unofficial].

## Background
The Surface SDF Loss is part of the broader family of regularization techniques used in training neural implicit representations [S1, unofficial][S2]. It is specifically designed to address distance field consistency during training [S1, unofficial]. The method is documented in [S1, unofficial] and [S2], with [S1, unofficial] providing a specific implementation detail (zero weighting) and [S2] discussing related regularizers in the context of DDF and SDF consistency [S1, unofficial][S2].

## Sources
[S1] autonomousvision/sdfstudio, https://github.com/autonomousvision/sdfstudio, fetched 2026-10-26 (unofficial)
[S2] FIRe: Fast Inverse Rendering Using Directional and Signed Distance Functions, https://www.youtube.com/watch?v=Qj0ymDlRYZs, fetched 2026-10-30

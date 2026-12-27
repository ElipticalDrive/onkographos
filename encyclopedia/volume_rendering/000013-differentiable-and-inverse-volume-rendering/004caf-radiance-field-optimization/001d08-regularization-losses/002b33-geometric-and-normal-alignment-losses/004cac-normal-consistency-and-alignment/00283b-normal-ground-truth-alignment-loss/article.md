# Normal Ground Truth Alignment Loss

Also called: Normal GT Alignment Loss, Normal GT Loss

## Overview
A regularization loss that encourages predicted surface normals at sample points to align with provided ground truth normals by minimizing the angular deviation [S2, unofficial]. Builds on [Normal Consistency and Alignment](13295-normal-consistency-and-alignment.md) [G].

## How it works
**Inputs:**
- $\mathbf{n}_p$: Predicted normal vector at the sample point or pixel.
- $\mathbf{n}_{gt}$: Ground truth normal vector for the corresponding location.
- $w$: Scalar weight for the loss term.

**Outputs:**
- $L$: Scalar loss value.

**Data Structures:**
- $\mathbf{n}_p, \mathbf{n}_{gt}$: 3D vectors (float32).

**Steps:**
1. Normalize the predicted normal $\mathbf{n}_p$ to unit length [G].
2. Compute the dot product between the normalized predicted normal and the ground truth normal [G].
3. Apply the cosine distance penalty $1 - \mathbf{n}_p \cdot \mathbf{n}_{gt}$ [S2, unofficial].

**Formula:**
$$L = w \cdot (1 - \mathbf{n}_p \cdot \mathbf{n}_{gt})$$
where $\mathbf{n}_p$ is the normalized predicted normal and $\mathbf{n}_{gt}$ is the ground truth normal [S2, unofficial].

An alternative formulation used in inverse rendering frameworks applies the L1 angular error [S1]:
$$L_{normal} = \left\| \cos^{-1} \left( N \cdot \frac{\hat{N}}{|\hat{N}|} \right) \right\|_1$$
where $N$ is the ground truth normal and $\hat{N}$ is the predicted normal [S1].

**Parameters:**
- $w$: Float scalar multiplying the loss term. Controls the influence of this regularization during training [S2, unofficial]. Default/typical value: 1.0 [S2, unofficial].
- $\lambda_N$: Weight in the total multi-task loss $L = \lambda_A L_{albedo} + \lambda_N L_{normal} + \lambda_D L_{depth} + \lambda_L L_{light} + \lambda_{visible} L_{visible} + \lambda_{reg} L_{reg} + \lambda_{rerender} L_{rerender}$ [S1].

**Edge cases and pitfalls:**
- Normals must be normalized to unit length before comparison to ensure the dot product accurately reflects the angle [G].
- The domain of $\cos^{-1}$ is $[-1, 1]$ [G]. Numerical stability requires clamping the dot product to this range before applying the inverse cosine [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def norm(v):
    return sum(x * x for x in v) ** 0.5

def normalize(v):
    n = norm(v)
    if n < 1e-8:
        return v
    return [x / n for x in v]

def normal_gt_alignment_loss(predicted_normals, ground_truth_normals, weight=1.0):
    """
    Computes the Normal Ground Truth Alignment Loss using cosine distance.
    
    Args:
        predicted_normals: List of 3D vectors (float).
        ground_truth_normals: List of 3D vectors (float).
        weight: Scalar weight for the loss term.
        
    Returns:
        Scalar loss value.
    """
    loss_sum = 0.0
    count = 0
    for p, g in zip(predicted_normals, ground_truth_normals):
        p_norm = normalize(p)
        d = dot(p_norm, g)
        loss_sum += 1.0 - d
        count += 1
    return weight * (loss_sum / count) if count > 0 else 0.0
```

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1][S2, unofficial].
- **Memory Complexity:** Not given in the sources [S1][S2, unofficial].
- **Strengths:** Provides direct geometric supervision to improve shape accuracy during training [S1][S2, unofficial].
- **Limitations:** Not given in the sources [S1][S2, unofficial].
- **When to use:** Not given in the sources [S1][S2, unofficial].
- **When not to use:** Not given in the sources [S1][S2, unofficial].

## Background
Originated in inverse rendering frameworks that jointly predict albedo, normals, depth, and lighting [S1]. The loss is part of a multi-task loss formulation that includes albedo, depth, lighting, and re-rendering losses [S1]. It is used in systems like TLIR (Learning Indoor Inverse Rendering) to supervise the normal prediction branch [S1][S2, unofficial].

## Sources
[S1] Learning Indoor Inverse Rendering with 3D Spatially-Varying Lighting, https://doi.org/10.1109/iccv48922.2021.01231, fetched 2026-10-26
[S2] JackZhouSz/tlir, https://github.com/JackZhouSz/tlir, fetched 2026-10-27 (unofficial)

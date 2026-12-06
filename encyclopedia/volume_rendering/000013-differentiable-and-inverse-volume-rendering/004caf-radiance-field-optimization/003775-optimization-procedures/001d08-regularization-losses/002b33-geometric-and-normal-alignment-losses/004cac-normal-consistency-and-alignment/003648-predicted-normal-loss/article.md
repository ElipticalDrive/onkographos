# Predicted Normal Loss

Also called: Predicted Normal Consistency Loss

## Overview
The Predicted Normal Loss supervises explicitly predicted surface normals using normals rendered from the volume density field to ensure consistency between the two [S1, unofficial]. It is a geometric regularization term within the Normal Consistency and Alignment family [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   `predicted_normals`: Tensor of predicted surface normals for $N$ rays [S1, unofficial].
    *   `rendered_normals`: Tensor of normals derived from volume rendering for the same $N$ rays [S1, unofficial].
    *   `pred_normal_loss_mult`: Scalar hyperparameter weighting the contribution of this loss to the total objective [S1, unofficial].
*   **Output:**
    *   `loss`: Scalar value representing the weighted discrepancy between the two normal sets [S1, unofficial].

**Data Structures:**
*   Normals are 3D vectors. They are normalized to unit length before comparison [G].

**Steps:**
1. Extract `predicted_normals` and `rendered_normals` from the model's forward pass outputs [S1, unofficial].
2. Normalize both tensors to unit length [G].
3. Compute the element-wise squared L2 distance between the two normal tensors [S1, unofficial].
4. Aggregate the per-ray distances into a scalar mean [G].
5. Multiply the aggregated scalar by `pred_normal_loss_mult` to produce the final loss [S1, unofficial].

**Formula:**
Let $N_p^{(i)}$ be the predicted normal and $N_r^{(i)}$ be the rendered normal for ray $i$ [S1, unofficial]. The loss $L_{\text{pred}}$ is computed as:

$$ L_{\text{pred}} = \lambda_{\text{pred}} \cdot \frac{1}{N} \sum_{i=1}^{N} \| N_p^{(i)} - N_r^{(i)} \|^2 $$

Where:
*   $L_{\text{pred}}$ is the predicted normal loss [S1, unofficial].
*   $\lambda_{\text{pred}}$ is `pred_normal_loss_mult` [S1, unofficial].
*   $N_p^{(i)}$ and $N_r^{(i)}$ are the predicted and rendered normals for ray $i$, normalized to unit length [G].
*   $N$ is the number of rays.

**Parameters:**
*   `pred_normal_loss_mult`: The multiplier for the predicted normal loss in the total loss computation. Typical values are not given in the sources [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Normalization:** Normals must be normalized to unit length before computing the difference to prevent magnitude bias [G].
*   **Undefined Normals:** Rays with zero opacity or invalid depth may yield undefined normals; these should be masked or excluded before loss computation [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_predicted_normal_loss(predicted_normals, rendered_normals, pred_normal_loss_mult):
    """
    Computes the Predicted Normal Loss.
    
    Args:
        predicted_normals: List of 3D vectors, predicted surface normals.
        rendered_normals: List of 3D vectors, normals rendered from the volume.
        pred_normal_loss_mult: Scalar multiplier for the loss weight.
        
    Returns:
        Scalar loss value.
    """
    # Normalize vectors to unit length
    pred_norms = [v / (sum(c**2 for c in v)**0.5 + 1e-6) for v in predicted_normals]
    rend_norms = [v / (sum(c**2 for c in v)**0.5 + 1e-6) for v in rendered_normals]
    
    # Compute squared L2 distance per ray
    diff = [tuple(pi - ri for pi, ri in zip(p, r)) for p, r in zip(pred_norms, rend_norms)]
    loss_per_ray = [sum(d**2 for d in diff_i) for diff_i in diff]
    
    # Average over rays and apply weight
    mean_loss = sum(loss_per_ray) / len(loss_per_ray)
    return mean_loss * pred_normal_loss_mult
```

## Subtopics

### [Density Gradient Normal Loss](9575-density-gradient-normal-loss.md)
The Density Gradient Normal Loss is a regularization term used in differentiable volume rendering to enforce geometric consistency between predicted surface normals and the underlying density field. It solves the problem of inconsistent normal predictions by constraining the predicted normals to align with the negative gradient of the density function. It is a specific instance of the Predicted Normal Loss framework.

### [Monocular Normal Regularization](13425-monocular-normal-regularization.md)
Monocular Normal Regularization is a geometric loss function that supervises the predicted surface normals of a volume rendering optimization using smooth normal estimates from a pretrained monocular network, rather than noisy gradients of rendered depths. It addresses the artifact-prone nature of gradient-based normal estimation in complex scenes by leveraging external geometric priors. It differs from [Density Gradient Normal Loss](9575-density-gradient-normal-loss.md) by relying on external monocular cues instead of internal density gradients.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Strengths:** Not given in the sources [S1, unofficial].
*   **Limitations:** Not given in the sources [S1, unofficial].
*   **When to use:** Not given in the sources [S1, unofficial].
*   **When not to use:** Not given in the sources [S1, unofficial].

## Background
Not given in the sources [S1, unofficial].

## Sources
[S1] barbararoessle/ganerf, https://github.com/barbararoessle/ganerf, fetched 2026-10-27 (unofficial)

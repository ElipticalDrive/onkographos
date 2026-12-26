# Predicted Normal Loss
Also called: Predicted Normal Consistency Loss
## Overview
Predicted Normal Loss is a regularization term used in differentiable volume rendering to supervise predicted normals using rendered normals, ensuring consistency between the two [S1, unofficial]. It differs from [Normal Ground Truth Alignment Loss](4232-normal-ground-truth-alignment-loss.md) by using internally rendered normals rather than external annotations, and from [Density Gradient Normal Loss](9575-density-gradient-normal-loss.md) by comparing two network outputs rather than a network output to a computed gradient [G].
## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   `predicted_normals`: Tensor of shape $(N, 3)$ containing the surface normals explicitly predicted by the network for $N$ rays [S1, unofficial].
    *   `rendered_normals`: Tensor of shape $(N, 3)$ containing the normals accumulated or sampled during the volume rendering integration step [S1, unofficial].
    *   `weights`: Tensor of shape $(N, K)$ or $(N,)$ representing the transmittance/opacity weights associated with the samples or rays [S1, unofficial].
    *   `pred_normal_loss_mult`: Scalar multiplier for the loss term [S1, unofficial].
*   **Outputs:**
    *   `loss`: Scalar value representing the predicted normal consistency error [S1, unofficial].

**Data Structures:**
*   Normals are stored as unit vectors in $\mathbb{R}^3$ [G].
*   Weights are non-negative floats summing to 1 per ray (or normalized opacity) [G].

**Steps:**
1.  **Retrieve Normals:** Obtain the predicted normals $\mathbf{n}_{pred}$ and the rendered normals $\mathbf{n}_{render}$ for the current batch of rays [S1, unofficial].
2.  **Normalize:** Ensure both $\mathbf{n}_{pred}$ and $\mathbf{n}_{render}$ are unit vectors. If not, normalize them:
    $$ \mathbf{n}_{pred} \leftarrow \frac{\mathbf{n}_{pred}}{\|\mathbf{n}_{pred}\|}, \quad \mathbf{n}_{render} \leftarrow \frac{\mathbf{n}_{render}}{\|\mathbf{n}_{render}\|} $$
    [G]
3.  **Compute Alignment:** Calculate the dot product between the predicted and rendered normals for each ray:
    $$ d_i = \mathbf{n}_{pred, i} \cdot \mathbf{n}_{render, i} $$
    where $d_i \in [-1, 1]$ [G].
4.  **Compute Loss:** Apply a penalty function based on the dot product. Common choices include the cosine distance $1 - d_i$ or the squared hinge loss $\max(0, 1 - d_i)^2$ [G].
5.  **Weight and Scale:** Multiply the per-ray loss by the associated weights (if per-sample) and the global multiplier `pred_normal_loss_mult` [S1, unofficial].
6.  **Aggregate:** Sum or average the weighted losses over the batch to produce the final scalar loss value [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def predicted_normal_loss(predicted_normals, rendered_normals, weights, pred_normal_loss_mult):
    """
    Computes the Predicted Normal Loss.
    
    Args:
        predicted_normals: Tensor of shape (N, 3), predicted surface normals.
        rendered_normals: Tensor of shape (N, 3), normals from volume rendering.
        weights: Tensor of shape (N,) or (N, K), opacity/weight for rays/samples.
        pred_normal_loss_mult: Scalar, multiplier for the loss term.
        
    Returns:
        loss: Scalar, the computed loss value.
    """
    # Normalize to unit length
    pred_norms = predicted_normals / (norm(predicted_normals, axis=1, keepdims=True) + 1e-6)
    render_norms = rendered_normals / (norm(rendered_normals, axis=1, keepdims=True) + 1e-6)
    
    # Dot product per ray
    dot_products = sum(predicted_normals * rendered_normals, axis=1)
    
    # Cosine distance penalty
    cosine_dist = 1.0 - dot_products
    
    # Aggregate weights per ray if per-sample
    if len(weights.shape) > 1:
        ray_weights = sum(weights, axis=1)
    else:
        ray_weights = weights
        
    # Weighted loss
    weighted_loss = cosine_dist * ray_weights
    
    # Aggregate and scale
    loss = mean(weighted_loss) * pred_normal_loss_mult
    
    return loss

def norm(v, axis=None, keepdims=False):
    return sqrt(sum(v**2, axis=axis, keepdims=keepdims))

def mean(v):
    return sum(v) / len(v)
```

**Parameters:**
*   `pred_normal_loss_mult`: The multiplier for the predicted normal loss in the total loss computation [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Zero Normals:** If a ray has no valid samples (e.g., fully transparent), the rendered normal may be zero. A guard must be added to skip these rays or handle the division by zero during normalization [G].
*   **Opposite Normals:** If the predicted and rendered normals point in opposite directions ($d_i \approx -1$), the loss will be high. This is expected behavior for consistency, but care must be taken if the rendering pipeline flips normals inconsistently [G].
*   **Precision:** Dot products of normalized vectors are sensitive to floating-point precision. Clipping the dot product to $[-1, 1]$ before applying inverse trigonometric functions (if used) is recommended [G].

## Subtopics

### [Density Gradient Normal Loss](9575-density-gradient-normal-loss.md)
Enforces alignment with density gradients. Choose when internal geometric consistency is preferred over rendered normal consistency.

### [Monocular Normal Regularization](13425-monocular-normal-regularization.md)
Uses external monocular estimates. Choose when external priors are available and density gradients are noisy.

## Operating characteristics
*   **Time Complexity:** $O(N)$ per batch, where $N$ is the number of rays. The operation involves simple vector normalization and dot products [G].
*   **Memory Complexity:** $O(N)$ to store the intermediate dot product and weighted loss tensors [G].
*   **Strengths:** Provides a self-supervised signal for normal consistency without requiring ground truth normals. It helps stabilize the optimization of the normal head in the network [G].
*   **Limitations:** Relies on the quality of the rendered normals, which can be noisy in complex scenes or with sparse sampling. It does not enforce absolute geometric correctness, only consistency between two internal representations [G].
*   **When to Use:** When training a model with an explicit normal prediction head and a volume rendering pipeline that computes normals during integration [G].
*   **When Not to Use:** When ground truth normals are available (use [Normal Ground Truth Alignment Loss](4232-normal-ground-truth-alignment-loss.md)) or when external monocular priors are preferred [G].

## Background
The Predicted Normal Loss is used in differentiable volume rendering frameworks, specifically in implementations like GanERF, to regularize the normal predictions of the neural field [S1, unofficial]. It addresses the issue of inconsistent normal predictions by ensuring that the explicit normal output aligns with the implicit normals derived from the volume rendering process [S1, unofficial]. This method is part of a broader family of geometric regularization losses in inverse volume rendering [G].

## Sources
[S1] barbararoessle/ganerf, https://github.com/barbararoessle/ganerf, fetched 2026-10-27 (unofficial)

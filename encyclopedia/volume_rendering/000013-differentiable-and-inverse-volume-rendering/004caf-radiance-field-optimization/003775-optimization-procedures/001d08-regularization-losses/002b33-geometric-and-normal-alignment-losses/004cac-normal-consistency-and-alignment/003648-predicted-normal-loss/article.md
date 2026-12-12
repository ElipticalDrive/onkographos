# Predicted Normal Loss
Also called: Predicted Normal Consistency Loss
## Overview
Predicted Normal Loss is a regularization term that supervises predicted surface normals using rendered normals to ensure consistency between the two [S1, unofficial].
## How it works
**Inputs and Outputs:**
*   **Inputs:** Rendered normals, predicted normals, and the scalar multiplier `pred_normal_loss_mult` [S1, unofficial].
*   **Outputs:** A scalar loss value $\mathcal{L}_{pn}$ [G].

**Data Structures:**
*   Rendered normals: Tensor of shape $(N, 3)$ containing unit normal vectors derived from the volume rendering process [G].
*   Predicted normals: Tensor of shape $(N, 3)$ containing unit normal vectors output by a network head [G].

**Steps:**
1.  Retrieve the rendered normals $\mathbf{n}_{rendered}$ and predicted normals $\mathbf{n}_{predicted}$ for the current training batch [S1, unofficial].
2.  Compute the element-wise difference between the corresponding vectors: $\mathbf{d} = \mathbf{n}_{rendered} - \mathbf{n}_{predicted}$ [G].
3.  Calculate the mean squared error: $\mathcal{L}_{pn} = \frac{1}{N} \sum_{i=1}^{N} \|\mathbf{d}_i\|^2$ [G].
4.  Scale the loss by the multiplier: $\mathcal{L}_{scaled} = \text{pred\_normal\_loss\_mult} \cdot \mathcal{L}_{pn}$ [S1, unofficial].
5.  Add $\mathcal{L}_{scaled}$ to the total loss function [G].

**Parameters:**
*   `pred_normal_loss_mult` ($\lambda_{pn}$): The multiplier for the predicted normal loss in the total loss computation [S1, unofficial].
*   Typical values are not specified in the sources.

**Edge Cases and Pitfalls:**
*   **Degenerate Normals:** If rendered normals are undefined (e.g., in empty space), they should be masked out to prevent gradient noise [G].
*   **Normalization:** Ensure both normal tensors are normalized to unit length before computing the loss to avoid scale-induced errors [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_predicted_normal_loss(n_rendered, n_predicted, pred_normal_loss_mult):
    """
    Computes the Predicted Normal Loss.
    
    Args:
        n_rendered (list of list of float): Rendered normals, shape (N, 3), normalized.
        n_predicted (list of list of float): Predicted normals, shape (N, 3), normalized.
        pred_normal_loss_mult (float): Multiplier lambda_pn.
        
    Returns:
        float: Scaled loss value.
    """
    n = len(n_rendered)
    total_sq_diff = 0.0
    for i in range(n):
        diff_x = n_rendered[i][0] - n_predicted[i][0]
        diff_y = n_rendered[i][1] - n_predicted[i][1]
        diff_z = n_rendered[i][2] - n_predicted[i][2]
        total_sq_diff += diff_x**2 + diff_y**2 + diff_z**2
    mean_sq_diff = total_sq_diff / n
    scaled_loss = pred_normal_loss_mult * mean_sq_diff
    return scaled_loss
```
## Subtopics

### [Density Gradient Normal Loss](9575-density-gradient-normal-loss.md)
Enforces alignment with density gradients.

### [Monocular Normal Regularization](13425-monocular-normal-regularization.md)
Uses external monocular priors instead of internal gradients.

## Operating characteristics
**Time and Memory Complexity:**
*   Time: $O(N)$ where $N$ is the number of pixels [G].
*   Memory: $O(N)$ to store intermediate difference tensors [G].

**Measured Performance:**
*   Not given in the sources.

**Scaling:**
*   Not given in the sources.

**Strengths and Limitations:**
*   Not given in the sources.

**When to Use:**
*   Not given in the sources.

## Background
*   Not given in the sources.

## Sources
[S1] barbararoessle/ganerf, https://github.com/barbararoessle/ganerf, fetched 2026-10-27 (unofficial)

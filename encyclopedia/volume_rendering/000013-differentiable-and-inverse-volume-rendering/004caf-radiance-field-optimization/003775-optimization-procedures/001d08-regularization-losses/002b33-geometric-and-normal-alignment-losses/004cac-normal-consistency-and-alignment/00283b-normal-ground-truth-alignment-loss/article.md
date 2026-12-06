# Normal Ground Truth Alignment Loss

Also called: Normal GT Alignment Loss, Normal GT Loss

## Overview
A regularization loss that encourages predicted surface normals at sample points to align with provided ground truth normals by minimizing the angular deviation between the two vectors [S2, unofficial].

## How it works
**Inputs and outputs:**
*   Input: Predicted normal vector $\hat{\mathbf{n}}_p$ at a sample point, ground truth normal vector $\mathbf{n}_{gt}$ for the corresponding ray or pixel [S2, unofficial].
*   Output: Scalar loss value $L$ [S2, unofficial].
**Data structures:**
*   Not given in the sources.
**Steps:**
1.  Normalize the predicted normal vector $\hat{\mathbf{n}}_p$ to unit length [G].
2.  Normalize the ground truth normal vector $\mathbf{n}_{gt}$ to unit length [G].
3.  Compute the dot product between the normalized predicted normal and the ground truth normal [S2, unofficial].
4.  Compute the loss value $L = w \cdot (1 - \mathbf{n}_p \cdot \mathbf{n}_{gt})$ [S2, unofficial].
**Formula:**
The primary formulation uses the dot product [S2, unofficial]:
$$ L = w \cdot (1 - \mathbf{n}_p \cdot \mathbf{n}_{gt}) $$
Where:
*   $L$ is the loss value [S2, unofficial].
*   $w$ is the scalar weight [S2, unofficial].
*   $\mathbf{n}_p$ is the predicted normal vector at the sample point [S2, unofficial].
*   $\mathbf{n}_{gt}$ is the ground truth normal vector for the ray [S2, unofficial].
A second formulation, defined in [S1], uses the L1 angular error:
$$ L_{normal} = \left\| \cos^{-1} \left( \mathbf{N} \cdot \frac{\hat{\mathbf{N}}}{|\hat{\mathbf{N}}|} \right) \right\|_1 $$
Where:
*   $\mathbf{N}$ is the ground truth normal [S1].
*   $\hat{\mathbf{N}}$ is the predicted normal [S1].
*   The term $\frac{\hat{\mathbf{N}}}{|\hat{\mathbf{N}}|}$ ensures the predicted normal is normalized [S1].
**Parameters:**
*   $w$: Float scalar multiplying the loss term. Controls the influence of this regularization during training. Typical value: 1.0 [S2, unofficial].
**Edge cases and pitfalls:**
*   **Normalization:** The predicted normal must be normalized before computing the dot product or angular error to ensure valid inputs to $\cos^{-1}$ [S1].
*   **Domain of ArcCos:** The dot product of two unit vectors lies in $[-1, 1]$. Numerical precision errors may push values slightly outside this range, requiring clamping to $[-1, 1]$ before applying $\cos^{-1}$ [G].
*   **Orientation:** Ground truth normals must be consistently oriented relative to the predicted normals to avoid minimizing the angle between opposite vectors [G].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def normal_ground_truth_alignment_loss(predicted_normal, ground_truth_normal, weight=1.0):
    """
    Computes the Normal Ground Truth Alignment Loss using the dot-product formulation [S2, unofficial].
    Note: [S1] defines an alternative L1 angular error formulation.
    
    Args:
        predicted_normal: List or array of 3 floats [x, y, z].
        ground_truth_normal: List or array of 3 floats [x, y, z].
        weight: Float scalar weight for the loss term.
        
    Returns:
        Float loss value.
    """
    # Step 1: Normalize predicted normal to unit length
    mag = math.sqrt(predicted_normal[0]**2 + predicted_normal[1]**2 + predicted_normal[2]**2)
    if mag == 0.0:
        return 0.0
    n_p = [v / mag for v in predicted_normal]
    
    # Step 2: Normalize ground truth normal to unit length
    mag_gt = math.sqrt(ground_truth_normal[0]**2 + ground_truth_normal[1]**2 + ground_truth_normal[2]**2)
    if mag_gt == 0.0:
        return 0.0
    n_gt = [v / mag_gt for v in ground_truth_normal]
    
    # Step 3: Compute dot product
    dot = n_p[0]*n_gt[0] + n_p[1]*n_gt[1] + n_p[2]*n_gt[2]
    
    # Step 4: Compute loss L = w * (1 - n_p . n_gt) [S2, unofficial]
    return weight * (1.0 - dot)
```

## Subtopics

### Normal Ray Alignment Loss
Aligns predicted normals with the viewing ray direction. Choose when ground truth normals are unavailable but geometric consistency with view direction is desired. [Normal Ray Alignment Loss](4202-normal-ray-alignment-loss.md)

### Predicted Normal Loss
Enforces consistency between predicted normals and normals derived from rendered depth or other predictions. Choose when self-supervision is preferred over explicit ground truth. [Predicted Normal Loss](7713-predicted-normal-loss.md)

### Normal Alignment Regularization
General term for regularizing normal smoothness or consistency. Choose for broad geometric smoothing without specific alignment targets. [Normal Alignment Regularization](14624-normal-alignment-regularization.md)

## Operating characteristics

## Background
The loss is used as a component in a multi-task loss function for inverse rendering of indoor scenes with spatially-varying lighting [S1]. It is combined with albedo, depth, and lighting losses to supervise the prediction of surface properties [S1].

## Sources
[S1] Learning Indoor Inverse Rendering with 3D Spatially-Varying Lighting, https://doi.org/10.1109/iccv48922.2021.01231, fetched 2026-10-26
[S2] JackZhouSz/tlir, https://github.com/JackZhouSz/tlir, fetched 2026-10-27 (unofficial)

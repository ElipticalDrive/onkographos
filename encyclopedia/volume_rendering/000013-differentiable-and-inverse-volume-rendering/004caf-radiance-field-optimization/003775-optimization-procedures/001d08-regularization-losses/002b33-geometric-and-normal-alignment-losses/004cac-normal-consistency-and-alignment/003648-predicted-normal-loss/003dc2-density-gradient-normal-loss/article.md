# Density Gradient Normal Loss

Also called: Derived Normal Loss, Gradient Normal Loss, Normal Loss

## Overview
The Density Gradient Normal Loss is a regularization term used in differentiable volume rendering to enforce geometric consistency between predicted surface normals and the underlying density field [S1]. It solves the problem of inconsistent normal predictions by constraining the predicted normals to align with the negative gradient of the density function [S1]. It is a specific instance of the Predicted Normal Loss framework [7713-predicted-normal-loss.md].

## How it works
**Inputs and Outputs:**
*   **Input:** The density field $\sigma(\mathbf{x})$, the predicted normal $\mathbf{n}_k^{\text{pred}}$ at sample point $k$, and the render weight $w_k$ for the ray passing through that point [S1].
*   **Output:** A scalar loss value $\mathcal{L}_{\text{normals}}$ [S1].

**Data Structures:**
*   $\sigma(\mathbf{x})$: Scalar density value at position $\mathbf{x}$ [S1].
*   $\nabla \sigma(\mathbf{x})$: 3D vector gradient of the density at $\mathbf{x}$ [S1].
*   $\mathbf{n}_k^{\text{pred}}$: 3D vector of the predicted normal at sample $k$ [S1].
*   $w_k$: Scalar render weight for sample $k$ [S1].

**Steps:**
1.  Compute the gradient of the density field at the sample position $\mathbf{x}_{\text{pos}_k}$:
    $$ \mathbf{g}_k = \nabla \sigma(\mathbf{x}_{\text{pos}_k}) $$ [S1].
2.  Normalize the gradient to obtain the derived normal. The derived normal is defined as the negative gradient direction:
    $$ \mathbf{n}_k^{\text{derived}} = -\frac{\mathbf{g}_k}{\|\mathbf{g}_k\|} $$ [S1].
    [G] Guard against zero-norm gradients by adding a small epsilon to the denominator to prevent division by zero.
3.  Compute the squared Euclidean distance between the predicted normal and the derived normal: $\| \mathbf{n}_k^{\text{pred}} - \mathbf{n}_k^{\text{derived}} \|^2$ [S1].
4.  Weight the distance by the render weight $w_k$ [S1].
5.  Sum the weighted distances over all samples $k$ [S1].
6.  Multiply by the dataset-specific loss weight $C_{\text{normals}}$ [S1].

**Formula:**
$$ \mathcal{L}_{\text{normals}} = C_{\text{normals}} \sum_{k} w_k \| \mathbf{n}_k^{\text{pred}} - \mathbf{n}_k^{\text{derived}} \|^2 $$

**Parameters:**
*   $C_{\text{normals}}$: Loss weight.
    *   For the Open Illumination dataset: $C_{\text{normals}} = 1.0$ [S1].
    *   For the TensoIR-synthetic dataset: Linearly interpolates from $0.0001$ to $1.0$ from iteration $20,000$ to $40,000$ [S1].
*   $\alpha_n$: Alternative notation for the normals difference loss weight, typically in the range $[4 \times 10^{-4}, 6 \times 10^{-3}]$ [S3].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def density_gradient_normal_loss(sigma_fn, x_pos, n_pred, w, C_normals):
    """
    Computes the Density Gradient Normal Loss.
    
    Args:
        sigma_fn: Function returning density sigma(x) and its gradient grad_sigma(x).
        x_pos: Array of shape (N, 3) containing sample positions.
        n_pred: Array of shape (N, 3) containing predicted normals.
        w: Array of shape (N,) containing render weights.
        C_normals: Scalar loss weight.
        
    Returns:
        Scalar loss value.
    """
    # 1. Compute gradient of density field
    sigma_val, grad_sigma = sigma_fn(x_pos)
    
    # 2. Compute derived normals (negative normalized gradient)
    grad_norm = [sqrt(sum(g**2 for g in grad)) for grad in grad_sigma]
    # [G] Add epsilon to prevent division by zero in empty regions
    grad_norm = [max(g, 1e-8) for g in grad_norm]
    n_derived = [[-g / gn for g in grad] for grad, gn in zip(grad_sigma, grad_norm)]
    
    # 3. Compute L2 distance between predicted and derived normals
    n_pred_norm = [n / sqrt(sum(ni**2 for ni in n)) for n in n_pred]
    n_derived_norm = [n / sqrt(sum(ni**2 for ni in n)) for n in n_derived]
    
    dist_sq = [sum((p - d)**2 for p, d in zip(np, nd)) for np, nd in zip(n_pred_norm, n_derived_norm)]
    
    # 4. Weight by render weights and sum
    weighted_loss = sum(wk * ds for wk, ds in zip(w, dist_sq))
    
    # 5. Apply global loss weight
    loss = C_normals * weighted_loss
    
    return loss
```

## Subtopics

### Orthogonal, Thin, and Tangent Loss Constraints
These are related regularization terms applied to SDF fields and Gaussian distributions to align orientations with the SDF gradient on zero-level sets [S2]. The orthogonal loss regularizes the SDF field, while thin and tangent losses constrain Gaussian disk orientation alignment [S2]. Ablation studies on the DTU dataset show that removing any of these increases Chamfer Distance (CD): full model CD=0.75, removing tangent loss CD=0.82, removing thin loss CD=0.82, and removing orthogonal loss CD=0.79 [S2].

### Normal Net Weight Tuning
The weight $\alpha_n$ for the normals difference loss is critical for reconstruction quality [S3]. Values in the range $[4 \times 10^{-4}, 6 \times 10^{-3}]$ are recommended [S3]. A larger $\alpha_n$ prevents the Normal Net from overfitting to input images but damages the network's ability to predict high-frequency details [S3].

## Operating characteristics

## Background
The Density Gradient Normal Loss was introduced in the context of inverse rendering and radiance field optimization, specifically in works such as Ref-NeRF and TensoIR, and is detailed in Flash Cache [S1]. It leverages the property that the surface normal is aligned with the gradient of the density (or SDF) field [S1].

## Sources
[S1] Flash Cache: Reducing Bias in Radiance Cache Based Inverse Rendering, https://doi.org/10.1007/978-3-031-73390-1_2, fetched 2026-10-27
[S2] Neural Signed Distance Function Inference through Splatting 3D Gaussians Pulled on Zero-Level Set, https://doi.org/10.48550/arXiv.2410.14189, fetched 2026-10-29
[S3] TensoIR: Tensorial Inverse Rendering, https://doi.org/10.1109/cvpr52729.2023.00024, fetched 2026-10-26

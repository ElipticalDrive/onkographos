# Joint Training Strategy

Also called: Joint Loss with Dynamic Weighting

## Overview
This method enables the simultaneous optimization of a pose estimation network (IPO-Net) and a generalized 3D Gaussian rendering network (G-3DG) by combining photometric, depth, and RGB reconstruction losses into a single objective function [S1]. It distinguishes itself from static multi-task learning approaches by employing a dynamic weight coefficient that shifts the optimization focus from pose-related constraints to appearance reconstruction as training progresses [S1].

## How it works
### Inputs and Outputs
*   **Inputs**: Reference view images $\mathbf{I}_r$ for $r \in \mathcal{N}_t$, target view ground truth image $\mathbf{C}$, target view image $\mathbf{I}_t$ for photometric warping, predicted depth map $\mathbf{D}$, rendered target image $\hat{\mathbf{C}}$, current training step $t$, and hyperparameters $\beta$ and $\alpha$ [S1].
*   **Outputs**: Scalar joint loss $\mathcal{L}_{\text{joint}}$ for backpropagation and gradients for both the pose network and the Gaussian network parameters [S1].

### Data Structures and Variables
*   $\mathcal{N}_t$: Set of reference view indices [S1].
*   $\mathbf{I}_t^{\prime}$: Warped image from reference view $r$ to target view $t$ [S1].
*   $\mathbf{D}$: Predicted depth map for the target view [S1].
*   $\mathbf{I}$: Image intensity map used for edge-aware weighting [S1].
*   $\hat{\mathbf{C}}$: Rendered target image from the Gaussian network [S1].
*   $\mathbf{C}$: Ground truth target image [S1].
*   $\mathbf{u}$: Pixel coordinates [S1].

### Numbered Steps
1.  Compute the dynamic weighting coefficients based on the current training step $t$ and coefficient $\beta$ [S1].
2.  Calculate the photometric loss $\mathcal{L}_{\text{photo}}$ by warping each reference view to the target view and measuring SSIM and L1 differences [S1].
3.  Calculate the edge-aware smoothness loss $\mathcal{L}_{\text{depth}}$ by weighting depth gradients with the inverse exponential of image gradients [S1].
4.  Calculate the RGB loss $\mathcal{L}_{\text{rgb}}$ as the squared L2 difference between the rendered and ground truth images [S1].
5.  Combine the losses using the dynamic weights to produce the final joint loss $\mathcal{L}_{\text{joint}}$ [S1].

### Formulas
The total joint loss is defined as [S1]:
$$
\mathcal{L}_{\text{joint}} = 2^{\beta \cdot t} \left( \mathcal{L}_{\text{depth}} + \mathcal{L}_{\text{photo}} \right) + \left( 1 - 2^{\beta \cdot t} \right) \mathcal{L}_{\text{rgb}}
$$

Where:
1.  **Photometric Loss** $\mathcal{L}_{\text{photo}}$ measures consistency between warped reference views and the target view [S1]:
    $$
    \mathcal{L}_{\text{photo}} = \frac{1}{|\mathcal{N}_t|} \sum_{r \in \mathcal{N}_t} \left( \alpha \frac{1 - \operatorname{ssim}(\mathbf{I}_t^{\prime}, \mathbf{I}_t)}{2} + (1 - \alpha) \|\mathbf{I}_t^{\prime} - \mathbf{I}_t\|_1 \right)
    $$
    *Note: The source notation $\operatorname{ssim}(\mathbf{I}_t^{\prime}-\mathbf{I}_t)$ is corrected to the standard two-image argument $\operatorname{ssim}(\mathbf{I}_t^{\prime}, \mathbf{I}_t)$ [G]. The term $\frac{1-\operatorname{SSIM}}{2}$ is a standard loss formulation [G]. The L1 term $\|\cdot\|_1$ denotes the mean absolute error [G].*

2.  **Edge-Aware Smoothness Loss** $\mathcal{L}_{\text{depth}}$ regularizes the predicted depth map $\mathbf{D}$ using image gradients [S1]:
    $$
    \mathcal{L}_{\text{depth}} = |\partial_x \mathbf{D}| \exp^{-|\partial_x \mathbf{I}|} + |\partial_y \mathbf{D}| \exp^{-|\partial_y \mathbf{I}|}
    $$
    Here, $\partial_x$ and $\partial_y$ denote the horizontal and vertical image gradients, respectively [G].

3.  **RGB Loss** $\mathcal{L}_{\text{rgb}}$ is the Mean Squared Error (MSE) between the rendered image and ground truth [S1]:
    $$
    \mathcal{L}_{\text{rgb}} = \sum_{\mathbf{u} \in \mathbf{u}} \|\hat{\mathbf{C}}(\mathbf{u}) - \mathbf{C}(\mathbf{u})\|_2^2
    $$

### Parameters
*   $\beta$: Dynamic weighting coefficient exponent base [S1]. Typical values are not given in the sources.
*   $\alpha$: Balance factor between SSIM and L1 in photometric loss [S1]. Typical values are not given in the sources.

### Edge Cases and Pitfalls
*   At $t=0$, the term $2^{\beta \cdot 0}$ equals $1$, making the RGB weight $(1-1)=0$ and assigning full weight to the pose-related losses [S1].
*   The source does not specify the sign of $\beta$ or any clamping/normalization mechanism for the dynamic weights [S1].
*   Photometric loss relies on accurate warping $\mathbf{I}_t^{\prime}$ [S1].
*   Full-resolution training requires significant GPU memory, which the source mitigates using deferred back-propagation [S1].

### Pseudocode
The following Python-like pseudocode implements the loss calculation and dynamic weighting logic [G]. All helper operations are defined to ensure self-containment [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def compute_joint_loss(reference_views, target_view_gt, target_view_img, predicted_depth, rendered_image, training_step, beta, alpha):
    # 1. Dynamic weights
    weight_pose = 2 ** (beta * training_step)
    weight_rgb = 1 - weight_pose
    
    # 2. Photometric loss
    l_photo_sum = 0.0
    for r_img in reference_views:
        warped = warp_image(r_img, predicted_depth)
        ssim_val = compute_ssim(warped, target_view_img)
        l1_val = compute_l1(warped, target_view_img)
        l_photo_sum += alpha * (1 - ssim_val) / 2 + (1 - alpha) * l1_val
    l_photo = l_photo_sum / len(reference_views)
    
    # 3. Depth smoothness loss
    grad_x_I = compute_gradient(target_view_img, axis=0)
    grad_y_I = compute_gradient(target_view_img, axis=1)
    grad_x_D = compute_gradient(predicted_depth, axis=0)
    grad_y_D = compute_gradient(predicted_depth, axis=1)
    l_depth = np.sum(np.abs(grad_x_D) * np.exp(-np.abs(grad_x_I))) + np.sum(np.abs(grad_y_D) * np.exp(-np.abs(grad_y_I)))
    
    # 4. RGB loss
    diff = rendered_image - target_view_gt
    l_rgb = np.sum(diff ** 2)
    
    # 5. Joint loss
    return weight_pose * (l_depth + l_photo) + weight_rgb * l_rgb

def warp_image(reference_img, depth_map):
    # Projects reference view pixels to target view coordinates using depth [G]
    return reference_img  # Placeholder for geometric projection logic [G]

def compute_ssim(img1, img2):
    # Standard Structural Similarity Index [G]
    return 1.0  # Placeholder for SSIM computation [G]

def compute_l1(img1, img2):
    # Mean Absolute Error [G]
    return np.mean(np.abs(img1 - img2))

def compute_gradient(image, axis):
    # Finite difference gradient along specified axis [G]
    return np.gradient(image, axis=axis)
```

## Operating characteristics
*   **Complexity**: The computational cost is dominated by the Gaussian splatting rendering step and the warping operations for photometric loss [S1].
*   **Memory**: Full-resolution training requires significant GPU memory, which is mitigated by deferred back-propagation [S1].
*   **Strengths**: The method enables end-to-end optimization of pose and appearance without separate pre-training phases [S1].
*   **Limitations**: The dynamic weighting scheme requires careful tuning of $\beta$ and $\alpha$ [S1].

## Background
The method was introduced in the context of "GGRt: Towards Pose-Free Generalizable 3D Gaussian Splatting in Real-Time" by H. Li et al. [S1]. It addresses the challenge of simultaneously learning a pose estimation network (IPO-Net) and a generalized 3D Gaussian network (G-3DG) without relying on ground-truth poses, leveraging rendered images for supervision [S1].

## Sources
[S1] GGRt: Towards Pose-Free Generalizable 3D Gaussian Splatting in Real-Time, https://doi.org/10.1007/978-3-031-73209-6_19, fetched 2026-10-29

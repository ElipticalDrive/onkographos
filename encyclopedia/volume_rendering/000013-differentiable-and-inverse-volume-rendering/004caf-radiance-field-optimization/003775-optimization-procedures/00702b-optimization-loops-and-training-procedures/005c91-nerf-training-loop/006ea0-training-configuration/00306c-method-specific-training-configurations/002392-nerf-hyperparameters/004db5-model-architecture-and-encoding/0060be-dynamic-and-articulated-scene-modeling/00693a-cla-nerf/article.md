# CLA-NeRF

Also called: Category-Level Articulated Neural Radiance Field

## Overview
CLA-NeRF is a differentiable radiance field representation designed for category-level articulated objects that explicitly models part and joint attributes, disentangling camera pose, part pose, part segmentation, and joint attributes to allow independent control during rendering [S1]. Unlike standard NeRF formulations which model camera poses but ignore object articulation, CLA-NeRF enables view synthesis, part segmentation, and articulated pose estimation for unseen 3D object instances using only RGB images and part segmentation labels, without requiring CAD models or depth data [S1]. It distinguishes itself from sibling methods like NARF by inferring joint attributes from the predicted segmentation field rather than assuming known joint attributes (e.g., bone length) at test time [S1].

## How it works
**Inputs and Outputs:**
*   **Training Inputs:** A set of RGB images with ground truth camera poses and part segmentation labels for a specific object category.
*   **Inference Inputs:** A few RGB views (few-shot) of an unseen instance, its camera poses, and a target articulated pose (joint angles/translations).
*   **Outputs:** Rendered RGB images, part segmentation maps, and estimated articulated pose (via inverse rendering).

**Data Structures:**
*   **MLP Backbone ($F_\Theta$):** A multi-layer perceptron parameterized by weights $\Theta$. It takes positional encoded 3D coordinates and viewing directions as input.
*   **Segmentation Head:** An additional linear layer appended to the MLP backbone to output segmentation logits.
*   **Segmentation Logits ($\mathbf{s}$):** A vector of dimension $P + 1$, where $P$ is the number of parts and the extra dimension represents the background [S1].

**Numbered Steps:**

1.  **Feature Retrieval and Conditioning:** Retrieve features from the input RGB images to condition the NeRF model. This allows the network to generalize across instances within the same category [S1].
2.  **Deformation Matrix Calculation:** Calculate a deformation matrix based on the input articulated pose (joint rotations/translations) [S1].
3.  **Ray Deformation:** Deform the sampled points along the camera ray using the calculated deformation matrix. This maps the observed point $\mathbf{x}$ at the current pose to a canonical configuration or adjusts the query point to match the target pose [S1].
4.  **Field Query:** Query the learned field $F_\Theta$ at the deformed 3D location $\mathbf{x}$ and viewing direction $\mathbf{d}$ to predict volumetric density $\sigma$, RGB color $\mathbf{c}$, and part segmentation logits $\mathbf{s}$ [S1].
    $$ (\sigma, \mathbf{c}, \mathbf{s}) = F_\Theta(\gamma(\mathbf{x}), \mathbf{d}) $$
    where $\gamma(\cdot)$ is a high-frequency positional encoding [S1].
5.  **Articulation-Aware Volume Rendering:** Render the deformed visual image using standard volume rendering equations, extended to include segmentation.
    *   Compute transmittance $\hat{T}_k$:
        $$ \hat{T}_k = \exp\left(-\sum_{k' < k} \sigma_{k'} (t_{k'+1} - t_{k'})\right) $$
    *   Compute rendered color $\hat{\mathbf{C}}(\mathbf{r})$:
        $$ \hat{\mathbf{C}}(\mathbf{r}) = \sum_{k=1}^K \hat{T}_k (1 - \exp(-\sigma_k (t_{k+1} - t_k))) \mathbf{c}_k $$
    *   Compute rendered segmentation $\hat{\mathbf{S}}(\mathbf{r})$:
        $$ \hat{\mathbf{S}}(\mathbf{r}) = \sum_{k=1}^K \hat{T}_k (1 - \exp(-\sigma_k (t_{k+1} - t_k))) \mathbf{s}_k $$
    where $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ is the camera ray, $\mathbf{o}$ is the camera center, and $K$ points are sampled along the ray [S1].
6.  **Joint Attribute Inference (Optional/Post-Processing):** Infer joint attributes (e.g., joint axis) by performing line-fitting on the predicted part segmentation field [S1].
7.  **Inverse Rendering (Pose Estimation):** To estimate the articulated pose, minimize the residual between the rendered RGB image and the observed RGB pixel values [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def cla_nerf_forward(x, d, theta, pose_params, num_samples, near, far):
    """
    Forward pass for CLA-NeRF rendering.
    
    Args:
        x: (N, 3) 3D coordinates of sampled points.
        d: (N, 3) Viewing directions.
        theta: MLP weights.
        pose_params: Articulated pose parameters (e.g., joint angles).
        num_samples: Number of samples per ray.
        near, far: Ray clipping distances.
        
    Returns:
        sigma: (N,) Volumetric density.
        c: (N, 3) RGB color.
        s: (N, P+1) Segmentation logits.
    """
    # Step 1: Deform points based on articulated pose
    # The deformation matrix is calculated from pose_params.
    # For revolute joints, this typically involves rotation matrices.
    x_deformed = apply_deformation(x, pose_params)
    
    # Step 2: Positional Encoding
    x_encoded = positional_encoding(x_deformed)
    
    # Step 3: MLP Forward Pass
    # F_theta takes encoded position and viewing direction
    # Output: density, color, and segmentation logits
    sigma, c, s = mlp_forward(x_encoded, d, theta)
    
    return sigma, c, s

def volume_render_ray(ray_o, ray_d, pose_params, theta, num_samples, near, far):
    """
    Renders a single ray using CLA-NeRF.
    """
    # Sample points along the ray
    t_vals = np.linspace(near, far, num_samples)
    x = ray_o + ray_d * t_vals[:, np.newaxis]
    
    # Get field predictions
    sigma, c, s = cla_nerf_forward(x, ray_d, theta, pose_params, num_samples, near, far)
    
    # Compute deltas (distances between samples)
    deltas = t_vals[1:] - t_vals[:-1]
    # Add epsilon to avoid division by zero or log(0) issues
    deltas = np.concatenate([deltas, np.array([1e-10])])
    
    # Compute transmittance
    alpha = 1.0 - np.exp(-sigma * deltas)
    T = np.cumprod(1.0 - alpha + 1e-10)
    T = np.concatenate([np.array([1.0]), T[:-1]])
    
    # Render Color
    weights = alpha * T
    rendered_color = np.sum(weights[:, np.newaxis] * c, axis=0)
    
    # Render Segmentation
    rendered_seg = np.sum(weights[:, np.newaxis] * s, axis=0)
    
    return rendered_color, rendered_seg

def train_step(images, seg_labels, camera_poses, pose_params, theta):
    """
    Training step minimizing color and segmentation loss.
    """
    rendered_colors = []
    rendered_segs = []
    
    for img, seg, cam_pose in zip(images, seg_labels, camera_poses):
        # Generate rays from camera pose
        rays = generate_rays(cam_pose, img.shape)
        
        # Render
        r_color, r_seg = volume_render_ray(rays.o, rays.d, pose_params, theta, ...)
        
        rendered_colors.append(r_color)
        rendered_segs.append(r_seg)
        
    # Loss Calculation
    # L_color = ||C_hat - C||^2 + ||C_hat_f - C||^2 (as per source, likely referring to different loss components or variants)
    # Standard implementation usually uses MSE for color
    loss_color = np.mean((np.array(rendered_colors) - images) ** 2)
    
    # L_seg = Cross-entropy between predicted and ground truth segmentation
    # p_hat_i(r) = exp(S_hat_i(r)) / sum(exp(S_hat_j(r)))
    loss_seg = cross_entropy_loss(rendered_segs, seg_labels)
    
    total_loss = loss_color + loss_seg
    
    # Update theta via gradient descent
    theta = update_theta(theta, total_loss)
    
    return total_loss
```

**Parameters:**
*   $P$: The number of parts in the articulated object. This determines the dimensionality of the segmentation logits vector ($P + 1$, including background) [S1].

**Edge Cases and Pitfalls:**
*   **Standard NeRF Limitations:** Standard NeRF formulations explicitly model camera poses but do not consider object articulation, making them unable to render deformable articulated objects at different poses [S1].
*   **Few-Shot Generalization:** The method relies on few-shot inference; insufficient or low-quality input views may lead to poor segmentation or rendering artifacts for unseen instances [S1].
*   **Joint Attribute Inference:** Joint attributes are inferred from the segmentation field via line-fitting. If the segmentation field is noisy or incomplete, the inferred joint attributes may be inaccurate [S1].

## Operating characteristics
*   **Time Complexity:** Rendering time is proportional to the number of sampled points $K$ per ray and the number of rays (pixels). The MLP forward pass is performed for each sampled point.
*   **Memory Complexity:** Depends on the MLP size and the number of sampled points. No explicit voxel grid is stored, unlike grid-based methods.
*   **Strengths:**
    *   Enables view synthesis and part segmentation for articulated objects without CAD models or depth data [S1].
    *   Disentangles camera pose, part pose, part segmentation, and joint attributes [S1].
    *   Supports few-shot inference on unseen 3D object instances [S1].
    *   Allows articulated pose estimation via inverse rendering [S1].
*   **Limitations:**
    *   Requires part segmentation labels during training [S1].
    *   Assumes revolute joints causing 1D rotational motion in the reported experiments (e.g., eyeglasses) [S1].
    *   Does not assume known joint attributes at test time, relying on inference from segmentation, which may be less robust than methods using explicit kinematic constraints [S1].
*   **When to Use:** When dealing with category-level articulated objects where CAD models are unavailable, and part segmentation is desired alongside view synthesis.
*   **When Not to Use:** When high-precision kinematic constraints are known and can be leveraged (e.g., NARF for humans), or when depth data is available and preferred for supervision.

## Background
CLA-NeRF was proposed by Wei-Cheng Tseng, Hung-Ju Liao, Lin Yen-Chen, and Min Sun in 2022 [S1]. It addresses the challenge of modeling general articulated objects (e.g., doors, refrigerators, scissors, laptops) using neural radiance fields. Prior to this work, existing NeRF formulations modeled camera poses but did not consider object articulation, limiting their ability to render deformable objects at different poses [S1]. The method was introduced to enable robots to perceive and interact with unseen articulated objects through few-shot learning. It differs from concurrent work like NARF by focusing on general articulated objects without assuming known joint attributes at test time and using part segmentation labels for supervision instead of joint attributes [S1].

## Sources
[S1] CLA-NeRF: Category-Level Articulated Neural Radiance Field, https://doi.org/10.1109/icra46639.2022.9812272, fetched 2026-10-29

# Splatt3R
## Overview
Splatt3R is a feed-forward method that predicts 3D Gaussian Splat parameters directly from a pair of uncalibrated, unposed natural images, eliminating the need for camera intrinsics, extrinsics, or depth maps [S1, unofficial]. It extends the MASt3R foundation model by adding a parallel "Gaussian head" to predict per-pixel Gaussian attributes, enabling novel view synthesis via differentiable rendering [S1, unofficial]. Unlike sibling methods that restrict supervision to viewpoints between input stereo pairs, Splatt3R employs a loss masking strategy to supervise extrapolated viewpoints beyond the stereo baseline, allowing it to reconstruct scenes with significant baseline separation [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Two uncalibrated RGB images $I_1, I_2 \in \mathbb{R}^{H \times W \times 3}$ (typically $512 \times 512$) [S1, unofficial].
*   **Output:** A set of 3D Gaussian primitives $\mathcal{G} = \mathcal{G}_1 \cup \mathcal{G}_2$, where each primitive is defined by mean $\mu$, covariance $\Sigma$ (parameterized by rotation $q$ and scale $s$), opacity $\alpha$, and color $c$ [S1, unofficial].

**Data Structures:**
The method predicts per-pixel Gaussians. For each pixel $j$ in the input images, the network outputs:
*   Base 3D point location $\hat{x}_j$ in the coordinate frame of the first image [S1, unofficial].
*   Position offset $\Delta x_j \in \mathbb{R}^3$ [S1, unofficial].
*   Rotation quaternion $q_j \in \mathbb{R}^4$ [S1, unofficial].
*   Scale vector $s_j \in \mathbb{R}^3$ [S1, unofficial].
*   Opacity $\alpha_j \in \mathbb{R}$ [S1, unofficial].
*   Color $c_j \in \mathbb{R}^3$ (constant view-independent color) or spherical harmonics coefficients [S1, unofficial].
*   Confidence map $C_j \in \mathbb{R}$ (from MASt3R backbone) [S1, unofficial].

**Algorithm:**

1.  **Feature Extraction (Frozen Backbone):**
    Encode $I_1$ and $I_2$ using a shared Vision Transformer (ViT) encoder and cross-attention transformers [S1, unofficial]. These components are based on the pre-trained MASt3R architecture and are frozen during Splatt3R training [S1, unofficial].

2.  **Point Cloud Prediction (Frozen Backbone):**
    Using the frozen MASt3R backbone, predict the 3D point locations $\hat{X}_1, \hat{X}_2$ and confidence maps $C_1, C_2$ for each pixel in the coordinate frame of the first image [S1, unofficial]. This removes the need for explicit camera parameter estimation [S1, unofficial].

3.  **Gaussian Parameter Prediction:**
    Pass the fused features through a parallel "Gaussian head" (using a DPT architecture) to predict the residual Gaussian attributes for each pixel [S1, unofficial].
    *   Predict offsets $\Delta x_j$, rotations $q_j$, scales $s_j$, opacities $\alpha_j$, and colors $c_j$ [S1, unofficial].
    *   Apply activation functions: normalization for $q_j$, exponential for $s_j$ and $\Delta x_j$, and sigmoid for $\alpha_j$ [S1, unofficial].

4.  **Primitive Construction:**
    Compute the final Gaussian mean $\mu_j$ and covariance $\Sigma_j$ for each pixel:
    $$ \mu_j = \hat{x}_j + \Delta x_j $$
    $$ \Sigma_j = R(q_j) S(s_j) S(s_j)^T R(q_j)^T $$
    where $R(q_j)$ is the rotation matrix derived from quaternion $q_j$, and $S(s_j)$ is the diagonal scaling matrix [S1, unofficial].
    The final scene representation is the union of Gaussians predicted from both input images: $\mathcal{G} = \mathcal{G}_1 \cup \mathcal{G}_2$ [S1, unofficial].

5.  **Rendering:**
    Render novel views from $\mathcal{G}$ using standard differentiable 3D Gaussian Splatting rasterization [S1, unofficial].

6.  **Loss Masking (Training Only):**
    To prevent destructive gradients from unseen regions, calculate a binary loss mask $M$ for target views [S1, unofficial].
    *   Unproject target image points to 3D [S1, unofficial].
    *   Reproject these points onto the context images ($I_1, I_2$) [S1, unofficial].
    *   A pixel is marked valid (included in $M$) if it is inside the frustum of at least one context image AND its reprojected depth matches the ground truth depth within a tolerance [S1, unofficial].
    *   Apply the mask to the rendering loss [S1, unofficial].

7.  **Training Objective:**
    Minimize the weighted sum of masked MSE and LPIPS losses:
    $$ L = \lambda_{MSE} L_{MSE}(M \odot \hat{I}, M \odot I) + \lambda_{LPIPS} L_{LPIPS}(M \odot \hat{I}, M \odot I) $$
    where $\hat{I}$ is the rendered image and $I$ is the ground truth target image [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def splatt3r_forward(I1, I2):
    """
    Forward pass of Splatt3R.
    I1, I2: Input images (H, W, 3)
    Returns: List of Gaussian primitives (mu, sigma, alpha, color)
    """
    # 1. Feature Extraction (Frozen MASt3R Backbone)
    # Encode images using shared ViT encoder and cross-attention transformers
    features = encode_vit_and_cross_attention(I1, I2)
    
    # 2. Point Cloud Prediction (Frozen MASt3R Backbone)
    # Predict base 3D points and confidence maps in I1's coordinate frame
    base_points_1, confidence_1 = predict_point_cloud(features)
    base_points_2, confidence_2 = predict_point_cloud(features)
    
    # 3. Gaussian Parameter Prediction
    # Predict offsets, rotations, scales, opacities, colors using DPT head
    offsets_1, rot_1, scale_1, alpha_1, color_1 = predict_gaussian_params(features)
    offsets_2, rot_2, scale_2, alpha_2, color_2 = predict_gaussian_params(features)
    
    # Apply activations
    rot_1 = normalize_quaternion(rot_1)
    scale_1 = exponential_activation(scale_1)
    offsets_1 = exponential_activation(offsets_1)
    alpha_1 = sigmoid_activation(alpha_1)
    rot_2 = normalize_quaternion(rot_2)
    scale_2 = exponential_activation(scale_2)
    offsets_2 = exponential_activation(offsets_2)
    alpha_2 = sigmoid_activation(alpha_2)
    
    # 4. Construct Primitives
    gaussians_1 = []
    for j in range(len(base_points_1)):
        mu = base_points_1[j] + offsets_1[j]
        R = quaternion_to_rotation_matrix(rot_1[j])
        S = scale_1[j] * np.eye(3)
        sigma = R @ S @ S.T @ R.T
        gaussians_1.append((mu, sigma, alpha_1[j], color_1[j]))
        
    gaussians_2 = []
    for j in range(len(base_points_2)):
        mu = base_points_2[j] + offsets_2[j]
        R = quaternion_to_rotation_matrix(rot_2[j])
        S = scale_2[j] * np.eye(3)
        sigma = R @ S @ S.T @ R.T
        gaussians_2.append((mu, sigma, alpha_2[j], color_2[j]))
        
    # Union of primitives
    return gaussians_1 + gaussians_2

def encode_vit_and_cross_attention(I1, I2):
    # Not given in the sources: implementation of frozen MASt3R ViT encoder and cross-attention transformers
    pass

def predict_point_cloud(features):
    # Not given in the sources: implementation of frozen MASt3R point cloud head
    pass

def predict_gaussian_params(features):
    # Not given in the sources: implementation of trainable DPT-based Gaussian head
    pass

def normalize_quaternion(q):
    return q / np.linalg.norm(q, axis=-1, keepdims=True)

def exponential_activation(x):
    return np.exp(x)

def sigmoid_activation(x):
    return 1.0 / (1.0 + np.exp(-x))

def quaternion_to_rotation_matrix(q):
    # q is (x, y, z, w)
    x, y, z, w = q
    return np.array([
        [1 - 2*(y**2 + z**2), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x**2 + z**2), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x**2 + y**2)]
    ])
```

**Parameters:**
*   **Input Resolution:** $512 \times 512$ pixels [S1, unofficial].
*   **Overlap Thresholds ($\phi, \psi$):** Control the selection of context and target images during training [S1, unofficial].
    *   $\phi$: Minimum percentage of pixels in the second context image with correspondences in the first [S1, unofficial].
    *   $\psi$: Minimum percentage of pixels in the target image present in at least one context image [S1, unofficial].
    *   Typical values: Close (0.9, 0.9), Medium (0.7, 0.7), Wide (0.5, 0.5), Very Wide (0.3, 0.3) [S1, unofficial].
*   **Color Parameterization:** Constant view-independent color $S \in \mathbb{R}^3$ is used in primary experiments; view-dependent spherical harmonics are ablated [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Unseen Regions:** Supervising rendering loss for pixels obscured by context views or outside their frustums is counterproductive and can degrade performance [S1, unofficial]. The loss masking strategy is critical to mitigate this [S1, unofficial].
*   **Local Minima:** Directly supervising Gaussian positions using ground-truth point clouds (via the offset $\Delta$) avoids the local minima issues associated with probabilistic depth sampling in uncalibrated settings [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Single forward pass of the network [S1, unofficial]. Construction/export runtime is approximately 1.10 seconds on ScanNet++ with 2 views [S2].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Performance:** On ScanNet++ test scenes with 2 views:
    *   Close overlap ($\phi=0.9, \psi=0.9$): PSNR 19.66, SSIM 0.757, LPIPS 0.234 [S1, unofficial].
    *   Alternative report (ScanNet++, 2 views): PSNR 23.30, SSIM 0.823, LPIPS 0.125 [S2].
*   **Strengths:**
    *   Pose-free: Does not require camera intrinsics or extrinsics [S1, unofficial].
    *   Generalizable: Trained on ScanNet++, generalizes to uncalibrated in-the-wild images [S1, unofficial].
    *   Extrapolation: Can synthesize views beyond the stereo baseline, unlike many siblings that only interpolate [S1, unofficial].
*   **Limitations:**
    *   Relies on the quality of the MASt3R backbone for initial point cloud estimation [S1, unofficial].
    *   Performance degrades with very wide baselines (low $\phi, \psi$) due to occlusion and lack of covisibility [S1, unofficial].

## Background
Splatt3R was introduced in 2024 by Brandon, Zheng, Iro, and Victor from the University of Oxford [S1, unofficial]. It is based on the MASt3R architecture, a foundation model for 3D geometry reconstruction [S1, unofficial]. The method addresses the limitation of existing generalizable 3D-GS methods that typically restrict supervision to viewpoints between input stereo views, failing to learn extrapolation [S1, unofficial]. By extending MASt3R with a Gaussian prediction head and a novel loss masking strategy, Splatt3R enables zero-shot Gaussian splatting from uncalibrated image pairs [S1, unofficial].

## Sources
[S1] Splatt3R: Zero-Shot Gaussian Splatting from Uncalibrated Image Pairs, https://splatt3r.active.vision/, fetched 2026-10-30 (unofficial)
[S2] Gaussian Splatting for real-time scene reconstruction: Methods, systems, and trade-offs, https://doi.org/10.1016/j.patcog.2026.115120, fetched 2026-10-26

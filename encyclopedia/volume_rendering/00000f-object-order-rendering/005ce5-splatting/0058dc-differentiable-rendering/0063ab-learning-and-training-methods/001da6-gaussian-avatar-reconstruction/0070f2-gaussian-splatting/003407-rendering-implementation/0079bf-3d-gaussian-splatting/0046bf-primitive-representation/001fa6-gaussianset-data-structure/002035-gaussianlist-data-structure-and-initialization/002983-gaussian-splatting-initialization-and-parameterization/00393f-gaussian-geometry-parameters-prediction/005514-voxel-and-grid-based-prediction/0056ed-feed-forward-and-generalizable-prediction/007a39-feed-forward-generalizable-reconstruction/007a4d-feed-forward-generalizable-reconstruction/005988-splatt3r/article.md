# Splatt3R


## Overview
Splatt3R is a feed-forward, pose-free method that predicts 3D Gaussian Splat primitives directly from a pair of uncalibrated natural images, eliminating the need for camera intrinsics, extrinsics, or depth information [S1, unofficial]. It extends the MASt3R foundation model by adding a parallel "Gaussian head" to predict geometric offsets and appearance attributes, enabling novel view synthesis for both interpolated and extrapolated viewpoints [S1, unofficial]. Unlike sibling methods that restrict supervision to viewpoints between input stereo pairs, Splatt3R employs a loss masking strategy to safely supervise extrapolated views by filtering out pixels obscured or outside the context frustums [S1, unofficial].

## How it works
**Inputs and Outputs:**
* **Input:** Two uncalibrated RGB images $I_1, I_2 \in \mathbb{R}^{H \times W \times 3}$ (typically $512 \times 512$) [S1, unofficial].
* **Output:** A set of 3D Gaussian primitives $\{\mu_j, \Sigma_j, \alpha_j, c_j\}$ for each pixel in the input images [S1, unofficial][S2].

**Data Structures:**
The method predicts per-pixel Gaussian parameters [S1, unofficial]. Each Gaussian $j$ is defined by:
* Mean position $\mu_j \in \mathbb{R}^3$ [S1, unofficial].
* Covariance matrix $\Sigma_j \in \mathbb{R}^{3 \times 3}$, parameterized by rotation $q_j \in \mathbb{R}^4$ (normalized quaternion) and scale $s_j \in \mathbb{R}^3$ [S1, unofficial].
* Opacity $\alpha_j \in [0, 1]$ [S1, unofficial].
* Color $c_j \in \mathbb{R}^3$ (constant, view-independent) or spherical harmonics coefficients [S1, unofficial].

**Algorithm:**

1. **Feature Extraction:** Encode $I_1$ and $I_2$ using a shared Vision Transformer (ViT) encoder and cross-attention transformers. This backbone is based on MASt3R and is frozen during training [S1, unofficial].
2. **Base Point Prediction:** Use the frozen MASt3R backbone to predict 3D point locations $\hat{X}_1, \hat{X}_2$ and confidence maps $C_1, C_2$ in the coordinate frame of the first image [S1, unofficial].
3. **Gaussian Parameter Prediction:** Pass the fused features through a parallel "Gaussian head" (using DPT architecture) to predict per-pixel offsets $\Delta$, rotations $q$, scales $s$, opacities $\alpha$, and spherical harmonics $S$ [S1, unofficial].
4. **Mean Position Calculation:** Compute the final Gaussian mean $\mu$ by adding the predicted offset $\Delta$ to the base position $x$ predicted by MASt3R:
   $$ \mu = x + \Delta $$
   [S1, unofficial][S2]
5. **Covariance Construction:** Construct the covariance matrix $\Sigma$ from the predicted rotation $q$ and scale $s$ to ensure positive semi-definiteness:
   $$ \Sigma = R(q) S(s) S(s)^T R(q)^T $$
   where $R(q)$ is the rotation matrix derived from quaternion $q$, and $S(s)$ is the diagonal scaling matrix [S1, unofficial].
6. **Primitive Union:** Construct the final set of Gaussian primitives as the union of primitives predicted from both input images $I_1$ and $I_2$ [S1, unofficial].
7. **Rendering:** Render novel views using standard differentiable 3D Gaussian splatting (alpha blending) [S1, G, unofficial].

**Training Procedure:**
Training is performed in two stages [S1, unofficial]:
1. **Geometry Stage:** Optimize the 3D point cloud's geometry loss using the MASt3R backbone (which is pre-trained, but the Gaussian head is initialized and trained alongside or subsequently) [S1, unofficial].
2. **Novel View Synthesis Stage:** Optimize the rendering loss [S1, unofficial].

**Loss Masking:**
To handle extrapolated viewpoints, a loss mask $M$ is calculated [S1, unofficial]:
1. Unproject target image points.
2. Reproject them onto context images.
3. Check if the rendered depth matches ground truth depth and if the pixel is inside the frustum [S1, unofficial].
4. Apply Mean Squared Error (MSE) and LPIPS loss only to masked pixels:
   $$ L = \lambda_{MSE} L_{MSE}(M \odot \hat{I}, M \odot I) + \lambda_{LPIPS} L_{LPIPS}(M \odot \hat{I}, M \odot I) $$
   [S1, unofficial]

**Parameters:**
* **Activation Functions:** Normalization for quaternions, exponential for scales and offsets, sigmoid for opacities [S1, unofficial].
* **Overlap Thresholds:** Hyperparameters $\phi$ and $\psi$ control context/target selection. Typical values: Close (0.9, 0.9), Medium (0.7, 0.7), Wide (0.5, 0.5), Very Wide (0.3, 0.3) [S1, unofficial].
* **Color:** Constant view-independent color $S \in \mathbb{R}^3$ is used in experiments [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class GaussianHead(nn.Module):
    """Predicts Gaussian parameters from fused features using a DPT-like decoder."""
    def __init__(self, in_channels, hidden_channels=256):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, hidden_channels, 3, padding=1)
        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1)
        self.offset_head = nn.Conv2d(hidden_channels, 3, 1)
        self.rot_head = nn.Conv2d(hidden_channels, 4, 1)
        self.scale_head = nn.Conv2d(hidden_channels, 3, 1)
        self.alpha_head = nn.Conv2d(hidden_channels, 1, 1)
        self.color_head = nn.Conv2d(hidden_channels, 3, 1)

    def forward(self, features):
        x = F.relu(self.conv1(features))
        x = F.relu(self.conv2(x))
        # Activations per [S1, unofficial]: exp for scales/offsets, normalize for quats, sigmoid for alpha
        offsets = torch.exp(self.offset_head(x))
        rotations = F.normalize(self.rot_head(x), dim=1)
        scales = torch.exp(self.scale_head(x))
        alphas = torch.sigmoid(self.alpha_head(x))
        colors = self.color_head(x)
        return offsets, rotations, scales, alphas, colors

def quaternion_to_rotation_matrix(q):
    """Converts normalized quaternions [w, x, y, z] to 3x3 rotation matrices."""
    w, x, y, z = q[:, 0:1], q[:, 1:2], q[:, 2:3], q[:, 3:4]
    R = torch.stack([
        1 - 2*(y**2 + z**2), 2*(x*y - w*z), 2*(x*z + w*y),
        2*(x*y + w*z), 1 - 2*(x**2 + z**2), 2*(y*z - w*x),
        2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x**2 + y**2)
    ], dim=1).view(-1, 3, 3)
    return R

def compute_covariance(rotations, scales):
    """Computes covariance matrices Sigma = R S S^T R^T."""
    R = quaternion_to_rotation_matrix(rotations)
    SS_T = torch.diag_embed(scales**2)
    return torch.bmm(torch.bmm(R, SS_T), R.transpose(1, 2))

def splatt3r_forward(I1, I2, mast3r_backbone, gaussian_head):
    """
    Inference pipeline for Splatt3R.
    I1, I2: [B, 3, H, W]
    Returns: mu, Sigma, alphas, colors for all pixels from both images.
    """
    # 1. Feature Extraction & Base Point Prediction (Frozen MASt3R)
    # Predicts base points X_hat in frame of I1, and confidences [S1, unofficial]
    X_hat_1, X_hat_2, C_1, C_2 = mast3r_backbone(I1, I2)
    
    # 2. Extract cross-attended features for Gaussian Head
    features = mast3r_backbone.extract_cross_attention_features(I1, I2)
    
    # 3. Predict Gaussian Parameters
    offsets, rotations, scales, alphas, colors = gaussian_head(features)
    
    # 4. Compute Means: mu = x + delta
    mu_1 = X_hat_1 + offsets
    mu_2 = X_hat_2 + offsets
    
    # 5. Compute Covariances
    Sigma_1 = compute_covariance(rotations, scales)
    Sigma_2 = compute_covariance(rotations, scales)
    
    # 6. Construct Primitives (Union of both images)
    # Flatten spatial dimensions: [B, H*W, D]
    mu_1_flat = mu_1.permute(0, 2, 3, 1).reshape(mu_1.shape[0], -1, 3)
    mu_2_flat = mu_2.permute(0, 2, 3, 1).reshape(mu_2.shape[0], -1, 3)
    Sigma_1_flat = Sigma_1.permute(0, 2, 3, 1).reshape(Sigma_1.shape[0], -1, 3, 3)
    Sigma_2_flat = Sigma_2.permute(0, 2, 3, 1).reshape(Sigma_2.shape[0], -1, 3, 3)
    alphas_flat = alphas.permute(0, 2, 3, 1).reshape(alphas.shape[0], -1, 1)
    colors_flat = colors.permute(0, 2, 3, 1).reshape(colors.shape[0], -1, 3)
    
    all_mu = torch.cat([mu_1_flat, mu_2_flat], dim=1)
    all_Sigma = torch.cat([Sigma_1_flat, Sigma_2_flat], dim=1)
    all_alphas = torch.cat([alphas_flat, alphas_flat], dim=1)
    all_colors = torch.cat([colors_flat, colors_flat], dim=1)
    
    return all_mu, all_Sigma, all_alphas, all_colors
```

## Operating characteristics
* **Time Complexity:** The method is feed-forward, requiring a single forward pass of the network [S1, unofficial]. Construction/export runtime is approximately 1.10 seconds on ScanNet++ with 2 views [S2].
* **Memory Complexity:** Not given in the sources.
* **Performance:** On ScanNet++ test scenes with Close view overlap ($\phi=0.9, \psi=0.9$), Splatt3R achieves PSNR 19.66, SSIM 0.757, LPIPS 0.234 [S1, unofficial]. With 2 views, it achieves PSNR 23.30, SSIM 0.823, LPIPS 0.125 [S2].
* **Strengths:** Pose-free operation; handles uncalibrated images; supports extrapolated viewpoints via loss masking; fast inference [S1, unofficial].
* **Limitations:** Performance degrades with very wide baselines (lower overlap) [S1, unofficial]. Relies on the quality of the MASt3R backbone [S1, unofficial].

## Background
Splatt3R was introduced in 2024 by Brandon, Zheng, Iro, and Victor from the University of Oxford [S1, unofficial]. It builds upon the MASt3R foundation model for 3D geometry reconstruction [S1, unofficial]. The method addresses the limitation of existing generalizable 3D-GS methods that only supervise viewpoints between input stereo views, by enabling supervision of extrapolated viewpoints [S1, unofficial]. It is trained on the ScanNet++ dataset [S1, unofficial].

## Sources
[S1] Splatt3R: Zero-Shot Gaussian Splatting from Uncalibrated Image Pairs, https://splatt3r.active.vision/, fetched 2026-10-30 (unofficial)
[S2] Gaussian Splatting for real-time scene reconstruction: Methods, systems, and trade-offs, https://doi.org/10.1016/j.patcog.2026.115120, fetched 2026-10-26

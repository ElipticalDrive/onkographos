# All-in-Focus Neural Radiance Fields

Also called: DC-NeRF, Dual-Camera All-in-Focus Neural Radiance Fields

## Overview
All-in-Focus Neural Radiance Fields (DC-NeRF) is a framework for synthesizing all-in-focus (AiF) novel views from dual-camera image pairs, specifically addressing the failure of standard NeRF methods when input views suffer from consistent defocus blur due to fixed autofocus [S1]. It leverages the complementary characteristics of a smartphone's dual-camera system: the main camera provides high-resolution details, while the ultra-wide camera provides a deeper depth-of-field (DoF) as a sharp reference [S1]. Unlike standard DVR which assumes sharp inputs or inconsistent blur, DC-NeRF modifies the integration step by fusing aligned main and ultra-wide radiance fields using a defocus-aware blending mask, allowing it to restore sharp details in defocused main-camera views while preserving their high-quality regions [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $N$ viewpoints. For each viewpoint, the main camera provides a focal stack (foreground-focused and background-focused images) and the ultra-wide camera provides a single sharp image [S1]. Camera poses and intrinsics for both cameras are required [S1].
*   **Outputs:** An all-in-focus novel view for any arbitrary camera pose within the scene [S1].

**Data Structures:**
1.  **NeRF Models:** Two separate Multi-Layer Perceptrons (MLPs), denoted as $\mathcal{M}_{main}$ and $\mathcal{M}_{uw}$, representing the radiance fields for the main and ultra-wide cameras respectively [S1]. Each MLP takes a 3D position $\mathbf{x}$ and viewing direction $\mathbf{d}$ as input and outputs color $\mathbf{c}$ and volume density $\sigma$ [S1, implied by standard NeRF].
2.  **Fusion MLPs:** Two additional MLPs used for the defocus-aware fusion module. One predicts the blending weight (mask) and the other predicts the final radiance [S1].
3.  **Alignment Maps:**
    *   **Homography Matrix:** For image-level alignment [S1].
    *   **Optical Flow Field:** For pixel-level alignment [S1].
    *   **Confidence Map ($M_c$):** A binary or soft mask indicating reliable alignment regions for the ultra-wide camera [S1].
    *   **Disparity Map ($D$):** Used as a fallback blending mask if the defocus-aware module is disabled [S1].

**Numbered Steps:**
1.  **Spatial Alignment:** Align the ultra-wide camera image $I_{uw}$ to the main camera coordinate system $I_{main}$ to handle the large displacement between the two lenses [S1]. Apply image-level homography warping [S1]. Apply pixel-level optical flow warping to refine alignment [S1]. Generate the aligned ultra-wide image $I_{w,a}$ [S1]. Compute a confidence map $M_c$ to identify regions where alignment is reliable, discarding rays from low-confidence regions during training [S1].
2.  **Color Matching:** Perform histogram matching between the aligned ultra-wide image $I_{w,a}$ and the main camera image $I_{main}$ to ensure color consistency [S1].
3.  **Stage 1: Separate NeRF Training:** Train the two NeRF models independently using the aligned inputs [S1]. The Ultra-Wide Model ($\mathcal{M}_{uw}$) is supervised by rays from $I_{w,a}$, discarding rays corresponding to low-confidence regions in $M_c$ from the start of training [S1]. The Main Model ($\mathcal{M}_{main}$) is supervised by rays from the main camera focal stack [S1]. Both models use Mean Squared Error (MSE) reconstruction loss [S1].
4.  **Stage 2: Defocus-Aware Fusion:** Learn to fuse the outputs of $\mathcal{M}_{main}$ and $\mathcal{M}_{uw}$ to produce the AiF view [S1]. A defocus-aware fusion module predicts learnable defocus parameters from bokeh rendering to estimate the amount of defocus blur on each main-camera ray [S1]. The defocus parameters and the disparity map $D$ are used to calculate a defocus map, which generates a blending mask (weight) [S1]. If the fusion module is disabled, the disparity map $D$ is used directly as the fallback mask [S1]. For a novel view ray $\mathbf{r}$, the final color is computed by blending the radiance from both NeRFs using the predicted weight $w(\mathbf{r})$ [S1]. Training applies two loss terms: $L_{fusion}$ (reconstruction loss on the fused output) and $L_{focus}$ (focus-specific loss) [S1]. Removing either degrades performance [S1].

**Formulas:**
*   Reconstruction Loss: $L_{recon} = \sum_{r=1}^{N} \| C(\mathbf{r}) - \hat{C}(\mathbf{r}) \|_2^2$, where $C(\mathbf{r})$ is the rendered color and $\hat{C}(\mathbf{r})$ is the target color for ray $\mathbf{r}$ [S1].
*   Blending Formula: $C_{final}(\mathbf{r}) = w(\mathbf{r}) C_{main}(\mathbf{r}) + (1 - w(\mathbf{r})) C_{uw}(\mathbf{r})$, where $C_{main}$ and $C_{uw}$ are the colors rendered by $\mathcal{M}_{main}$ and $\mathcal{M}_{uw}$ respectively [S1]. The fusion MLP predicts a blending weight $w(\mathbf{r})$ and a radiance $\mathbf{c}_{fused}(\mathbf{r})$; the weight along with the radiance is used to render the final color [S1].

**Parameters:**
*   **Learnable Defocus Parameters:** Used in the defocus-aware fusion module to predict the defocus map [S1].
*   **Loss Weights:** For $L_{fusion}$ and $L_{focus}$ [S1].

**Edge Cases and Pitfalls:**
*   **Severe Defocus Blur:** Optical flow networks suffer from artifacts when processing severely defocused main-camera images, causing misalignment at object edges [S1].
*   **Large Displacement:** The large physical displacement between smartphone cameras makes alignment difficult [S1].
*   **Unaligned Inputs:** Directly using unaligned ultra-wide inputs with a single NeRF fails to restore blurred regions because consistent blur across main-camera views provides no supervision for ray correspondence [S1].
*   **Low-Quality Ultra-Wide Details:** The ultra-wide camera may lack fine details, preventing the restoration of specific main-camera regions [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import numpy as np

class MLP_NeRF(nn.Module):
    """Standard NeRF MLP predicting color and density."""
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(6, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 4)  # 3 for color, 1 for density
        )
    def forward(self, xyz, dirs):
        x = torch.cat([xyz, dirs], dim=-1)
        out = self.layers(x)
        return out[:, :3], torch.sigmoid(out[:, 3:])

class DefocusAwareFusionMLP(nn.Module):
    """Predicts blending weight and fused radiance."""
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(7, 128), nn.ReLU(),
            nn.Linear(128, 4)  # 1 for weight, 3 for radiance
        )
    def forward(self, defocus_map, c_main, c_uw):
        x = torch.cat([defocus_map, c_main, c_uw], dim=-1)
        out = self.layers(x)
        w = torch.sigmoid(out[:, :1])
        c_fused = out[:, 1:]
        return w, c_fused

def compute_homography(main_poses, uw_poses):
    """Standard image-level alignment using camera poses."""
    H = np.linalg.inv(main_poses) @ uw_poses
    return H

def compute_optical_flow(ref_img, target_img):
    """Standard pixel-level alignment using dense flow estimation."""
    flow = np.zeros_like(ref_img)
    # Placeholder for standard flow algorithm (e.g., Farneback or RAFT)
    return flow

def histogram_match(target, ref):
    """Standard color distribution alignment."""
    matched = np.zeros_like(target)
    for c in range(target.shape[-1]):
        hist_t, bins_t = np.histogram(target[..., c], bins=256, range=(0, 255))
        hist_r, bins_r = np.histogram(ref[..., c], bins=256, range=(0, 255))
        cdf_t = hist_t.cumsum() / hist_t.sum()
        cdf_r = hist_r.cumsum() / hist_r.sum()
        mapping = np.searchsorted(cdf_r, cdf_t)
        matched[..., c] = np.clip(mapping, 0, 255).astype(np.uint8)
    return matched

def compute_alignment_confidence(aligned_img, ref_img):
    """Generates a mask for reliable alignment regions."""
    corr = np.abs(np.correlate(aligned_img.flatten(), ref_img.flatten()))
    return (corr > 0.5).astype(np.float32)

def compute_disparity(ray_origins, ray_directions):
    """Converts ray geometry to disparity space."""
    depth = np.linalg.norm(ray_origins, axis=1)
    disparity = 1.0 / (depth + 1e-6)
    return disparity

def mse_loss(pred, target):
    """Standard Mean Squared Error."""
    return torch.mean((pred - target) ** 2)

def compute_focus_loss(rendered_img):
    """Standard sharpness metric (Laplacian variance) [G]."""
    laplacian = torch.nn.functional.conv2d(rendered_img, torch.tensor([[[[0, 1, 0], [1, -4, 1], [0, 1, 0]]]]))
    return torch.mean(laplacian ** 2)

class DCNeRF:
    def __init__(self, main_poses, uw_poses, focal_stack_images, uw_images):
        self.H = compute_homography(main_poses, uw_poses)
        self.flow = compute_optical_flow(focal_stack_images[0], uw_images)
        self.uw_aligned = histogram_match(self.flow_warp(uw_images, self.flow), focal_stack_images[0])
        self.confidence_map = compute_alignment_confidence(self.uw_aligned, focal_stack_images[0])
        self.nerf_main = MLP_NeRF()
        self.nerf_uw = MLP_NeRF()
        self.fusion_module = DefocusAwareFusionMLP()
        self.defocus_params = nn.Parameter(torch.zeros(1))

    def flow_warp(self, img, flow):
        return img  # Simplified for pseudocode clarity

    def forward(self, ray_origins, ray_directions):
        c_main, _ = self.nerf_main(ray_origins, ray_directions)
        c_uw, _ = self.nerf_uw(ray_origins, ray_directions)
        disparity = compute_disparity(ray_origins, ray_directions)
        defocus_map = self.defocus_params * disparity
        weight, c_fused = self.fusion_module(defocus_map, c_main, c_uw)
        color = weight * c_main + (1 - weight) * c_uw
        return color, weight

    def train_step(self, batch):
        c_main, _ = self.nerf_main(batch.rays)
        c_uw, _ = self.nerf_uw(batch.rays)
        disparity = compute_disparity(batch.rays)
        defocus_map = self.defocus_params * disparity
        weight, c_fused = self.fusion_module(defocus_map, c_main, c_uw)
        c_fused_blend = weight * c_main + (1 - weight) * c_uw
        L_recon = mse_loss(c_fused_blend, batch.target)
        L_focus = compute_focus_loss(c_fused_blend)
        L_fusion = L_recon
        total_loss = L_fusion + L_focus
        total_loss.backward()
        return total_loss
```

## Operating characteristics
*   **Time Complexity:** Training and inference times are higher than standard NeRF methods due to the dual-MLP fusion architecture and alignment steps [S1].
*   **Memory Complexity:** Requires storing two NeRF models and fusion MLPs [S1].
*   **Measured Performance:** On an Nvidia 3090 GPU, DC-NeRF requires 25 hours for training and 30 seconds for inference per view, compared to 18-22 hours and 14-16 seconds for baselines like Deblur-NeRF and DoF-NeRF [S1].
*   **Strengths:** Handles consistent defocus blur (fixed autofocus) where other methods fail; preserves high-fidelity details from the main camera; does not require pre-training on external datasets [S1].
*   **Limitations:** Sensitive to alignment errors at edges due to defocus; computational cost is higher; relies on the availability of a dual-camera system with a sharp ultra-wide lens [S1].
*   **When to Use:** When synthesizing novel views from smartphone dual-camera data where the main camera has consistent defocus blur and no manual refocusing is possible [S1].
*   **When Not to Use:** Not given in the sources.

## Background
DC-NeRF was introduced by Xianrui Luo, Zijin Wu, Juewen Peng, Huiqiang Sun, Zhiguo Cao, and Guosheng Lin in 2025 [S1]. It addresses the limitation of existing All-in-Focus NeRF methods (such as Deblur-NeRF, DoF-NeRF, and DP-NeRF) which require inconsistent blur (images focused on different depth planes) and fail when the camera is focused on the same target [S1]. Previous single-view deblurring methods (EasyAIF, DC2) required pre-training on external datasets and extra deblurring steps [S1]. DC-NeRF is the first to integrate a dual-camera setup directly into multi-view AiF NeRF synthesis, using the ultra-wide camera's deep DoF as a reference for the main camera's consistent blur [S1].

## Sources
[S1] Dual-Camera All-in-Focus Neural Radiance Fields, https://doi.org/10.1109/tpami.2025.3537178, fetched 2026-10-30

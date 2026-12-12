# WaH-NeRF

Also called: Where and How NeRF, Where and How: Mitigating Confusion in Neural Radiance Fields from Sparse Inputs

## Overview
WaH-NeRF is a training framework for Neural Radiance Fields from sparse inputs (NeRF-S) that mitigates rendering confusion by addressing two root causes: sample-position confusion ('WHERE to Sample?') and prediction confusion ('HOW to Predict?') [S1]. It differs from existing state-of-the-art methods (e.g., RegNeRF) by analyzing the sample-render process and mitigating confusion before volume rendering, rather than relying on regularization for rendered color and depth images after volume rendering [S1]. It combines a Deformable Sampling strategy for seen viewpoints with a Semi-Supervised NeRF Paradigm based on pose perturbation for unseen viewpoints [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $N$ seen viewpoints with associated images and camera poses (typically $N=3$) [S1].
*   **Outputs:** A trained neural network mapping 3D location $\mathbf{x}$ and viewing direction $\mathbf{d}$ to volume density $\sigma$ and view-dependent color $\mathbf{c}$, capable of rendering novel views [S1].

**Data Structures:**
*   **Neural Network:** Follows the mip-NeRF architecture [S1].
    *   $f_\theta, f_\psi$: MLPs mapping positional encoded inputs to density and color [S1].
    *   $\psi(\mathbf{x}), \kappa(\mathbf{d})$: Positional encodings for position and direction [S1].
    *   **Offset MLP:** An additional layer predicting offsets for sampling positions.
        *   Input: Intermediate features $F_\psi(\mathbf{x}) \in \mathbb{R}^{M \times d}$ from $f_\psi$ [S1].
        *   Output: Offset $O_{offset} \in \mathbb{R}^{M \times 1}$ [S1].
        *   Parameters: Weights $w_0$ and bias $b_0$, initialized to $10^{-7}$ [S1].
*   **Sampling:** Conical frustums are used. $M$ is the number of sampling points per ray/cone [S1].
*   **Patch:** Training uses a patch-based strategy. Patch size $PS \times PS$ (typically $8 \times 8$) [S1].

**Numbered Steps:**
1.  **Baseline Rendering:** For each ray/cone $r$, sample points using mip-NeRF's conical frustum sampling. Compute density $\sigma_i$ and color $\mathbf{c}_i$ for each point $i$ [S1].
2.  **Deformable Sampling (Seen Viewpoints):** For seen viewpoints, predict an offset $O_{offset}$ for each conical frustum using the Offset MLP [S1]. Shift the original sampled conical frustum positions by $O_{offset}$ along the cone for adaptive sampling [S1]. This strategy is **not** applied to unseen perspectives to ensure training stability [S1].
3.  **Semi-Supervised Paradigm (Unseen Viewpoints):** For unseen viewpoints, perturb the camera pose (radius, azimuth, polar angle) to generate unseen-perturbed rays [S1]. Render these perturbed rays to obtain pseudo-labels [S1].
4.  **Loss Calculation:** Compute the total loss combining MSE, Deformable Sampling losses, and Pixel-Patch Correspondence Loss [S1].
5.  **Optimization:** Iteratively optimize learnable parameters $\theta$ (and offset parameters) using Adam optimizer [S1].

**Formulas:**
*   **Volume Rendering:** The rendered pixel color $\hat{C}(r)$ is approximated by quadrature along rays/cones [S1]:
    $$ \hat{C}(r) = \sum_{i=1}^{M} \left( \sum_{j=1}^{i-1} \sigma_j \delta_j \right) (1 - e^{-\sigma_i \delta_i}) \mathbf{c}_i $$
    where $M$ is the number of sampling points, $\delta_i$ is the distance between the $i$-th point and its adjacent point, and $r$ represents a ray or cone [S1].

*   **Deformable Sampling Offset:**
    $$ O_{offset} = w_0 \times F_\psi(\mathbf{x}) + b_0 $$
    where $F_\psi(\mathbf{x}) \in \mathbb{R}^{M \times d}$ are intermediate features from $f_\psi$, $d$ is the feature dimension, and $w_0, b_0$ are MLP weights initialized to $10^{-7}$ [S1].

*   **Weight (Surface Probability):**
    $$ w_i = \left( \sum_{j=1}^{i-1} \sigma_j \delta_j \right) (1 - e^{-\sigma_i \delta_i}) $$
    where $w_i$ approximates the probability of the surface at point $i$ [S1].

*   **Weight-based Mutual Information Loss:**
    $$ \text{Loss}_{MI} = - \sum_{r \in R} I\left(\frac{1}{w+\epsilon}; O_{offset} \mid \text{mask}\right) $$
    where $\epsilon = 5 \times 10^{-4}$, $\text{mask}$ removes positions where $w$ is close to zero, and $I$ is mutual information [S1].
    *   Mutual Information definition:
        $$ I\left(\frac{1}{w+\epsilon}; O_{offset}\right) = H\left(\frac{1}{w+\epsilon}\right) - H\left(\frac{1}{w+\epsilon} \mid O_{offset}\right) $$
        where $H$ denotes entropy [S1].

*   **Offset Loss:**
    $$ \text{Loss}_{Offset} = \lambda \text{Loss}_{MI} + \text{Loss}_{dist} $$
    where $\lambda = 5 \times 10^{-3}$ and $\text{Loss}_{dist}$ is the distortion loss [S1].

*   **Pixel-Patch Correspondence Loss (PPC):**
    $$ \text{Loss}_{PPC} = \sum_{p=0}^{P} \sum_{r \in R} \sum_{i=0}^{PS \times PS} \frac{1}{PS \times PS} \left( \hat{C}_{unseen}(r) - \hat{C}_{perturbation(i)}^{p}(r) \right)^2 $$
    where $P$ is the amount of perturbation, $PS$ is the patch size, and $\hat{C}_{perturbation(i)}^{p}(r)$ is the $i$-th pixel (ray) in the perturbed patch corresponding to $r$ [S1].
    *   The total PPC includes RGB and depth losses: $\text{Loss}_{PPC} = \text{Loss}_{PPC}^{RGB} + \text{Loss}_{PPC}^{D}$ [S1].

*   **Total Loss:**
    $$ \text{Loss} = \text{Loss}_{MSE} + \mu \text{Loss}_{Offset} + \nu \text{Loss}_{PPC} + \text{Loss}_{smooth} $$
    where $\mu = 0.5$, $\nu = 0.5$, and $\text{Loss}_{smooth}$ improves depth smoothness for unseen viewpoints [S1].
    *   Each term includes coarse-sampling and fine-resampling losses. The coefficient of the coarse-sampling loss is set to $0.1$ [S1].

**Parameters:**
*   **Baseline:** mip-NeRF [S1].
*   **Epsilon ($\epsilon$):** $5 \times 10^{-4}$ [S1].
*   **Lambda ($\lambda$):** $5 \times 10^{-3}$ [S1].
*   **Weights/Bias ($w_0, b_0$):** Initialized to $10^{-7}$ [S1].
*   **Patch Size ($PS$):** $8 \times 8$ [S1].
*   **Hyper-parameters ($\mu, \nu$):** $0.5$ [S1].
*   **Coarse-sampling coefficient:** $0.1$ [S1].
*   **Batch Size:** 16, resulting in 1024 input rays ($|R| = 1024$) [S1].
*   **Learning Rate:** Decays exponentially from $10^{-3}$ to $5 \times 10^{-5}$ by a factor of 10 every 2500 iterations [S1].
*   **Iterations:** 20,000 total for Realistic Synthetic 360° dataset [S1].
*   **Checkpoints:** Saved every 5,000 iterations [S1].
*   **Sparse View Setting:** $N=3$ viewpoints randomly selected for training [S1].

**Edge Cases and Pitfalls:**
*   **Training $w_0, b_0$ from scratch:** Sub-optimal because low-weight sample conical frustums struggle to offset towards the surface. Addressed by Weight-based Mutual Information Loss [S1].
*   **Vanilla MSE for Perturbation:** Struggles with pixel-wise correspondence due to mismatches from minor camera pose perturbations. Addressed by Pixel-Patch Correspondence Loss [S1].
*   **Deformable Sampling on Unseen Views:** Not applied to unseen perspectives to ensure training stability [S1].
*   **Pre-training:** WaH-NeRF renders a complete scene without pre-training models and without mainstream image-warping techniques [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class WaHNeRF:
    def __init__(self, baseline_mipnerf, offset_mlp, config):
        """
        Initialize WaH-NeRF.
        :param baseline_mipnerf: The mip-NeRF model (MLPs f_theta, f_psi).
        :param offset_mlp: MLP predicting offset O_offset.
        :param config: Dictionary of hyperparameters.
        """
        self.model = baseline_mipnerf
        self.offset_mlp = offset_mlp
        self.config = config
        for param in self.offset_mlp.parameters():
            param.data.fill_(1e-7)
        self.epsilon = config.get('epsilon', 5e-4)
        self.lambda_mi = config.get('lambda_mi', 5e-3)
        self.mu = config.get('mu', 0.5)
        self.nu = config.get('nu', 0.5)
        self.patch_size = config.get('patch_size', 8)
        self.coarse_coeff = config.get('coarse_coeff', 0.1)
        self.optimizer = torch.optim.Adam(list(self.model.parameters()) + list(self.offset_mlp.parameters()), lr=1e-3)
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=2500, gamma=0.1)

    def get_offset(self, x_features):
        """Predict offset for sampling positions."""
        return self.offset_mlp(x_features)

    def compute_weight(self, sigma, delta):
        """Compute surface probability weight w_i."""
        sigma_delta = sigma * delta
        cum_sum = torch.cumsum(sigma_delta, dim=0)
        cum_sum_shifted = F.pad(cum_sum, (1, 0), value=0)[:-1]
        transmittance_term = 1 - torch.exp(-sigma * delta)
        return cum_sum_shifted * transmittance_term

    def compute_entropy(self, tensor, bins=256):
        """Calculate entropy using histogram binning."""
        min_val, max_val = tensor.min(), tensor.max()
        if min_val == max_val:
            return torch.tensor(0.0, device=tensor.device)
        hist, _ = torch.histogram(tensor, bins=bins, range=(min_val, max_val))
        probs = hist / hist.sum()
        probs = probs[probs > 0]
        return -torch.sum(probs * torch.log(probs + 1e-10))

    def compute_mi_loss(self, weights, offsets):
        """Compute Weight-based Mutual Information Loss."""
        mask = weights > self.epsilon
        w_masked = weights[mask]
        o_masked = offsets[mask]
        if w_masked.numel() == 0:
            return torch.tensor(0.0, device=weights.device)
        inv_w = 1.0 / (w_masked + self.epsilon)
        h_inv_w = self.compute_entropy(inv_w)
        bins = 32
        min_w, max_w = inv_w.min(), inv_w.max()
        min_o, max_o = o_masked.min(), o_masked.max()
        if min_w == max_w or min_o == max_o:
            return torch.tensor(0.0, device=weights.device)
        joint_hist, _, _ = torch.histogramdd(torch.stack([inv_w, o_masked], dim=1), bins=bins, range=[[min_w, max_w], [min_o, max_o]])
        joint_probs = joint_hist / joint_hist.sum()
        joint_probs = joint_probs[joint_probs > 0]
        h_joint = -torch.sum(joint_probs * torch.log(joint_probs + 1e-10))
        h_o = self.compute_entropy(o_masked)
        h_inv_w_given_o = h_joint - h_o
        mi = h_inv_w - h_inv_w_given_o
        return -torch.sum(mi)

    def compute_ppc_loss(self, unseen_colors, perturbed_colors, patch_size):
        """Compute Pixel-Patch Correspondence Loss."""
        n_patches = perturbed_colors.shape[0] // (patch_size * patch_size)
        perturbed_patches = perturbed_colors.view(n_patches, patch_size * patch_size, 3)
        avg_perturbed_patch = perturbed_patches.mean(dim=1)
        mse = F.mse_loss(unseen_colors, avg_perturbed_patch)
        return mse

    def forward(self, rays, poses, gt_colors, is_seen):
        """Forward pass for a batch of rays."""
        sigma, color, features = self.model(rays, poses)
        loss_offset = torch.tensor(0.0, device=sigma.device)
        loss_ppc = torch.tensor(0.0, device=sigma.device)
        loss_smooth = torch.tensor(0.0, device=sigma.device)

        if is_seen.any():
            offset = self.get_offset(features)
            # Shift sampling positions along the cone by O_offset
            shifted_sigma, shifted_color = self.render_with_offset(rays, poses, offset)
            delta = compute_delta(shifted_sigma)
            weights = self.compute_weight(shifted_sigma, delta)
            loss_mi = self.compute_mi_loss(weights, offset)
            # Loss_dist is not detailed in the sources [G]
            loss_dist = compute_distortion_loss(shifted_sigma, delta)
            loss_offset = self.lambda_mi * loss_mi + loss_dist

        if not is_seen.all():
            perturbed_poses = perturb_poses(poses[~is_seen])
            perturbed_sigma, perturbed_color, _ = self.model(rays[~is_seen], perturbed_poses)
            loss_ppc = self.compute_ppc_loss(shifted_color[~is_seen], perturbed_color, self.patch_size)
            # Depth consistency is added per sources [S1]
            loss_ppc += compute_depth_ppc_loss(shifted_sigma[~is_seen], perturbed_sigma)

        loss_mse = F.mse_loss(shifted_color, gt_colors)
        # Loss_smooth improves depth smoothness [S1]
        loss_smooth = compute_smoothness_loss(shifted_sigma)
        total_loss = loss_mse + self.mu * loss_offset + self.nu * loss_ppc + loss_smooth
        return shifted_color, shifted_sigma, total_loss

    def step(self, rays, poses, gt_colors, is_seen):
        """Perform one optimization step."""
        self.optimizer.zero_grad()
        _, _, loss = self.forward(rays, poses, gt_colors, is_seen)
        loss.backward()
        self.optimizer.step()
        self.scheduler.step()
        return loss.item()

def compute_delta(sigma):
    # Compute distances between consecutive sampling points
    pass # Not given in the sources.

def compute_distortion_loss(sigma, delta):
    # Standard distortion loss implementation
    pass # Not given in the sources.

def compute_smoothness_loss(sigma):
    # Implementation depends on depth prediction
    pass # Not given in the sources.

def perturb_poses(poses):
    # Perturb camera pose (radius, azimuth, polar angle)
    pass # Not given in the sources.
```

## Operating characteristics
*   **Time and Memory Complexity:** WaH-NeRF uses mip-NeRF as a baseline, which shares training parameters in two stages (coarse and fine sampling) [S1]. The addition of the Deformable Sampling strategy adds an MLP layer for offset prediction, increasing memory for the offset parameters [S1]. The Semi-Supervised Paradigm requires rendering perturbed rays, increasing computational cost per iteration compared to standard NeRF [S1].
*   **Measured Performance:** On the Realistic Synthetic 360° dataset with 3 inputs, WaH-NeRF achieved mean PSNR of 17.90, SSIM of 0.776, and LPIPS of 0.230 [S1]. On the LLFF dataset with 3 inputs, it achieved mean PSNR of 19.23, SSIM of 0.457, and LPIPS of 0.312 [S1].
*   **Scaling:** WaH-NeRF surpasses the previous state-of-the-art method (RegNeRF) by 0.87 PSNR, 0.046 SSIM, and 0.048 LPIPS on the Realistic Synthetic 360° dataset [S1]. It achieves a substantial improvement of 1.18 PSNR, 0.065 SSIM, and 0.060 LPIPS over the baseline model (mip-NeRF with patch-based training) [S1].
*   **Strengths:** Mitigates confusion in sparse view settings by addressing root causes (sampling and prediction) rather than post-rendering regularization [S1]. Uses semi-supervised learning with pose perturbation, avoiding time-consuming image warping [S1].
*   **Limitations:** Relies on pose perturbation, which may not capture all variations in unseen views [S1]. The Deformable Sampling strategy is not applied to unseen views, potentially limiting its effectiveness in highly sparse scenarios with large viewpoint gaps [S1].
*   **When to use:** When rendering from sparse inputs (e.g., 3 views) and avoiding pre-training or image warping is desired [S1].
*   **When not to use:** When dense inputs are available, as the benefits of sparse-view specific modules may be negligible [S1].

## Background
WaH-NeRF was proposed by Yanqi Bao et al. in 2023 [S1]. It addresses the performance degradation of NeRF when dealing with sparse inputs, a phenomenon referred to as "CONFUSION" [S1]. The method builds on mip-NeRF, which uses conical frustum sampling to enhance the receptive field and compensate for instability with sparse viewpoints [S1]. It follows the experimental settings of InfoNeRF, rendering complete scenes without pre-training or image-warping techniques [S1].

## Sources
[S1] Where and How: Mitigating Confusion in Neural Radiance Fields from Sparse Inputs, https://doi.org/10.1145/3581783.3613769, fetched 2026-10-29

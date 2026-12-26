# InfiniSplat v2

Also called: InfiniSplat

## Overview
InfiniSplat v2 is a feed-forward Gaussian reconstruction method for arbitrary input views that decouples geometry and attribute prediction, uses ground-truth (GT) camera poses for alignment during training, and employs large-angle target view supervision to improve rendering quality under large viewpoint changes [S1, unofficial]. It differs from its parent [Feed-forward Generalizable Reconstruction](24591-feed-forward-generalizable-reconstruction.md) and siblings like [DA3-GS](12847-anysplat-pipeline.md) by freezing the geometry branch to prevent geometric degradation caused by joint optimization, and by using GT poses to avoid pose errors that misguide the network under large-angle supervision [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** $N$ input RGB images $I_C = \{I_i\}_{i \in C}$ and optional pose conditions $Q_C$ (camera intrinsics and poses) [S1, unofficial].
*   **Outputs:** A set of $M$ 3D Gaussians $\mathcal{G} = \{(\mu_m, \xi_m)\}_{m=1}^M$, where $\mu_m \in \mathbb{R}^3$ is the center and $\xi_m = (\alpha_m, s_m, q_m, c_m)$ contains opacity, three-axis scale, rotation, and zeroth-order spherical-harmonic (SH) color [S1, unofficial].

**Data Structures:**
*   **Gaussian Set:** A list of $M$ primitives storing $\mu_m, \alpha_m, s_m, q_m, c_m$ [S1, unofficial].
*   **Hidden State:** A 16-dimensional vector $h$ per Gaussian, used in Stage II refinement [S1, unofficial].

**Parameters:**
*   Voxel merging side length: $0.004$ in the scale-normalized reconstruction frame [S1, unofficial].
*   Opacity pruning threshold $\tau_\alpha$: $0.01$ [S1, unofficial].
*   Mask thresholds: $\tau_{abs} = 0.03$, $\tau_{rel} = 0.01$ [S1, unofficial].
*   Learning rates: Stage I ($10^{-6}$ for last 10 Transformer blocks, $2 \times 10^{-4}$ for Gaussian head); Stage II ($2 \times 10^{-4}$) [S1, unofficial].
*   Rendering: `gsplat` with `eps2d=10^-2` [S1, unofficial].

**Algorithm:**

The method consists of two stages. Stage I predicts initial Gaussians. Stage II refines attributes using a learned updater [S1, unofficial].

### Stage I: Initial Reconstruction

1.  **Feature Extraction:** Initialize two branches from pretrained DA3 weights: a frozen geometry branch $\Phi_{geo}$ and a trainable attribute branch $\Phi_{attr}$ [S1, unofficial].
    $$ \hat{C}, \hat{\Pi}_C = \Phi_{geo}(I_C; Q_C) $$
    $$ F_C = \Phi_{attr}(I_C; Q_C) $$
    Only the last $K$ Transformer blocks of $\Phi_{attr}$ are fine-tuned; $\Phi_{geo}$ remains frozen [S1, unofficial].

2.  **Scale Alignment:** Express predicted and GT poses relative to their respective reference cameras (first input view in sorted order) [S1, unofficial]. Normalize predicted depths and translations by $s_{norm} > 0$ [S1, unofficial]. Fit an Umeyama similarity transform from the GT trajectory to the normalized predicted trajectory using only input-camera center correspondences [S1, unofficial]. Retain the scale factor $s_C$ [S1, unofficial]. Apply scale to translations: $\hat{t}_v^\star = s_C t_v^\star$, rotations unchanged [S1, unofficial].

3.  **Point Construction:** Construct Gaussian centers $\mu_m$ from normalized predicted z-depth, GT intrinsics, and scale-aligned GT poses [S1, unofficial].

4.  **Attribute Prediction:** Use a DPT decoder to map $F_C$ to per-pixel attributes $\xi$ [S1, unofficial].

5.  **Voxel Merging and Pruning:** Merge points into Gaussians using voxel merging with side length $0.004$ [S1, unofficial]. Prune Gaussians with opacity $\alpha_m < \tau_\alpha = 0.01$ [S1, unofficial]. Let the resulting scene be $\mathcal{G}_0$ [S1, unofficial].

6.  **Rendering and Loss:** Render $\mathcal{G}_0$ into input and target views $v \in V = C \cup T$:
    $$ \hat{I}_v = R(\mathcal{G}_0; \hat{\Pi}_v^\star) $$
    Construct visibility masks $M_v$. A target pixel is retained if it has finite GT depth $> 10^{-6}$, passes validity mask, and satisfies:
    $$ |z_{proj} - d_{src}| \leq \max(\tau_{abs}, \tau_{rel} d_{src}) $$
    where $z_{proj}$ is point depth in input camera, $d_{src}$ is sampled depth [S1, unofficial].
    Compute LPIPS spatial distance map $d_v = \text{LPIPS}_{spatial}(M_v \odot \hat{I}_v, M_v \odot I_v)$, with invalid regions zeroed [S1, unofficial].
    Loss:
    $$ \mathcal{L}_I = \frac{\sum_{v \in V} \sum_p M_v(p) [e_v(p) + d_v(p)]}{\max(1, \sum_{v \in V} \sum_p M_v(p))} $$
    where $e_v(p)$ is the RGB-channel-averaged absolute error at pixel $p$ [S1, unofficial].

### Stage II: Learned Refinement

1.  **Feature Preparation:** Project DPT features to 8 channels via learnable $1 \times 1$ conv, merge using Gaussian voxel groups/weights, and reuse [S1, unofficial]. Initialize 16-dim hidden state $h$ via linear projection [S1, unofficial].

2.  **Refiner Architecture:** Concatenate image features, current attributes, gradient feedback, neighbor distances, and hidden states. Project to 64 dims. Process through four KNN Transformer blocks [S1, unofficial]. Each block: single-head attention over 8 neighbors, LayerNorm, MLP, residual connections [S1, unofficial]. Output concatenated with input, MLP predicts attribute and hidden-state increments [S1, unofficial].

3.  **Feedback Loss:** Render current scene into input views [S1, unofficial]. Compute feedback loss:
    $$ \ell_{fb} = 0.8 L_1 + 0.2 L_{DSSIM} $$
    where $L_{DSSIM} = (1 - \text{SSIM})/2$ over valid regions [S1, unofficial].

4.  **Gradient Handling:** Compute gradients w.r.t Gaussian attributes [S1, unofficial]. Normalize and detach them before entering the shared updater [S1, unofficial]. Gaussian centers, counts, and correspondence remain fixed [S1, unofficial].

5.  **Attribute Update:** Let $\Delta \log s, \Delta \text{logit}_\alpha, \Delta \text{logit}_q, \Delta \text{logit}_c$ be the predicted increments [S1, unofficial].
    $$ s_{new} = s_{old} \exp(\Delta \log s) $$
    $$ \text{logit}_\alpha^{new} = \text{clip}(0.1 \tanh(\text{raw}_\alpha), 10^{-6}, 1-10^{-6}) $$
    $$ \text{logit}_q^{new} = \text{clip}(0.25 \tanh(\text{raw}_q), 10^{-6}, 1-10^{-6}) $$
    $$ \text{logit}_c^{new} = \text{clip}(1.0 \tanh(\text{raw}_c), 10^{-6}, 1-10^{-6}) $$
    $$ h^{new} = h^{old} + 0.1 \tanh(\text{raw}_h) $$
    with $a_\alpha = 0.1, a_q = 0.25, a_c = 1.0$ [S1, unofficial].

6.  **Surrogate Loss:** Let $x_k$ collect updated parameters [S1, unofficial]. Compute rendering gradients on independent leaf copies $z_k = \text{sg}(x_k)$:
    $$ r_k = \text{sg}(\nabla_z \mathcal{L}_{render}(z_k)) $$
    Proxy loss:
    $$ \mathcal{L}_{kproxy} = \text{sg}(\mathcal{L}_{render}(z_k)) + \langle x_k - \text{sg}(x_k), r_k \rangle $$
    [S1, unofficial].

7.  **Multi-step Objective:** Sample $K_r \in \{1, 2, 3\}$ updates during training, 3 at inference [S1, unofficial].
    $$ \mathcal{L}_{II} = \sum_{k=1}^{K_r} 0.9^{K_r-k} \mathcal{L}_{krender} + 0.1 \mathcal{L}_{opacity} $$
    where $\mathcal{L}_{opacity} = \frac{1}{M} \sum_{m=1}^M [\text{logit}_\epsilon(\alpha_m^{K_r}) - \text{logit}_\epsilon(\alpha_m^0)]^2$, $\epsilon=10^{-6}$ [S1, unofficial].

8.  **Chunked Execution:** Reuse global KNN graph [S1, unofficial]. Sort along longest voxel-coordinate axis [S1, unofficial]. Expand core sets of at most 200,000 points with four-hop neighborhoods [S1, unofficial]. Bisect chunks exceeding 300,000 points recursively by point count along core sets' longest axes [S1, unofficial]. Retain only core-point outputs [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class InfiniSplatV2:
    def __init__(self, config):
        self.phi_geo = nn.ModuleDict() # Frozen geometry branch
        self.phi_attr = nn.ModuleDict() # Trainable attribute branch
        self.gaussian_head = nn.Linear(256, 4) # DPT decoder mapping to attributes
        self.refiner = nn.ModuleList([nn.Linear(64, 64) for _ in range(4)]) # 4 KNN Transformer blocks
        self.voxel_size = 0.004
        self.alpha_thresh = 0.01
        self.tau_abs = 0.03
        self.tau_rel = 0.01
        self.eps = 1e-6

    def stage_i(self, images, poses=None):
        # 1. Feature Extraction
        pred_depth, pred_cameras = self.phi_geo(images, poses)
        features = self.phi_attr(images, poses)

        # 2. Scale Alignment
        pred_traj = normalize_trajectory(pred_cameras)
        gt_traj = normalize_trajectory(poses)
        s_C = fit_umeyama_scale(gt_traj, pred_traj)

        # 3. Point Construction
        centers = backproject(pred_depth, poses.intrinsics, scale_align(poses, s_C))

        # 4. Attribute Prediction
        attributes = self.gaussian_head(features)

        # 5. Voxel Merging and Pruning
        gaussians = voxel_merge(centers, attributes, self.voxel_size)
        gaussians = prune_opacity(gaussians, self.alpha_thresh)
        return gaussians, s_C

    def stage_ii(self, gaussians, images, poses, gt_depths, masks):
        hidden_states = torch.zeros(gaussians.count, 16)
        knn_graph = build_knn_graph(gaussians)

        # Sample K_r updates during training, 3 at inference
        K_r = torch.randint(1, 4, (1,)).item() if self.training else 3

        for k in range(1, K_r + 1):
            # Render current scene into input views
            rendered_images = render_gaussians(gaussians, poses)

            # Compute Feedback Loss
            fb_loss = 0.8 * F.l1_loss(rendered_images, images) + 0.2 * compute_dssim(rendered_images, images)

            # Compute Gradients w.r.t Gaussian attributes
            grad_attrs = torch.autograd.grad(fb_loss, gaussians.attributes, retain_graph=True)[0]
            grad_attrs = normalize_and_detach(grad_attrs)

            # Refiner Update
            increments = self.refiner(
                features=extract_features(images),
                attributes=gaussians.attributes,
                gradients=grad_attrs,
                knn_graph=knn_graph,
                hidden_states=hidden_states
            )

            # Apply Updates
            gaussians = apply_updates(gaussians, increments)
            hidden_states = update_hidden_states(hidden_states, increments.hidden)

            # Compute Multi-step Loss
            outer_loss = compute_outer_loss(rendered_images, images, masks)
            opacity_reg = compute_opacity_reg(gaussians.attributes)
            loss = 0.9**(K_r-k) * outer_loss + 0.1 * opacity_reg

            # Backprop through refiner only (surrogate loss)
            loss.backward()

        return gaussians

    def apply_updates(self, gaussians, increments):
        # Scale update
        new_scales = gaussians.scales * torch.exp(increments.log_scale)
        # Opacity, Rotation, RGB updates with tanh clipping
        new_alpha_logits = torch.clamp(0.1 * torch.tanh(increments.alpha_raw), self.eps, 1-self.eps)
        new_rot_logits = torch.clamp(0.25 * torch.tanh(increments.rot_raw), self.eps, 1-self.eps)
        new_rgb_logits = torch.clamp(1.0 * torch.tanh(increments.rgb_raw), self.eps, 1-self.eps)
        gaussians.scales = new_scales
        gaussians.alpha_logits = new_alpha_logits
        gaussians.rot_logits = new_rot_logits
        gaussians.rgb_logits = new_rgb_logits
        return gaussians

# Helper functions defined per evidence
def normalize_trajectory(cameras):
    # Normalize predicted depths and translations by snorm > 0
    return cameras / cameras.norm(dim=-1, keepdim=True)

def fit_umeyama_scale(gt_traj, pred_traj):
    # Fit Umeyama similarity transform from GT to normalized predicted trajectory
    # using only input-camera center correspondences, retaining scale sC [G]
    gt_mean = gt_traj.mean(dim=0)
    pred_mean = pred_traj.mean(dim=0)
    gt_centered = gt_traj - gt_mean
    pred_centered = pred_traj - pred_mean
    scale = (gt_centered * pred_centered).sum() / (gt_centered ** 2).sum()
    return scale

def scale_align(poses, s_C):
    # Apply scale to translations, rotations unchanged
    poses.translation = poses.translation * s_C
    return poses

def backproject(depth, intrinsics, poses):
    # Construct centers from normalized predicted z-depth, GT intrinsics, scale-aligned GT poses [G]
    rays = intrinsics.inv() @ poses.translation.unsqueeze(-1)
    return depth.unsqueeze(-1) * rays

def voxel_merge(centers, attributes, voxel_size):
    # Merge points into Gaussians using voxel merging with side length 0.004 [G]
    grid = torch.floor(centers / voxel_size).long()
    unique, inverse = torch.unique(grid, return_inverse=True, dim=0)
    merged_centers = torch.zeros_like(centers)
    merged_attributes = torch.zeros_like(attributes)
    for i in range(unique.size(0)):
        mask = inverse == i
        merged_centers[i] = centers[mask].mean(dim=0)
        merged_attributes[i] = attributes[mask].mean(dim=0)
    return merged_centers, merged_attributes

def prune_opacity(gaussians, threshold):
    # Prune Gaussians with opacity below threshold
    mask = gaussians.opacity > threshold
    return gaussians[mask]

def build_knn_graph(gaussians):
    # Global KNN graph storing neighbor indices, reused across refinement steps [G]
    dists = torch.cdist(gaussians.centers, gaussians.centers)
    return dists.topk(8, largest=False).indices

def extract_features(images):
    # Extract image features for refiner input
    return images

def compute_dssim(rendered, target):
    # DSSIM = (1 - SSIM)/2 over valid regions [G]
    # Note: Exact SSIM implementation not provided in sources [G]
    ssim_approx = 1.0 - F.mse_loss(rendered, target)
    return (1 - ssim_approx) / 2

def compute_outer_loss(rendered, target, masks):
    # Outer loss: 0.8L1 + 0.2LDSSIM + 0.5LLPIPS [G]
    l1 = F.l1_loss(rendered, target)
    dssim = compute_dssim(rendered, target)
    # Note: Exact LPIPS implementation not provided in sources [G]
    lpips_approx = F.l1_loss(rendered, target)
    return 0.8 * l1 + 0.2 * dssim + 0.5 * lpips_approx

def compute_opacity_reg(attributes):
    # Opacity regularization penalizes change in logits between final and initial Gaussians
    return torch.mean((attributes.logit_alpha_final - attributes.logit_alpha_initial)**2)

def normalize_and_detach(grad):
    # Normalize and detach gradients before entering shared updater
    norm = grad.norm()
    return (grad / (norm + 1e-8)).detach()

def update_hidden_states(h, increments):
    # Hidden state update: h_new = h_old + 0.1 tanh(raw_h)
    return h + 0.1 * torch.tanh(increments.hidden_raw)
```

## Operating characteristics
*   **Time Complexity:** Stage I is dominated by the DA3 backbone and DPT decoder, which are feed-forward [S1, unofficial]. Stage II involves iterative refinement with KNN queries and transformer blocks [S1, unofficial].
*   **Memory Complexity:** Depends on the number of Gaussians $M$ [S1, unofficial]. Chunked execution processes subsets but adds overhead for neighborhood recomputation [S1, unofficial].
*   **Performance:** Achieves state-of-the-art mean LPIPS and DISTS on six datasets in both pose-conditioned and pose-free settings [S1, unofficial]. In pose-conditioned setting, reduces LPIPS and DISTS by 25.8% and 32.9% respectively compared to strongest baselines [S1, unofficial].
*   **Strengths:** Decoupled geometry/attribute prediction prevents flying-point artifacts [S1, unofficial]. GT pose alignment improves stability under large viewpoint changes [S1, unofficial]. Large-angle supervision constrains Gaussian shapes effectively [S1, unofficial].
*   **Limitations:** Requires GT poses during training for alignment [S1, unofficial]. Pose-free setting relies on reference cameras for scale estimation [S1, unofficial]. Joint optimization of geometry and attributes is avoided, which may limit joint adaptability [S1, unofficial].

## Background
InfiniSplat v2 is introduced in the cited paper [S1, unofficial]. It builds on DA3-GS and InfiniSplat, addressing limitations in Gaussian attribute learning and geometric degradation [S1, unofficial]. It is part of the family of feed-forward Gaussian reconstruction methods that predict 3D Gaussian primitives from input images using a neural network [S1, unofficial].

## Sources
[S1] InfiniSplat v2: Analyzing and Improving Feed-Forward 3DGS from Any Views, https://arxiv.org/abs/2610.20341, fetched 2026-10-29 (unofficial)

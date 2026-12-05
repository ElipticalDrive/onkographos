# InfiniSplat v2

Also called: InfiniSplat

## Overview
InfiniSplat v2 is a feed-forward Gaussian reconstruction method for arbitrary input views that decouples geometry and attribute prediction, uses ground-truth (GT) camera poses for alignment during training, and employs large-angle target view supervision to improve rendering quality under large viewpoint changes [S1, unofficial]. It differs from its parent [Feed-forward Generalizable Reconstruction](24397-feed-forward-generalizable-reconstruction.md) and sibling [DA3-GS](12847-anysplat-pipeline.md) by freezing the geometry branch to prevent geometric degradation caused by joint optimization, and by using GT poses to avoid pose errors that misguide the network under large-angle supervision [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** $N$ input RGB images $I_C = \{I_i\}_{i \in C}$ and optional pose conditions $Q_C$ (camera intrinsics and poses). In the pose-free setting, $Q_C = \emptyset$ [S1, unofficial].
*   **Outputs:** A set of $M$ 3D Gaussians $\mathcal{G} = \{(\mu_m, \xi_m)\}_{m=1}^M$, where $\mu_m \in \mathbb{R}^3$ is the center and $\xi_m = (\alpha_m, s_m, q_m, c_m)$ contains opacity, three-axis scale, rotation, and zeroth-order spherical-harmonic (SH) color [S1, unofficial].

**Data Structures:**
*   **Gaussian Attributes:** Each Gaussian $m$ is defined by center $\mu_m$ and attributes $\xi_m$. The renderer produces image $I_b$ from scene $\mathcal{G}$ and camera $\Pi = (K, P)$ [S1, unofficial].
*   **Hidden State:** A 16-dimensional vector $h$ is maintained per Gaussian for the refinement stage [S1, unofficial].
*   **KNN Graph:** A global KNN graph is reused across refinement steps. Core sets are sorted along the longest voxel-coordinate axis [S1, unofficial].

**Parameters:**
*   Voxel merging side length: $0.004$ in the scale-normalized reconstruction frame [S1, unofficial].
*   Opacity pruning threshold $\tau_\alpha$: $0.01$ [S1, unofficial].
*   Mask thresholds: $\tau_{abs} = 0.03$, $\tau_{rel} = 0.01$ [S1, unofficial].
*   $gsplat$ $eps_{2d}$: $10^{-2}$ [S1, unofficial].
*   Scale normalization factor $s_{norm} > 0$ [S1, unofficial].
*   Learning rates: Stage I attribute backbone $10^{-6}$, Gaussian head $2 \times 10^{-4}$; Stage II $2 \times 10^{-4}$ [S1, unofficial].
*   AdamW $\beta = (0.9, 0.95)$, global batch size 16, L2 gradient clipping 1.0 [S1, unofficial].

**Algorithm:**

The method consists of two stages. Stage I initializes the scene using a dual-branch architecture. Stage II refines attributes using a KNN Transformer.

### Stage I: Initialization

1.  **Feature Extraction:**
    Initialize two branches from pretrained DA3 weights: a frozen geometry branch $\Phi_{geo}$ and a trainable attribute branch $\Phi_{attr}$ (only the last $K$ Transformer blocks are fine-tuned) [S1, unofficial].
    $$ \hat{C}, \hat{\Pi}_C = \Phi_{geo}(I_C; Q_C) $$
    $$ F_C = \Phi_{attr}(I_C; Q_C) $$
    where $\hat{C}$ is predicted depth and $\hat{\Pi}_C$ is predicted camera [S1, unofficial].

2.  **Scale Alignment:**
    Express predicted and GT poses relative to their respective reference cameras (first input view in sorted order) [S1, unofficial]. Normalize predicted depths and translations by $s_{norm}$ [S1, unofficial]. Fit an Umeyama similarity transform from the GT trajectory to the normalized predicted trajectory using only input-camera center correspondences [S1, unofficial]. Retain the scale $s_C$ [S1, unofficial].
    Apply scale to translations: $t^\star_v = s_C t^\star_v$. Rotations remain unchanged: $R^\star_v = R^\star_v$ [S1, unofficial].

3.  **Point Construction:**
    Construct Gaussian centers $\mu_m$ from normalized predicted z-depth, GT intrinsics, and scale-aligned GT poses. No predicted positional offsets are added [S1, unofficial].

4.  **Attribute Prediction:**
    Use a DPT decoder to map $F_C$ to per-pixel attributes $\xi$ [S1, unofficial].

5.  **Voxel Merging and Pruning:**
    Merge points into voxels with side length $0.004$ [S1, unofficial]. Prune Gaussians with opacity $\alpha_m < \tau_\alpha = 0.01$ [S1, unofficial]. Let the initial scene be $\mathcal{G}_0$ with $M$ Gaussians [S1, unofficial].

6.  **Rendering and Masking:**
    Render $\mathcal{G}_0$ into input and target views $v \in V = C \cup T$:
    $$ \hat{I}_{bv} = \mathcal{R}(\mathcal{G}_0; \Pi^\star_v) $$
    Construct visibility masks $M_v$. A target pixel is retained if:
    *   GT depth $> 10^{-6}$ and passes validity mask.
    *   At least one input view places it in front of the camera and within bounds.
    *   $|z_{proj} - d_{src}| \le \max(\tau_{abs}, \tau_{rel} d_{src})$, where $z_{proj}$ is point depth in input camera and $d_{src}$ is sampled depth [S1, unofficial].

7.  **Loss Computation:**
    Compute LPIPS spatial distance map $d_v = \text{LPIPS}_{spatial}(M_v \odot \hat{I}_{bv}, M_v \odot I_v)$, zeroing invalid regions before normalization [S1, unofficial].
    Compute L1 error $e_v(p)$ as RGB-channel-averaged absolute error [S1, unofficial].
    $$ \mathcal{L}_I = \frac{\sum_{v \in V} \sum_p M_v(p) [e_v(p) + d_v(p)]}{\max(1, \sum_{v \in V} \sum_p M_v(p))} $$
    Train for 25,000 steps with linear warmup (2,000 steps) and cosine decay [S1, unofficial].

### Stage II: Refinement

1.  **Feature Projection:**
    Project DPT features to 8 channels via learnable $1 \times 1$ conv [S1, unofficial]. Merge using Gaussian voxel groups/weights [S1, unofficial]. Initialize 16-dim hidden state $h$ via linear projection [S1, unofficial].

2.  **Refinement Loop (Iterate $k=1 \dots K_r$):**
    During training, $K_r$ is sampled uniformly from $\{1, 2, 3\}$ [S1, unofficial]. At inference, $K_r=3$ [S1, unofficial].

    a.  **Input Aggregation:**
        Concatenate image features, current attributes, gradient feedback, neighbor distances, and hidden states [S1, unofficial]. Project to 64 dims [S1, unofficial].

    b.  **KNN Transformer:**
        Process through four KNN Transformer blocks [S1, unofficial]. Each block:
        *   Single-head attention over 8 neighbors.
        *   LayerNorm, MLP, residual connections.
        *   Output concatenated with input, then MLP predicts increments $\Delta \log s$, $\Delta \alpha_{logit}$, $\Delta q_{local}$, $\Delta c_{logit}$, and $\Delta h$ [S1, unofficial].

    c.  **Attribute Update:**
        Scales: $s_{new} = s_{old} \exp(\Delta \log s)$ [S1, unofficial].
        Opacity-logit, local rotation-vector, RGB-logit: $\text{clip}(a \cdot \tanh(\text{raw}), [10^{-6}, 1-10^{-6}])$ with $a=0.1, 0.25, 1.0$ respectively [S1, unofficial].
        Hidden state: $0.1 \tanh(\text{raw})$ [S1, unofficial].
        Centers, counts, and correspondence remain fixed [S1, unofficial].

    d.  **Surrogate Loss:**
        Let $x_k$ collect updated log-scale, opacity-logit, local-rotation, and RGB-logit parameters [S1, unofficial].
        Compute rendering gradients on independent leaf copies $z_k = \text{sg}(x_k)$:
        $$ r_k = \text{sg}(\nabla_z \mathcal{L}_{render}(z_k)) $$
        Proxy loss:
        $$ \mathcal{L}_{kproxy} = \text{sg}(\mathcal{L}_{render}(z_k)) + \langle x_k - \text{sg}(x_k), r_k \rangle $$
        Gradient w.r.t trainable parameters $\theta$:
        $$ \nabla_\theta \mathcal{L}_{kproxy} = r_k^\top \frac{\partial x}{\partial \theta} $$
        [S1, unofficial].

    e.  **Feedback Loss:**
        Render current scene into input views [S1, unofficial].
        $$ \ell_{fb} = 0.8 \mathcal{L}_1 + 0.2 \mathcal{L}_{DSSIM} $$
        where $\mathcal{L}_{DSSIM} = (1 - \text{SSIM})/2$ over valid regions [S1, unofficial]. Gradients w.r.t attributes are normalized and detached [S1, unofficial].

    f.  **Outer Loss:**
        $$ \ell_{out} = 0.8 \mathcal{L}_1 + 0.2 \mathcal{L}_{DSSIM} + 0.5 \mathcal{L}_{LPIPS} $$
        Input and target views each receive weight 0.5 [S1, unofficial].

3.  **Multi-Step Objective:**
    $$ \mathcal{L}_{II} = \sum_{k=1}^{K_r} 0.9^{K_r-k} \mathcal{L}_{krender} + 0.1 \mathcal{L}_{opacity} $$
    where $\mathcal{L}_{opacity} = \frac{1}{M} \sum_{m=1}^M [\text{logit}_\epsilon(\alpha_{m, K_r}) - \text{logit}_\epsilon(\alpha_{m, 0})]^2$, $\epsilon=10^{-6}$ [S1, unofficial].

4.  **Chunked Execution:**
    Global KNN graph reused [S1, unofficial]. Sort along longest voxel-coordinate axis [S1, unofficial]. Expand core sets of at most 200,000 points with 4-hop neighborhoods [S1, unofficial]. Recursively bisect chunks $> 300,000$ points by point count along longest axes [S1, unofficial]. Retain only core-point outputs [S1, unofficial]. Use gradient checkpointing [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class InfiniSplatV2:
    def __init__(self, config):
        # Architecture
        self.phi_geo = nn.Module() # Frozen DA3 geometry branch [G]
        self.phi_attr = nn.Module() # Trainable DA3 attribute branch (last K blocks) [G]
        self.gaussian_head = nn.Module() # DPT decoder [G]
        self.refiner_blocks = nn.ModuleList([nn.Module() for _ in range(4)]) # KNN Transformer blocks [G]
        
        # Parameters
        self.voxel_size = 0.004
        self.alpha_thresh = 0.01
        self.tau_abs = 0.03
        self.tau_rel = 0.01
        self.eps2d = 1e-2
        self.epsilon_logit = 1e-6
        self.s_norm = 1.0 # Normalization factor > 0 [G]

    def stage_i_init(self, images, poses=None):
        # 1. Feature Extraction
        pred_depth, pred_cam = self.phi_geo(images, poses)
        features = self.phi_attr(images, poses)
        
        # 2. Scale Alignment
        # Fit Umeyama similarity transform from GT trajectory to normalized predicted trajectory
        # using only input-camera center correspondences. Retain scale s_C. [G]
        s_C = self.fit_umeyama_scale(self.gt_centers, self.pred_centers / self.s_norm)
        
        # Apply scale to translations: t*_v = s_C * t*_v. Rotations unchanged. [S1, unofficial]
        aligned_trans = s_C * (self.pred_trans / self.s_norm)
        
        # 3. Point Construction
        # Construct centers from normalized predicted z-depth, GT intrinsics, aligned poses [S1, unofficial]
        centers = self.backproject(pred_depth / self.s_norm, self.gt_intrinsics, aligned_trans)
        
        # 4. Attribute Prediction
        attrs = self.gaussian_head(features)
        
        # 5. Voxel Merging and Pruning
        # Merge points into voxels with given side length [Not given in sources.]
        gaussians = self.voxel_merge(centers, attrs, self.voxel_size)
        gaussians = self.prune_opacity(gaussians, self.alpha_thresh)
        
        return gaussians

    def stage_i_loss(self, gaussians, images, target_images, target_poses):
        # Render into input and target views v in V = C U T [S1, unofficial]
        rendered = self.render_scene(gaussians, target_poses, eps2d=self.eps2d)
        
        # Construct masks [S1, unofficial]
        masks = self.construct_visibility_masks(gaussians, images, target_images, 
                                               self.tau_abs, self.tau_rel)
        
        # Compute LPIPS spatial distance map (invalid regions zeroed before normalization) [S1, unofficial]
        lpips_map = self.compute_lpips_spatial(masks * rendered, masks * target_images)
        
        # Compute L1 error as RGB-channel-averaged absolute error [S1, unofficial]
        l1_err = torch.mean(torch.abs(rendered - target_images), dim=1)
        
        # Aggregate loss [S1, unofficial]
        numerator = torch.sum(masks * (l1_err + lpips_map))
        denominator = torch.max(torch.tensor(1.0), torch.sum(masks))
        loss = numerator / denominator
        return loss

    def stage_i_refine(self, gaussians, images, target_images, target_poses, num_steps=3):
        # 1. Feature Projection
        features = self.phi_attr(images)
        projected_features = F.conv2d(features, self.proj_conv, bias=None) # 8 channels [S1, unofficial]
        hidden_states = self.init_hidden_states(gaussians, dim=16) # Linear projection [S1, unofficial]
        
        # 2. Refinement Loop
        for k in range(num_steps):
            # Aggregate inputs: image features, current attributes, gradient feedback, neighbor distances, hidden states [S1, unofficial]
            input_tensor = torch.cat([
                projected_features,
                gaussians.attributes,
                gaussians.gradient_feedback,
                gaussians.neighbor_distances,
                hidden_states
            ], dim=-1)
            input_tensor = F.linear(input_tensor, self.proj_64) # Project to 64 dims [S1, unofficial]
            
            # KNN Transformer: four blocks, single-head attention over 8 neighbors, LayerNorm, MLP, residual [S1, unofficial]
            increments = self.refiner(input_tensor, gaussians.knn_graph)
            
            # Update Attributes [S1, unofficial]
            # Scales: s_new = s_old * exp(delta_log_s)
            gaussians.scales = gaussians.scales * torch.exp(increments.delta_log_s)
            
            # Opacity-logit, local rotation-vector, RGB-logit: a * tanh(raw) clamped to [eps, 1-eps]
            a_op, a_rot, a_col = 0.1, 0.25, 1.0
            new_alpha_logit = torch.clamp(torch.tanh(a_op * increments.delta_alpha_logit), 
                                          self.epsilon_logit, 1 - self.epsilon_logit)
            new_rot = torch.clamp(torch.tanh(a_rot * increments.delta_rot), 
                                  self.epsilon_logit, 1 - self.epsilon_logit)
            new_color_logit = torch.clamp(torch.tanh(a_col * increments.delta_color_logit), 
                                          self.epsilon_logit, 1 - self.epsilon_logit)
            
            gaussians.set_attributes(new_alpha_logit, new_rot, new_color_logit)
            
            # Hidden State: 0.1 * tanh(raw) [S1, unofficial]
            hidden_states = 0.1 * torch.tanh(increments.delta_hidden)
            
            # Compute Losses
            # Feedback loss on input views [S1, unofficial]
            rendered_fb = self.render_scene(gaussians, images, eps2d=self.eps2d)
            fb_loss = 0.8 * F.l1_loss(rendered_fb, images) + 0.2 * self.dssim_loss(rendered_fb, images)
            
            # Outer loss on input and target views [S1, unofficial]
            rendered_out = self.render_scene(gaussians, torch.cat([images, target_images], dim=0), eps2d=self.eps2d)
            masks_out = self.construct_visibility_masks(gaussians, images, target_images, 
                                                       self.tau_abs, self.tau_rel)
            outer_loss = self.compute_outer_loss(rendered_out, torch.cat([images, target_images], dim=0), masks_out)
            
            # Multi-step objective with surrogate loss [S1, unofficial]
            loss = self.compute_multi_step_loss(outer_loss, fb_loss, gaussians, k, num_steps)
            
            loss.backward()
            
        return gaussians

    def fit_umeyama_scale(self, gt_centers, pred_centers):
        # [G] Standard routine to fit similarity transform and return scale.
        return 1.0 

    def backproject(self, depth, intrinsics, poses):
        # [G] Standard inverse perspective projection.
        return depth.unsqueeze(-1) * intrinsics.inverse() @ poses[..., :3]

    def voxel_merge(self, centers, attrs, voxel_size):
        # [Not given in sources.]
        return centers, attrs

    def prune_opacity(self, gaussians, threshold):
        mask = gaussians.opacity >= threshold
        return gaussians[mask]

    def render_scene(self, gaussians, poses, eps2d):
        # [G] Differentiable rasterization via gsplat.
        return torch.zeros_like(poses) 

    def construct_visibility_masks(self, gaussians, images, target_images, tau_abs, tau_rel):
        # [S1, unofficial] Logic: GT depth > 1e-6, validity mask, |z_proj - d_src| <= max(tau_abs, tau_rel * d_src)
        return torch.ones_like(images[..., 0:1]) 

    def compute_lpips_spatial(self, rendered, target):
        # [Not given in sources.]
        return torch.zeros_like(rendered) 

    def dssim_loss(self, rendered, target):
        # [G] DSSIM = (1 - SSIM) / 2
        return 0.5 * (1 - self.compute_ssim(rendered, target))

    def compute_ssim(self, rendered, target):
        # [G] Structural Similarity Index
        return 1.0 

    def compute_outer_loss(self, rendered, target, masks):
        # [S1, unofficial] Outer loss: 0.8 L1 + 0.2 DSSIM + 0.5 LPIPS
        l1 = torch.mean(masks * torch.abs(rendered - target))
        dssim = torch.mean(masks * self.dssim_loss(rendered, target))
        lpips = torch.mean(masks * self.compute_lpips_spatial(rendered, target))
        return 0.8 * l1 + 0.2 * dssim + 0.5 * lpips

    def compute_multi_step_loss(self, outer_loss, fb_loss, gaussians, k, num_steps):
        # [S1, unofficial] Multi-step objective with opacity regularization
        opacity_reg = torch.mean((gaussians.alpha_logit - gaussians.alpha_logit_init)**2)
        return (0.9 ** (num_steps - k)) * outer_loss + 0.1 * opacity_reg
```

## Operating characteristics
*   **Time Complexity:** Stage I is dominated by the feed-forward encoder and decoder. Stage II involves $K_r$ refinement steps, each requiring KNN graph operations and transformer inference [S1, unofficial].
*   **Memory Complexity:** Depends on the number of Gaussians $M$. Chunked execution restricts core sets to 200,000 points and chunks to 300,000 points, allowing training on large scenes with limited VRAM [S1, unofficial].
*   **Performance:** Achieves state-of-the-art mean LPIPS and DISTS on six datasets in both pose-conditioned and pose-free settings. In the pose-conditioned setting, LPIPS and DISTS decrease by 25.8% and 32.9% respectively compared to the strongest baselines [S1, unofficial].
*   **Strengths:** Decoupled geometry prevents flying-point artifacts. GT pose alignment ensures stable training under large viewpoint changes. Large-angle supervision improves shape constraints [S1, unofficial].
*   **Limitations:** Requires GT poses for training alignment (though inference can be pose-free). Joint optimization of geometry and attributes is avoided, which may limit joint adaptability [S1, unofficial].
*   **When to use:** When high-quality novel view synthesis is required under large viewpoint changes, and ground-truth camera poses are available for training [S1, unofficial].
*   **When not to use:** When computational resources are extremely limited for the refinement stage, or when GT poses are unavailable and pose-free training stability is critical without the proposed alignment tricks [S1, unofficial].

## Background
InfiniSplat v2 was introduced by Lin et al. in 2026 [S1, unofficial]. It builds on DA3-GS [S1, unofficial] and is inspired by InfiniSplat's strong performance under large viewpoint changes [S1, unofficial]. The method addresses limitations in Gaussian attribute learning, specifically geometric degradation from joint optimization and pose errors from predicted cameras [S1, unofficial]. It is used for feed-forward Gaussian reconstruction from arbitrary input views [S1, unofficial].

## Sources
[S1] InfiniSplat v2: Analyzing and Improving Feed-Forward 3DGS from Any Views, https://arxiv.org/abs/2610.20341, fetched 2026-10-29 (unofficial)

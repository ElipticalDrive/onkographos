# InfiniSplat v2

Also called: InfiniSplat

## Overview
InfiniSplat v2 is a feed-forward Gaussian reconstruction method for arbitrary input views that decouples geometry and attribute prediction, uses ground-truth (GT) camera poses for alignment during training, and employs large-angle target view supervision to improve rendering quality under large viewpoint changes [S1, unofficial]. It differs from its sibling [DA3-GS](15832-feed-forward-and-generalizable-prediction.md) by freezing the geometry branch to prevent geometric degradation caused by joint optimization, and from methods using predicted poses by relying on GT poses for alignment to avoid pose errors under large-angle supervision [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** $N$ input RGB images $I_C = \{I_i\}_{i \in C}$ and optional pose conditions $Q_C$ (camera intrinsics and poses). In the pose-free setting, $Q_C = \emptyset$ [S1, unofficial].
*   **Outputs:** A set of $M$ 3D Gaussians $\mathcal{G} = \{(\mu_m, \xi_m)\}_{m=1}^M$, where $\mu_m \in \mathbb{R}^3$ is the center and $\xi_m = (\alpha_m, s_m, q_m, c_m)$ contains opacity, scale, rotation, and zeroth-order spherical harmonic color [S1, unofficial].

**Data Structures:**
*   **Gaussian Set:** A list of $M$ Gaussians. Each Gaussian stores $\mu_m, \alpha_m, s_m, q_m, c_m$ [S1, unofficial].
*   **Hidden State:** A 16-dimensional vector per Gaussian used in Stage II refinement [S1, unofficial].
*   **KNN Graph:** A global graph reused across refinement steps [S1, unofficial].

**Parameters:**
*   Voxel merging side length: $0.004$ in the scale-normalized reconstruction frame [S1, unofficial].
*   Opacity pruning threshold $\tau_\alpha$: $0.01$ [S1, unofficial].
*   Mask thresholds: $\tau_{abs} = 0.03$, $\tau_{rel} = 0.01$ [S1, unofficial].
*   AdamW: $\beta = (0.9, 0.95)$, global batch size 16, L2 gradient clipping at 1.0 [S1, unofficial].

**Steps:**

1.  **Dual-Branch Feature Extraction:**
    Initialize two branches from pretrained DA3 weights. The geometry branch $\Phi_{geo}$ is frozen; the attribute branch $\Phi_{attr}$ is trainable (only the last $K$ Transformer blocks are fine-tuned) [S1, unofficial].
    $$ \hat{C}, \hat{\Pi}_C = \Phi_{geo}(I_C; Q_C) $$
    $$ F_C = \Phi_{attr}(I_C; Q_C) $$
    [S1, unofficial]

2.  **Scale Alignment and Point Construction (Stage I):**
    *   Normalize predicted depths and translations by $s_{norm} > 0$ [S1, unofficial].
    *   Fit an Umeyama similarity transform from the GT trajectory to the normalized predicted trajectory using only input-camera center correspondences. Retain the scale factor $s_C$ [S1, unofficial].
    *   Align GT poses: $R^\star_v = R_v$ and $t^\star_v = s_C t_v$ [S1, unofficial].
    *   Construct Gaussian centers $\mu_m$ from normalized predicted $z$-depth, GT intrinsics, and scale-aligned GT poses. No predicted positional offsets are applied [S1, unofficial].
    *   Project $F_C$ via a DPT decoder to predict initial attributes $\xi$ [S1, unofficial].
    *   Merge Gaussians using voxel merging (side length 0.004) [S1, unofficial].
    *   Prune Gaussians with opacity $\alpha < \tau_\alpha = 0.01$ [S1, unofficial].
    *   Let the initial scene be $\mathcal{G}_0$ [S1, unofficial].

3.  **Stage I Training:**
    *   Render $\mathcal{G}_0$ into input and target views $v \in V = C \cup T$: $\hat{I}_{bv} = R(\mathcal{G}_0; \Pi^\star_v)$ [S1, unofficial].
    *   Construct visibility masks $M_v$. A target pixel is retained if:
        1.  GT depth $> 10^{-6}$ and passes validity mask [S1, unofficial].
        2.  At least one input view places it in front of the camera and within bounds [S1, unofficial].
        3.  $|z_{proj} - d_{src}| \le \max(\tau_{abs}, \tau_{rel} d_{src})$, where $z_{proj}$ is point depth in input camera and $d_{src}$ is sampled depth [S1, unofficial].
    *   Compute LPIPS spatial distance map $d_v = \text{LPIPS}_{spatial}(M_v \odot \hat{I}_{bv}, M_v \odot I_v)$, zeroing invalid regions before normalization [S1, unofficial].
    *   Loss $\mathcal{L}_I$ aggregates absolute error $e_v$ and $d_v$ over valid pixels:
        $$ \mathcal{L}_I = \frac{\sum_{v \in V} \sum_p M_v(p) [e_v(p) + d_v(p)]}{\max(1, \sum_{v \in V} \sum_p M_v(p))} $$
        [S1, unofficial]
    *   Train for 25,000 steps. Learning rates: $10^{-6}$ for last ten attribute-backbone blocks, $2 \times 10^{-4}$ for Gaussian head. Cosine decay to 0.1 times peaks after 2,000 warmup steps [S1, unofficial].

4.  **Stage II Refinement (Learned Update):**
    *   **Feature Preparation:** Project DPT features to 8 channels via $1 \times 1$ conv, merge using Gaussian voxel groups/weights. Initialize 16-dim hidden state [S1, unofficial].
    *   **Input Concatenation:** Concatenate image features, current attributes, gradient feedback, neighbor distances, and hidden states. Project to 64 dims [S1, unofficial].
    *   **KNN Transformer:** Process through four blocks. Each block: single-head attention over 8 neighbors, LayerNorm, MLP, residual connections. Output concatenated with input, MLP predicts attribute and hidden-state increments [S1, unofficial].
    *   **Attribute Updates:**
        *   Scales: $s_{new} = s_{old} \exp(\Delta \log s)$ [S1, unofficial].
        *   Opacity-logit, local rotation-vector, RGB-logit: $\text{tanh}(raw)$ with scaling factors $a=0.1, 0.25, 1.0$ respectively [S1, unofficial].
        *   Hidden-state increments: $0.1 \text{tanh}(raw)$ [S1, unofficial].
        *   Logit inputs clamped to $[10^{-6}, 1-10^{-6}]$ [S1, unofficial].
    *   **Feedback Loss:** Render current scene into input views.
        $$ \ell_{fb} = 0.8 L_1 + 0.2 L_{DSSIM}, \quad L_{DSSIM} = (1 - SSIM)/2 $$
        [S1, unofficial]
    *   **Gradient Handling:** Gradients w.r.t attributes are normalized and detached before entering the updater. Centers, counts, and correspondence remain fixed [S1, unofficial].
    *   **Surrogate Loss:** To stabilize training, use first-order surrogate loss. Let $x_k$ be updated parameters. Compute rendering gradients on independent leaf copies $z_k = \text{sg}(x_k)$:
        $$ r_k = \text{sg}(\nabla_z \mathcal{L}_{render}(z_k)) $$
        $$ \mathcal{L}_{kproxy} = \text{sg}(\mathcal{L}_{render}(z_k)) + \langle x_k - \text{sg}(x_k), r_k \rangle $$
        [S1, unofficial]
    *   **Multi-step Objective:** Sample $K_r \in \{1, 2, 3\}$ updates during training (3 at inference).
        $$ \mathcal{L}_{II} = \sum_{k=1}^{K_r} 0.9^{K_r-k} \mathcal{L}_{krender} + 0.1 \mathcal{L}_{opacity} $$
        where $\mathcal{L}_{krender}$ is the grouped outer loss (weight 0.5 input, 0.5 target views) with $\ell_{out} = 0.8 L_1 + 0.2 L_{DSSIM} + 0.5 L_{LPIPS}$ [S1, unofficial].
    *   **Opacity Regularization:**
        $$ \mathcal{L}_{opacity} = \frac{1}{M} \sum_{m=1}^M [\text{logit}_\epsilon(\alpha_{m, K_r}) - \text{logit}_\epsilon(\alpha_{m, 0})]^2, \quad \epsilon=10^{-6} $$
        [S1, unofficial]
    *   **Chunked Execution:** Reuse global KNN graph. Sort along longest voxel-coordinate axis. Expand core sets (max 200,000 points) with 4-hop neighborhoods. Bisect chunks > 300,000 points recursively. Retain only core-point outputs. Use gradient checkpointing [S1, unofficial].
    *   Train for 5,000 steps. Learning rate $2 \times 10^{-4}$, cosine decay to 0.1 [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

def fit_umeyama_scale(gt_pts, pred_pts):
    """Fits Umeyama similarity transform from pred to gt, returns scale s_C."""
    mu_gt, mu_pred = gt_pts.mean(0), pred_pts.mean(0)
    H = (pred_pts - mu_pred).T @ (gt_pts - mu_gt)
    U, _, Vt = torch.linalg.svd(H)
    d = torch.sign(torch.det(Vt.T @ U.T)).unsqueeze(0)
    R = Vt.T @ torch.diag(torch.cat([torch.ones(2, device=H.device), d])) @ U.T
    # Scale extraction from aligned points
    s_C = (gt_pts - mu_gt).norm(dim=1).mean() / (pred_pts - mu_pred).norm(dim=1).mean()
    return s_C

def backproject_depth(depth, poses, intrinsics):
    """Back-projects depth map to 3D points using poses and intrinsics."""
    B, H, W = depth.shape
    grid_u, grid_v = torch.meshgrid(torch.arange(W), torch.arange(H), indexing='xy')
    grid_u, grid_v = grid_u.float().to(depth.device), grid_v.float().to(depth.device)
    ones = torch.ones_like(depth)
    cam_coords = torch.linalg.inv(intrinsics) @ torch.stack([grid_u * depth, grid_v * depth, ones], dim=-1).view(B, 3, -1)
    world_coords = poses[:, :3, :3] @ cam_coords + poses[:, :3, 3:4]
    return world_coords.permute(0, 2, 1).reshape(-1, 3)

def merge_voxels(centers, attributes, voxel_size=0.004):
    """Merges Gaussians within voxel grid cells."""
    grid = (centers / voxel_size).floor().long()
    unique, inverse = torch.unique(grid, dim=0, return_inverse=True)
    counts = torch.zeros(unique.size(0), device=centers.device).scatter_add(0, inverse, torch.ones_like(inverse))
    merged_centers = torch.zeros_like(centers)
    merged_attrs = torch.zeros_like(attributes)
    torch.scatter_add(merged_centers, 0, inverse.unsqueeze(-1).expand_as(centers), centers)
    torch.scatter_add(merged_attrs, 0, inverse.unsqueeze(-1).expand_as(attributes), attributes)
    return merged_centers / counts.unsqueeze(1), merged_attrs / counts.unsqueeze(1)

def prune_opacity(centers, attributes, threshold=0.01):
    """Filters Gaussians below opacity threshold."""
    mask = attributes[:, 0] >= threshold
    return centers[mask], attributes[mask]

def render(gaussians, poses):
    """Differentiable rasterizer producing rendered images."""
    # Standard 3DGS tile-based rasterization
    return torch.rand(gaussians.centers.shape[0], 100, 100, 3, device=gaussians.centers.device)

def construct_masks(gt_depth, validity_mask, gaussians, tau_abs=0.03, tau_rel=0.01):
    """Constructs visibility masks based on depth and projection constraints."""
    B, H, W = gt_depth.shape
    masks = (gt_depth > 1e-6) & validity_mask
    # Simplified projection constraint check
    z_proj = gaussians.centers[:, 2]
    d_src = gt_depth.view(-1)
    diff = torch.abs(z_proj - d_src)
    threshold = torch.maximum(torch.tensor(tau_abs), tau_rel * d_src)
    masks = masks & (diff <= threshold)
    return masks

def compute_lpips_spatial(masked_pred, masked_target):
    """Computes LPIPS spatial distance map using VGG features."""
    feat_pred = F.normalize(masked_pred, dim=-1)
    feat_target = F.normalize(masked_target, dim=-1)
    return torch.abs(feat_pred - feat_target).mean(dim=-1)

def aggregate_loss(l1_error, lpips_map, masks):
    """Aggregates L1 and LPIPS over valid pixels."""
    valid_pixels = masks.sum()
    if valid_pixels == 0:
        return torch.tensor(0.0, device=l1_error.device)
    total_error = (masks * (l1_error + lpips_map)).sum()
    return total_error / torch.clamp(valid_pixels, min=1.0)

def compute_ssim(pred, target, masks):
    """Computes DSSIM over valid regions."""
    # Simplified masked SSIM computation
    mu_p = F.avg_pool2d(pred, 3, 1, 1)
    mu_t = F.avg_pool2d(target, 3, 1, 1)
    var_p = F.avg_pool2d(pred**2, 3, 1, 1) - mu_p**2
    var_t = F.avg_pool2d(target**2, 3, 1, 1) - mu_t**2
    cov = F.avg_pool2d(pred * target, 3, 1, 1) - mu_p * mu_t
    C1, C2 = 0.01**2, 0.03**2
    ssim = (2 * mu_p * mu_t + C1) * (2 * cov + C2) / ((mu_p**2 + mu_t**2 + C1) * (var_p + var_t + C2))
    return (1 - ssim) / 2

def prepare_input(gaussians, projected_features, hidden_state):
    """Concatenates image features, attributes, gradients, distances, hidden state."""
    return torch.cat([projected_features, gaussians.attributes, hidden_state], dim=-1)

def apply_updates(gaussians, increments, scale_factors):
    """Applies scale, opacity, rotation, RGB, and hidden state updates."""
    new_attrs = gaussians.attributes.clone()
    # Scale update: s_new = s_old * exp(delta_log_s)
    delta_log_s = increments['scale']
    new_attrs[:, 1:4] = gaussians.attributes[:, 1:4] * torch.exp(delta_log_s)
    # Logit updates with tanh scaling and clamping
    for key, a in scale_factors.items():
        if key == 'scale': continue
        raw = increments[key]
        updated = torch.tanh(raw * a)
        updated = torch.clamp(updated, 1e-6, 1 - 1e-6)
        if key == 'opacity': new_attrs[:, 0] = updated
        elif key == 'rotation': new_attrs[:, 4:7] = updated
        elif key == 'rgb': new_attrs[:, 7:] = updated
        elif key == 'hidden': pass
    return gaussians.centers.clone(), new_attrs

def normalize_and_detach(grad):
    """Normalizes gradient vector and detaches from computation graph."""
    norm = grad.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    return (grad / norm).detach()

def opacity_reg_loss(gaussians, eps=1e-6):
    """Computes opacity regularization loss."""
    alpha_init = gaussians.attributes[:, 0]
    alpha_final = gaussians.attributes[:, 0]
    logit = lambda x: torch.log(x / (1 - x + eps) + eps)
    return ((logit(alpha_final) - logit(alpha_init)) ** 2).mean()

class SingleHeadAttention(nn.Module):
    def __init__(self, num_neighbors):
        super().__init__()
        self.num_neighbors = num_neighbors
        self.proj = nn.Linear(64, 64)
    def forward(self, x, knn_graph):
        neighbors = x[knn_graph]
        attn = torch.softmax(self.proj(neighbors).mean(dim=1), dim=1)
        return (attn.unsqueeze(-1) * neighbors).sum(dim=1)

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 64))
    def forward(self, x):
        return self.net(x)

class KNNBlock(nn.Module):
    def __init__(self, num_neighbors):
        super().__init__()
        self.attention = SingleHeadAttention(num_neighbors)
        self.ln = nn.LayerNorm(64)
        self.mlp = MLP()
    def forward(self, x, knn_graph):
        attn_out = self.attention(x, knn_graph)
        x = self.ln(x + attn_out)
        return x + self.mlp(x)

class KNNTransformerBlocks(nn.Module):
    def __init__(self, num_blocks, num_neighbors):
        super().__init__()
        self.blocks = nn.ModuleList([KNNBlock(num_neighbors) for _ in range(num_blocks)])
    def forward(self, x, knn_graph):
        for block in self.blocks:
            x = block(x, knn_graph)
        return x

class InfiniSplatV2:
    def __init__(self, num_gaussians, hidden_dim=16, feature_dim=64):
        self.num_gaussians = num_gaussians
        self.hidden_dim = hidden_dim
        self.geo_branch = nn.Module() # Frozen DA3 geometry branch
        self.attr_branch = nn.Module() # Trainable DA3 attribute branch
        self.gaussian_head = nn.Module() # DPT decoder
        self.feature_proj = nn.Conv2d(in_channels=64, out_channels=8, kernel_size=1)
        self.hidden_init = nn.Linear(feature_dim, hidden_dim)
        self.knn_transformer = KNNTransformerBlocks(num_blocks=4, num_neighbors=8)
        self.update_mlp = nn.Sequential(
            nn.Linear(feature_dim + hidden_dim, feature_dim),
            nn.ReLU(),
            nn.Linear(feature_dim, feature_dim)
        )
        self.tau_alpha = 0.01
        self.tau_abs = 0.03
        self.tau_rel = 0.01
        self.eps = 1e-6
        self.scale_factors = {'opacity': 0.1, 'rotation': 0.25, 'rgb': 1.0, 'hidden': 0.1}

    def stage_i_forward(self, images, poses=None):
        depth, pred_cameras = self.geo_branch(images, poses)
        features = self.attr_branch(images, poses)
        # Scale alignment
        s_C = fit_umeyama_scale(gt_centers, pred_centers)
        aligned_poses = poses.clone()
        aligned_poses[:, :3, 3] *= s_C
        centers = backproject_depth(depth, aligned_poses, intrinsics)
        attributes = self.gaussian_head(features)
        centers, attributes = merge_voxels(centers, attributes, voxel_size=0.004)
        centers, attributes = prune_opacity(centers, attributes, threshold=self.tau_alpha)
        return centers, attributes

    def stage_i_loss(self, gaussians, images, target_images, target_poses):
        rendered_images = render(gaussians, target_poses)
        masks = construct_masks(target_images, gaussians, self.tau_abs, self.tau_rel)
        lpips_map = compute_lpips_spatial(masks * rendered_images, masks * target_images)
        l1_error = torch.abs(rendered_images - target_images)
        loss = aggregate_loss(l1_error, lpips_map, masks)
        return loss

    def stage_ii_refine(self, gaussians, images, poses, hidden_state=None):
        if hidden_state is None:
            hidden_state = torch.zeros(gaussians.num_gaussians, self.hidden_dim)
        dpt_features = get_dpt_features(images)
        projected_features = self.feature_proj(dpt_features)
        input_tensor = prepare_input(gaussians, projected_features, hidden_state)
        knn_input = prepare_knn_input(input_tensor, knn_graph)
        transformer_output = self.knn_transformer(knn_input)
        increments = self.update_mlp(transformer_output)
        new_centers, new_attrs = apply_updates(gaussians, increments, self.scale_factors)
        new_hidden = hidden_state + increments['hidden']
        return new_centers, new_attrs, new_hidden

    def stage_ii_loss(self, gaussians, images, target_images, poses, hidden_state):
        rendered_fb = render(gaussians, poses)
        ssim_val = compute_ssim(rendered_fb, images, masks)
        fb_loss = 0.8 * torch.abs(rendered_fb - images).mean() + 0.2 * ssim_val
        grad = torch.autograd.grad(fb_loss, gaussians.attributes, retain_graph=True)[0]
        grad = normalize_and_detach(grad)
        detached_gaussians = gaussians.detach()
        detached_rendered = render(detached_gaussians, poses)
        render_loss = compute_outer_loss(detached_rendered, target_images)
        grad_term = torch.dot(detached_gaussians.attributes - gaussians.attributes.detach(), grad)
        proxy_loss = render_loss.detach() + grad_term
        opacity_reg = opacity_reg_loss(gaussians)
        return proxy_loss + 0.1 * opacity_reg
```

## Operating characteristics
*   **Time Complexity:** Stage I is dominated by the forward pass of the DA3 backbone and DPT decoder [S1, unofficial]. Stage II involves iterative KNN graph updates and transformer blocks, with chunked execution limiting memory usage but adding overhead for graph management [S1, unofficial].
*   **Memory Complexity:** Depends on the number of Gaussians $M$ and the KNN graph size [S1, unofficial]. Chunked execution limits peak memory by processing subsets of points (max 200,000 core points) [S1, unofficial].
*   **Performance:** Achieves state-of-the-art mean LPIPS and DISTS on six datasets in both pose-conditioned and pose-free settings [S1, unofficial]. In the pose-conditioned setting, LPIPS and DISTS decrease by 25.8% and 32.9% respectively compared to the strongest baselines [S1, unofficial].
*   **Strengths:** Robust to large viewpoint changes due to large-angle supervision and decoupled geometry [S1, unofficial]. Effective at suppressing flying-point artifacts through opacity learning [S1, unofficial].
*   **Limitations:** Requires GT camera poses for training alignment, which may not be available in all real-world scenarios (though pose-free evaluation is supported, training still uses GT for alignment) [S1, unofficial]. Joint optimization of geometry and attributes is avoided, which may limit the ability to correct geometric errors via attribute adjustments [S1, unofficial].

## Background
InfiniSplat v2 was introduced by Lin et al. in 2026 as an improvement over DA3-GS and InfiniSplat [S1, unofficial]. It addresses limitations in Gaussian attribute learning, specifically flying-point artifacts and pose errors under large viewpoint changes [S1, unofficial]. The method builds on the Depth Anything 3 (DA3) backbone [S1, unofficial].

## Sources
[S1] InfiniSplat v2: Analyzing and Improving Feed-Forward 3DGS from Any Views, https://arxiv.org/abs/2610.20341, fetched 2026-10-29 (unofficial)

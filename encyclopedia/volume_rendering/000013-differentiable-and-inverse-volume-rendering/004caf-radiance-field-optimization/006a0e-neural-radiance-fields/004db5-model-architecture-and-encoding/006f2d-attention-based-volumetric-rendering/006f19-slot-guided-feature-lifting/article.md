# Slot-guided Feature Lifting

Also called: SlotLifter

## Overview
Slot-guided Feature Lifting is a method for learning object-centric radiance fields that encodes scene representations from source views using Slot-Attention, lifts 2D features to 3D to capture fine-grained details, and uses a point-slot mapping to decode 3D representations for rendering color and segmentation masks [S1]. It differs from sibling methods like uORF, uOCF, and sVORF by computing only a single radiance field rather than $K$ fields (one per slot), which significantly reduces training time and memory overhead [S1].

## How it works
**Inputs:** A set of $L$ source views $\{I_l\}_{l=1}^L$ [S1].
**Outputs:** Rendered color images $\hat{C}(r)$ and segmentation masks for a target view [S1].

**Data Structures:**
*   $F^{2D}_l \in \mathbb{R}^{H \times W \times D_f}$: 2D feature maps extracted from source view $l$ [S1].
*   $S \in \mathbb{R}^{(K+1) \times D_s}$: Object-centric scene features (slots), where $K$ is the number of objects and the $(K+1)$-th slot is an empty background slot [S1].
*   $P \in \mathbb{R}^{N \times 3}$: 3D points sampled along rays in the target view [S1].
*   $E_p \in \mathbb{R}^{N \times D_p}$: Positional embeddings for 3D points [S1].
*   $F_{lift} \in \mathbb{R}^{N \times L \times D_f}$: Lifted feature field containing 2D features projected from all source views [S1].
*   $F_p \in \mathbb{R}^{N \times D_p}$: Final 3D point features [S1].
*   $A_p \in \mathbb{R}^{N \times (K+1)}$: Attention weights used for density estimation [S1].
*   $W_p \in \mathbb{R}^{N \times (K+1)}$: Point-slot mapping weights [S1].

**Steps:**

1.  **Extract 2D Features:** Extract feature maps $F^{2D}_l$ from each source view $I_l$ using a shared encoder network [S1].
2.  **Slot-Attention Encoding:** Obtain object-centric scene features $S = \{s_1, \dots, s_K\}$ from the 2D features $\{F^{2D}_l\}$ using Slot-Attention [S1]. The slots are initialized with learnable parameters rather than random sampling to improve optimization [S1].
3.  **Ray Sampling:** For a target view, sample $N$ points $P = \{p_1, \dots, p_N\}$ along each ray $r$ [S1].
4.  **Feature Lifting:** Project each 3D point $p$ onto the image coordinates $\pi(p)$ of each source view to retrieve corresponding 2D features [S1]. Construct the lifted feature field $F_{lift}$:
    $$
    F_{lift}(p) = \left[ F^{2D}_1[\pi(p)], \dots, F^{2D}_L[\pi(p)] \right]
    $$
    where $F^{2D}_l[\pi(p)]$ denotes the feature vector at pixel coordinates $\pi(p)$ in view $l$ [S1].
5.  **Feature Fusion:** Pool the multi-view lifted features to obtain 3D point features $F_p$ [S1]. For multi-view input:
    $$
    F_p = \text{MLP}\left( \left[ \text{Mean}(F_{lift}), \text{Var}(F_{lift}) \right] \right) + E_p
    $$
    For single-view input ($L=1$), ignore the variance term:
    $$
    F_p = \text{MLP}(F_{lift}) + E_p
    $$
    Here, $E_p$ preserves spatial information [S1].
6.  **Random Masking (Training Only):** To prevent degenerate reliance on lifted features, randomly mask $F_p$ using only $E_p$ [S1]. The masking ratio follows a cosine annealing schedule from 0.99 to 0 over 30,000 steps [S1].
7.  **Point-Slot Mapping:** Calculate point-slot mapping weights $W_p$ using a cross-attention-based allocation transformer between $F_p$ and $S$ [S1].
8.  **Density Estimation:** Compute attention weights $A_p$ for density prediction:
    $$
    A_p = q(F_p) \cdot k(S_1)^T
    $$
    where $S_1$ refers to the $K$ object slots (ignoring the empty slot) [S1]. Estimate density $\sigma_i$ for the $i$-th point:
    $$
    \sigma_i = \sum_{j=1}^{K+1} W_p^{i,j} \odot \text{ReLU}(A_p^{i,j})
    $$
    where $\odot$ is the Hadamard product, and the sum includes the empty slot (index $K+1$) [S1].
9.  **Color Prediction:** Pass $F_p$ through an MLP to predict color $c_i$ [S1].
10. **Volume Rendering:** Render the final color $\hat{C}(r)$ using standard volume rendering:
    $$
    \hat{C}(r) = \sum_{i=1}^{N} T_i [1 - \exp(-\sigma_i \delta_i)] c_i
    $$
    where $T_i = \exp(-\sum_{j=1}^{i-1} \sigma_j \delta_j)$ and $\delta_i$ is the distance between adjacent volumes [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

def bilinear_interpolate(features, coords):
    """Bilinear interpolation. features: [B, C, H, W], coords: [B, N, 2] in [-1, 1]."""
    B, C, H, W = features.shape
    N = coords.shape[1]
    coords_x = coords[:, :, 0].unsqueeze(-1)
    coords_y = coords[:, :, 1].unsqueeze(-1)

    x0 = torch.clamp(torch.floor(coords_x).long(), 0, W - 1)
    x1 = torch.clamp(x0 + 1, 0, W - 1)
    y0 = torch.clamp(torch.floor(coords_y).long(), 0, H - 1)
    y1 = torch.clamp(y0 + 1, 0, H - 1)

    wa = coords_x - x0.float()
    wb = 1.0 - wa
    wc = coords_y - y0.float()
    wd = 1.0 - wc

    I = features.permute(0, 2, 3, 1)
    val00 = I[:, y0, x0, :]
    val01 = I[:, y0, x1, :]
    val10 = I[:, y1, x0, :]
    val11 = I[:, y1, x1, :]

    return wa * wc * val00 + wa * wd * val01 + wb * wc * val10 + wb * wd * val11

def perspective_project(points_3d, K, Rt):
    """Standard perspective projection [G]. points_3d: [B, N, 3], K: [B, 3, 3], Rt: [B, 3, 4]."""
    B, N, _ = points_3d.shape
    points_hom = torch.cat([points_3d, torch.ones(B, N, 1, device=points_3d.device)], dim=-1)
    points_cam = torch.bmm(Rt, points_hom.transpose(1, 2)).transpose(1, 2)
    points_proj = torch.bmm(K, points_cam.transpose(1, 2)).transpose(1, 2)
    uv = points_proj[:, :, :2] / (points_proj[:, :, 2:] + 1e-6)
    return uv * 2.0 - 1.0

class SlotGuidedFeatureLifting(nn.Module):
    def __init__(self, num_slots, feature_dim, hidden_dim):
        super().__init__()
        self.K = num_slots
        self.D_f = feature_dim
        self.D_p = hidden_dim

        self.encoder = nn.Conv2d(3, feature_dim, kernel_size=3, padding=1) [G]
        self.fusion_mlp = nn.Sequential(
            nn.Linear(2 * feature_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.color_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 3)
        )
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)

        self.slots = nn.Parameter(torch.randn(self.K + 1, hidden_dim))
        self.max_mask_ratio = 0.99
        self.mask_steps = 30000
        self.current_step = 0

    def slot_attention(self, features, slots):
        """Standard Slot-Attention update [G]. features: [B, M, D], slots: [B, K+1, D]."""
        attn = torch.matmul(slots, features.transpose(-2, -1)) / (features.shape[-1] ** 0.5)
        attn = F.softmax(attn, dim=-1)
        attended = torch.matmul(attn, features)
        return slots + attended

    def volume_render(self, sigma, c, delta):
        alpha = 1.0 - torch.exp(-sigma * delta)
        T = torch.cumprod(torch.cat([torch.ones_like(alpha[:, :1]), 1.0 - alpha + 1e-10], dim=1), dim=1)[:, :-1]
        weights = alpha * T
        return torch.sum(weights.unsqueeze(-1) * c, dim=1)

    def forward(self, views, points_3d, K_mat, Rt_mat, is_single_view=False):
        B, L, H, W, _ = views.shape
        N = points_3d.shape[1]

        F_2D = F.relu(self.encoder(views.permute(0, 1, 4, 2, 3).reshape(-1, 3, H, W)))
        F_2D = F_2D.reshape(B, L, -1, H, W).permute(0, 1, 3, 4, 2)

        f_flat = F_2D.reshape(B, L * H * W, self.D_f)
        S = self.slot_attention(f_flat, self.slots.unsqueeze(0).expand(B, -1, -1))

        coords = perspective_project(points_3d, K_mat, Rt_mat)
        F_lift = torch.stack([bilinear_interpolate(F_2D[:, l], coords) for l in range(L)], dim=2)

        mean_feat = F_lift.mean(dim=2)
        var_feat = F_lift.var(dim=2) if not is_single_view else torch.zeros_like(mean_feat)
        F_p = self.fusion_mlp(torch.cat([mean_feat, var_feat], dim=-1))
        E_p = torch.cat([points_3d.sin(), points_3d.cos()], dim=-1)
        F_p = F_p + E_p

        progress = min(self.current_step / self.mask_steps, 1.0)
        mask_ratio = self.max_mask_ratio * 0.5 * (1 + torch.cos(torch.tensor(progress * torch.pi)))
        if self.training and mask_ratio > 0:
            mask = torch.rand(F_p.shape, device=F_p.device) < mask_ratio
            F_p = torch.where(mask.unsqueeze(-1), E_p, F_p)

        q_fp = self.q_proj(F_p)
        k_s = self.k_proj(S)
        A_p = torch.bmm(q_fp, k_s.transpose(1, 2))
        W_p = F.softmax(A_p, dim=-1)
        sigma = torch.sum(W_p * F.relu(A_p), dim=-1)

        c = self.color_mlp(F_p)
        delta = torch.ones(B, N, device=points_3d.device) * 0.1
        return self.volume_render(sigma, c, delta)

    def step(self):
        self.current_step += 1
```

**Parameters:**
*   **Optimizer:** Lion [S1].
*   **Learning Rate:** $5 \times 10^{-5}$ [S1].
*   **Iterations:** 250,000 [S1].
*   **Batch Size:** 4 [S1].
*   **Sampled Rays:** 1,024 rays per scene [S1].
*   **Masking Schedule:** Cosine annealing from 0.99 to 0 over 30,000 steps [S1].

**Edge Cases and Pitfalls:**
*   **Single-View Input:** When $L=1$, the variance term in feature fusion is ignored [S1].
*   **Empty Slot:** The density calculation includes an "empty slot" (index $K+1$) to account for background or unassigned points [S1].
*   **Degenerate Reliance:** Without random masking, the model may rely too heavily on lifted features, ignoring slots [S1].

## Operating characteristics
*   **Time Complexity:** Training time is approximately 30 hours on a single Nvidia RTX 3090 GPU for the Room-Diverse dataset, which is 5x faster than uORF (6 days) [S1].
*   **Memory Complexity:** Uses a single radiance field, whereas uORF, uOCF, and sVORF compute $K$ fields (one per slot), leading to lower memory usage [S1].
*   **Strengths:** Faster convergence due to feature lifting providing detailed information; efficient rendering with fewer sampled rays (1,024 or even 256) due to no auxiliary losses on fully rendered images [S1].
*   **Limitations:** Requires Slot-Attention, which may be sensitive to initialization (mitigated by learnable slot initialization) [S1].

## Background
SlotLifter was introduced to improve object-centric radiance field learning by combining Slot-Attention with feature lifting [S1]. It addresses the limitations of NeRF, which lacks generalization and requires per-scene optimization [S1]. It was evaluated on synthetic (CLEVR-567, Room-Chair, Room-Diverse, Room-Texture) and real-world (Kitchen-Shiny, Kitchen-Matte) datasets [S1].

## Sources
[S1] SlotLifter: Slot-Guided Feature Lifting for Learning Object-Centric Radiance Fields, https://doi.org/10.1007/978-3-031-72673-6_15, fetched 2026-10-29

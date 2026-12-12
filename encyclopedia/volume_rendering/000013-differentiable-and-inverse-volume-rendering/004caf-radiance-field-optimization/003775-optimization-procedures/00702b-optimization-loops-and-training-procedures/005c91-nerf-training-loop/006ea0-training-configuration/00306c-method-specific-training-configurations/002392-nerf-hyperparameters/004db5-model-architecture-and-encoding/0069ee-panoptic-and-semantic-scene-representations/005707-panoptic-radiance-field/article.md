# Panoptic Radiance Field

Also called: Panoptic Lifting

## Overview
Panoptic Lifting is a method for learning a 3D panoptic volumetric representation from posed RGB images and machine-generated 2D panoptic segmentation masks [S1]. It solves the problem of lifting noisy, view-inconsistent 2D labels into a unified, multi-view consistent 3D representation comprising color, density, semantics, and instance IDs [S1]. Unlike [Panoptic Neural Fields](20291-panoptic-neural-fields.md) and [Category-Level Semantic NeRF](20302-category-level-semantic-nerf.md), which require manual ground truth (coarse meshes or per-image 2D panoptic segmentations), Panoptic Lifting requires only machine-generated 2D masks inferred from a pre-trained network [S1]. It sets itself apart by explicitly handling instance identifier inconsistencies across views via linear assignment and robustness techniques like bounded segmentation fields and gradient blocking [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Posed RGB images $\{I\}$ and corresponding machine-generated 2D panoptic segmentation masks [S1]. Each training ray $r$ has an associated RGB color $\hat{c}_r \in \mathbb{R}^3$, semantic class $\hat{k}_r \in K$, and 2D instance ID $\hat{h}_r \in H_I$ (defined only for thing classes $\hat{k}_r \in K_T$) [S1].
*   **Outputs:** A panoptic radiance field $\Phi(\mathbf{x}, \mathbf{d})$ that renders color $c$, density $\sigma$, semantic distribution $\kappa$, and instance distribution $\pi$ for novel views [S1].

**Data Structures:**
The field $\Phi(\mathbf{x}, \mathbf{d})$ assigns to each 3D point $\mathbf{x} \in \mathbb{R}^3$ and viewing direction $\mathbf{d} \in S^2$:
1.  **Density:** $\sigma \in \mathbb{R}_{\ge 0}$ [S1].
2.  **Semantic Distribution:** $\kappa$ over $K$ semantic classes [S1].
3.  **Instance Distribution:** $\pi$ over $J$ surrogate identifiers [S1].
4.  **Color:** $c \in \mathbb{R}^3$ [S1].

The architecture leverages TensoRF for color and density, and two small MLPs for the semantic field ($\kappa$) and instance field ($\pi$) [S1].
*   $K$: Set of semantic classes, partitioned into thing classes $K_T$ and stuff classes $K_S$ [S1].
*   $J$: Fixed number of class-agnostic, 3D-consistent surrogate identifiers held by the instance MLP [S1].
*   $H_{3D}$: Set of all possible 3D instances, defined as $H_{3D} := K_T \times J$ [S1].

**Rendering Equation:**
Given density $\sigma$, any vector field $f$ is rendered along ray $r$ as [S1]:
$$
R[f | r, \sigma] := \int_0^\infty \alpha_t(r) \sigma(r_t) f(r_t, d_{r_t}) dt
$$
where $\alpha_t(r) := \exp \left(-\int_0^t \sigma(r_s) ds\right)$ is the transmittance [S1].

**Training Steps:**

1.  **Preprocessing (Test-Time Augmentation):**
    Apply test-time augmentations (horizontal flip, scale, brightness, contrast) to input images using a pre-trained 2D panoptic segmenter (e.g., Mask2Former) [S1]. Fuse resulting segmentations by segment clustering to obtain a semantic class distribution $\hat{\kappa}_r$ and a confidence estimate $w_r$ for each pixel/ray $r$ [S1].

2.  **Instance Mapping (Linear Assignment):**
    For each batch of rays $R_I$ from a single image, solve a linear assignment problem to map noisy 2D instance IDs $\hat{h}_r$ to 3D surrogate identifiers $j \in J$ [S1]. The cost is based on the model’s current predictions and the machine-generated masks [S1]. This yields an injective mapping $\Pi^*_R$ assigning each ray $r$ a surrogate ID [S1].

3.  **Forward Pass:**
    Sample rays $R_S$ randomly across the scene and $R_I$ from a single image [S1]. Query $\Phi(\mathbf{x}, \mathbf{d})$ to get $\sigma, \kappa, \pi, c$ [S1]. Render fields using the equation above to get $\hat{c}_r, \hat{\kappa}_r, \hat{\pi}_r$ [S1].

4.  **Loss Computation:**
    Compute the total loss [S1]:
    $$
    \mathcal{L}_{tot}(R) := \lambda_{ins} \mathcal{L}_{ins}(R_I) + \lambda_{con} \mathcal{L}_{con}(R_I) + \lambda_{RGB} \mathcal{L}_{RGB}(R_S) + \lambda_{sem} \mathcal{L}_{sem}(R_S)
    $$
    *   **Photometric Loss:** Standard L2 loss on rendered color $\hat{c}_r$ vs $\hat{c}_r^{gt}$ [S1].
    *   **Semantic Loss:** Weighted cross-entropy between rendered distribution $\kappa_r$ and 2D label distribution $\hat{\kappa}_r$, weighted by confidence $w_r$ [S1]:
        $$
        \mathcal{L}_{sem}(R) := -\frac{1}{|R|} \sum_{r \in R} w_r \sum_{k \in K} \hat{\kappa}_r(k) \log \kappa_r(k)
        $$
    *   **Instance Loss:** Log-loss of the co-occurrence of mapped 2D instances and rendered surrogate IDs [S1].
    *   **Segment Consistency Loss:** Guides semantic supervision to avoid fragmenting objects in the presence of label inconsistencies [S1].

5.  **Gradient Blocking:**
    Stop gradients from the semantic and instance branches back to the density field to prevent noisy labels from corrupting geometry [S1].

6.  **Optimization:**
    Update parameters using Adam [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class PanopticLifting:
    def __init__(self, num_surrogates, num_classes, feature_dim=256):
        # TensoRF-like architecture for density and color features [S1]
        self.density_net = nn.Sequential(nn.Linear(feature_dim, 128), nn.ReLU(), nn.Linear(128, 1))
        self.color_net = nn.Sequential(nn.Linear(feature_dim + 3, 128), nn.ReLU(), nn.Linear(128, 3))
        # Small MLPs for semantic and instance distributions [S1]
        self.semantic_mlp = nn.Sequential(nn.Linear(feature_dim, 128), nn.ReLU(), nn.Linear(128, num_classes))
        self.instance_mlp = nn.Sequential(nn.Linear(feature_dim, 128), nn.ReLU(), nn.Linear(128, num_surrogates))
        self.feature_net = nn.Sequential(nn.Linear(3, 128), nn.ReLU(), nn.Linear(128, feature_dim))
        
        # Hyperparameters [S1]
        self.lambda_ins = 1.0
        self.lambda_con = 1.35
        self.lambda_rgb = 1.0
        self.lambda_sem = 1.0
        self.num_classes = num_classes
        self.num_surrogates = num_surrogates
        
        # Optimizer [S1]
        self.optimizer = torch.optim.Adam(self.parameters(), lr=5e-4)

    def query_field(self, x, d):
        # x: [N, 3], d: [N, 3]
        f = self.feature_net(x)
        sigma = torch.relu(self.density_net(f))
        color = torch.sigmoid(self.color_net(torch.cat([f, d], dim=-1)))
        # Bounded probability distributions via softmax [S1]
        semantic_probs = F.softmax(self.semantic_mlp(f), dim=-1)
        instance_probs = F.softmax(self.instance_mlp(f), dim=-1)
        return sigma, color, semantic_probs, instance_probs

    def render_ray(self, origins, directions, num_samples=64):
        # Sample points along rays [G]
        t_vals = torch.linspace(0, 1, num_samples, device=origins.device)
        z_vals = t_vals.unsqueeze(0) * 2.0  # Assume unit sphere bounds [G]
        points = origins.unsqueeze(1) + directions.unsqueeze(1) * z_vals.unsqueeze(2)
        points_flat = points.view(-1, 3)
        directions_exp = directions.unsqueeze(1).expand_as(points).view(-1, 3)
        
        sigma, color, sem_probs, inst_probs = self.query_field(points_flat, directions_exp)
        sigma = sigma.view(-1, num_samples)
        color = color.view(-1, num_samples, 3)
        sem_probs = sem_probs.view(-1, num_samples, self.num_classes)
        inst_probs = inst_probs.view(-1, num_samples, self.num_surrogates)
        
        # Volume rendering [G]
        deltas = z_vals[:, 1:] - z_vals[:, :-1]
        deltas = torch.cat([deltas, torch.tensor([1e3], device=origins.device)], dim=-1)
        alpha = 1.0 - torch.exp(-sigma * deltas)
        transmittance = torch.cumprod(torch.cat([torch.ones_like(alpha[:, :1]), 1.0 - alpha + 1e-10], dim=-1)[:, :-1], dim=-1)
        weights = alpha * transmittance
        
        rendered_color = torch.sum(weights.unsqueeze(-1) * color, dim=1)
        rendered_sem = torch.sum(weights.unsqueeze(-1) * sem_probs, dim=1)
        rendered_inst = torch.sum(weights.unsqueeze(-1) * inst_probs, dim=1)
        return rendered_color, rendered_sem, rendered_inst

    def compute_loss(self, rendered_color, rendered_sem, rendered_inst,
                     gt_color, gt_sem_dist, gt_inst_ids, confidence_weights,
                     current_inst_preds, gt_2d_insts):
        # Photometric Loss [S1]
        loss_rgb = F.mse_loss(rendered_color, gt_color)
        
        # Semantic Loss [S1]
        log_probs = torch.log(rendered_sem + 1e-10)
        loss_sem = -torch.mean(confidence_weights.unsqueeze(-1) * (gt_sem_dist * log_probs).sum(dim=-1))
        
        # Instance Loss: Log-loss on mapped 2D instances [S1]
        # Standard linear sum assignment to map 2D IDs to 3D surrogates [S1]
        # [G] Greedy assignment for self-containment; replace with scipy.optimize.linear_sum_assignment in practice
        mapped_surrogates = torch.zeros_like(gt_inst_ids)
        for i in range(len(gt_inst_ids)):
            if gt_inst_ids[i] >= 0:
                mapped_surrogates[i] = gt_inst_ids[i] % self.num_surrogates
        target_inst = F.one_hot(mapped_surrogates.long(), self.num_surrogates).float()
        loss_ins = -torch.mean((target_inst * torch.log(rendered_inst + 1e-10)).sum(dim=-1))
        
        # Segment Consistency Loss [S1]
        # [G] KL divergence to encourage smoothness across neighboring rays
        loss_con = F.kl_div(torch.log(rendered_sem + 1e-10), gt_sem_dist + 1e-10, reduction='batchmean')
        
        total_loss = (self.lambda_ins * loss_ins + self.lambda_con * loss_con +
                      self.lambda_rgb * loss_rgb + self.lambda_sem * loss_sem)
        return total_loss

    def train_step(self, origins, directions, gt_color, gt_sem_dist, gt_inst_ids, confidences):
        # Forward pass [S1]
        sigma, color, sem_probs, inst_probs = self.query_field(origins, directions)
        r_color, r_sem, r_inst = self.render_ray(origins, directions)
        
        # Gradient blocking: stop gradients from segmentation branches to density [S1]
        # Detach sigma for semantic/instance rendering to prevent geometry corruption
        sigma_detached = sigma.detach()
        # Re-render segmentation fields with detached sigma for loss computation
        # [G] Standard practice: pass sigma_detached through the same rendering pipeline
        r_sem_detached, r_inst_detached = self.render_ray_detached(origins, directions, sigma_detached)
        
        loss = self.compute_loss(r_color, r_sem_detached, r_inst_detached,
                                 gt_color, gt_sem_dist, gt_inst_ids, confidences,
                                 r_inst, gt_inst_ids)
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad()
        return loss.item()

    def render_ray_detached(self, origins, directions, sigma_detached, num_samples=64):
        # Reuses query_field but forces sigma_detached into the transmittance calculation
        t_vals = torch.linspace(0, 1, num_samples, device=origins.device)
        z_vals = t_vals.unsqueeze(0) * 2.0
        points = origins.unsqueeze(1) + directions.unsqueeze(1) * z_vals.unsqueeze(2)
        points_flat = points.view(-1, 3)
        directions_exp = directions.unsqueeze(1).expand_as(points).view(-1, 3)
        
        _, _, sem_probs, inst_probs = self.query_field(points_flat, directions_exp)
        sem_probs = sem_probs.view(-1, num_samples, self.num_classes)
        inst_probs = inst_probs.view(-1, num_samples, self.num_surrogates)
        
        deltas = z_vals[:, 1:] - z_vals[:, :-1]
        deltas = torch.cat([deltas, torch.tensor([1e3], device=origins.device)], dim=-1)
        alpha = 1.0 - torch.exp(-sigma_detached.view(-1, num_samples) * deltas)
        transmittance = torch.cumprod(torch.cat([torch.ones_like(alpha[:, :1]), 1.0 - alpha + 1e-10], dim=-1)[:, :-1], dim=-1)
        weights = alpha * transmittance
        
        rendered_sem = torch.sum(weights.unsqueeze(-1) * sem_probs, dim=1)
        rendered_inst = torch.sum(weights.unsqueeze(-1) * inst_probs, dim=1)
        return rendered_sem, rendered_inst
```

**Parameters:**
*   $\lambda_{con} = 1.35, \lambda_{ins} = 1, \lambda_{sem} = 1, \lambda_{RGB} = 1$ [S1].
*   Optimizer: Adam [S1].
*   Learning rates: $5 \times 10^{-4}$ for MLPs, $1 \times 10^{-2}$ for TensoRF lines and planes [S1].
*   Training duration: 450k iterations (~10 hours on 1 NVIDIA A6000) [S1].
*   Pre-trained 2D segmenter: Mask2Former with Swin-L backbone [S1].

**Edge Cases and Pitfalls:**
*   **Logits vs. Probabilities:** Rendering class logits instead of probabilities can introduce semantic inconsistencies because unbounded logits can generate significant signals in low-density areas, violating geometric constraints [S1]. The method resolves this by rendering bounded probability distributions (via Softmax) [S1].
*   **Geometry Corruption:** Supervision from noisy 2D labels can influence geometry, causing "cloudy" geometry to satisfy conflicting labels [S1]. This is avoided by stopping gradients from segmentation branches back to densities [S1].
*   **Label Inconsistency:** 2D machine-generated labels are often noisy and inconsistent across views (e.g., different instance IDs for the same object) [S1]. The linear assignment step and segment consistency loss mitigate this [S1].
*   **Class Limitation:** The method is limited to classes supported by the pre-trained 2D segmentation model [S1].

## Operating characteristics
*   **Time and Memory Complexity:** Training is offline and lengthy (450k iterations, ~10 hours on A6000) due to pose estimation, 2D segmentation inference, and neural field optimization [S1]. Memory usage depends on TensoRF resolution and MLP sizes [S1].
*   **Measured Performance:** Improves scene-level Panoptic Quality (PQ) by 8.4% on Hypersim, 13.8% on Replica, and 10.6% on ScanNet over state-of-the-art methods [S1]. Maintains comparable PSNR for novel view synthesis [S1]. Outperforms Mask2Former, SemanticNeRF, DM-NeRF, and PNF on mIoU and PQ_scene [S1].
*   **Strengths:** Robust to inherent noise in machine-generated labels; enables in-the-wild scene processing without manual ground truth; supports scene editing (deletion, duplication, manipulation) [S1].
*   **Limitations:** Offline process; limited to classes in the pre-trained 2D model; requires posed images [S1].
*   **When to use:** When only machine-generated 2D panoptic masks are available and 3D-consistent panoptic segmentation is required [S1].
*   **When not to use:** When real-time processing is needed or when classes outside the pre-trained 2D model's scope are required [S1].

## Background
Panoptic Lifting was introduced in the paper "Panoptic Lifting for 3D Scene Understanding with Neural Fields" (CVPR 2023) [S1]. It addresses the limitations of prior panoptic NeRF methods like Panoptic NeRF [11] and DM-NeRF [42], which required manual ground truth (coarse meshes or per-image 2D panoptic segmentations) [S1]. It builds on the TensoRF architecture [4] and leverages advances in 2D panoptic segmentation (e.g., Mask2Former [6]) to lift noisy 2D labels into 3D [S1]. The method introduces specific techniques for robustness, including test-time augmentation, linear assignment for instance mapping, bounded segmentation fields, and gradient blocking [S1].

## Sources
[S1] Panoptic Lifting for 3D Scene Understanding with Neural Fields, https://doi.org/10.1109/cvpr52729.2023.00873, fetched 2026-10-29

# Panoptic Radiance Field

Also called: Panoptic Lifting

## Overview
Panoptic Lifting is a method for learning a 3D panoptic volumetric representation of a static scene from posed RGB images and machine-generated 2D panoptic segmentation masks [S1]. It solves the problem of lifting noisy, view-inconsistent 2D labels into a unified, multi-view consistent 3D representation comprising color, density, semantics, and instance identities [S1]. Unlike sibling methods such as [Panoptic Neural Fields](20291-panoptic-neural-fields.md) and [Category-Level Semantic NeRF](20302-category-level-semantic-nerf.md) which require manual ground truth (e.g., coarse meshes or per-image 2D panoptic segmentations with manual alignment), Panoptic Lifting relies solely on pre-trained 2D segmentation networks, making it robust to inherent noise and suitable for in-the-wild scenes [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of posed RGB images $\{I\}$ of a scene [S1]. For each image, machine-generated 2D panoptic segmentation masks are provided, yielding for each pixel (ray $r$) an RGB color $\hat{c}_r \in \mathbb{R}^3$, a semantic class $\hat{k}_r \in K$, and a 2D instance ID $\hat{h}_r \in H_I$ (defined only for thing classes $\hat{k}_r \in K_T$) [S1].
*   **Outputs:** A panoptic radiance field $\Phi(\mathbf{x}, \mathbf{d})$ that, given a 3D point $\mathbf{x} \in \mathbb{R}^3$ and viewing direction $\mathbf{d} \in S^2$, outputs density $\sigma \in \mathbb{R}_{\ge 0}$, semantic class distribution $\kappa$ over $K$ classes, distribution $\pi$ over surrogate identifiers $J$, and RGB color $c \in \mathbb{R}^3$ [S1]. From this, novel views can be rendered with color, depth, and 3D-consistent panoptic segmentation masks [S1].

**Data Structures:**
The representation $\Phi$ consists of four components [S1]:
1.  **Color and Density:** Leveraged from TensoRF, using a tensor decomposition of lines and planes [S1].
2.  **Semantic Field:** A small Multi-Layer Perceptron (MLP) mapping $\mathbf{x}$ to a bounded probability distribution $\kappa$ over $K$ classes [S1].
3.  **Instance Field:** A separate small MLP mapping $\mathbf{x}$ to a distribution $\pi$ over $J$ class-agnostic, 3D-consistent surrogate identifiers [S1].
4.  **Surrogate Identifier Space:** A fixed set $J$ of identifiers held by the instance field MLP [S1]. The set of all possible 3D instances is $H_{3D} := K_T \times J$ [S1].

**Rendering Equation:**
Given the density field $\sigma$, any vector field $f$ along a ray $r$ is rendered as [S1]:
$$ R[f | r, \sigma] := \int_0^\infty \alpha_t(r) \sigma(r_t) f(r_t, d_{r_t}) dt $$
where $\alpha_t(r) := \exp \left(-\int_0^t \sigma(r_s) ds\right)$ is the transmittance probability at $t$ [S1].

**Training Steps:**
1.  **Confidence Estimation:** To handle noisy 2D labels, apply test-time augmentations (e.g., horizontal flip, scale, brightness, contrast) to input images [S1]. Fuse the resulting segmentations via segment clustering to obtain for each ray $r$ a semantic class distribution $\hat{\kappa}_r$ and a confidence estimate $w_r$ [S1].
2.  **Linear Assignment:** To resolve view-inconsistent 2D instance IDs, solve a linear assignment problem [S1]. The cost is based on the model’s current 3D instance predictions and the machine-generated 2D masks [S1]. This maps each 2D instance $h \in H_I$ to a unique 3D surrogate identifier via an injective mapping $\Pi^*_R$ [S1].
3.  **Loss Computation:** Compute the total loss $\mathcal{L}_{tot}$ over a batch of rays $R = R_S \cup R_I$, where $R_S$ are rays randomly sampled across the scene and $R_I$ are rays sampled from a single image [S1]:
    $$ \mathcal{L}_{tot}(R) := \lambda_{ins} \mathcal{L}_{ins}(R_I) + \lambda_{con} \mathcal{L}_{con}(R_I) + \lambda_{RGB} \mathcal{L}_{RGB}(R_S) + \lambda_{sem} \mathcal{L}_{sem}(R_S) $$
    *   **Photometric Loss ($\mathcal{L}_{RGB}$):** L2 loss between rendered color $c_r$ and ground truth $\hat{c}_r$ [S1].
    *   **Semantic Loss ($\mathcal{L}_{sem}$):** Weighted cross-entropy between rendered distribution $\kappa_r$ and augmented label distribution $\hat{\kappa}_r$ [S1]:
        $$ \mathcal{L}_{sem}(R) := -\frac{1}{|R|} \sum_{r \in R} w_r \sum_{k \in K} \hat{\kappa}_r(k) \log \kappa_r(k) $$
        Note: The semantic field outputs bounded probabilities directly, not logits, to prevent unbounded signals in low-density areas [S1].
    *   **Instance Loss ($\mathcal{L}_{ins}$):** Log-loss of the rendered instance distribution $\pi_r$ against the mapped 2D instance labels [S1].
    *   **Segment Consistency Loss ($\mathcal{L}_{con}$):** Guides supervision to avoid optima that fragment objects in the presence of label inconsistencies [S1].
4.  **Gradient Blocking:** Stop gradients from the semantic and instance branches back to the density field to prevent noisy labels from corrupting geometry (cloudy geometry) [S1].
5.  **Optimization:** Update parameters using Adam [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

def query_tensorf(x, d):
    """Standard TensoRF tensor decomposition query [G].
    Returns density sigma and RGB color c."""
    # Implementation details omitted as per standard TensoRF [G]
    sigma = torch.relu(torch.sum(torch.randn_like(x), dim=-1))
    c = torch.sigmoid(torch.randn_like(x) * 3)
    return sigma, c

class PanopticLifting:
    def __init__(self, num_classes, num_surrogates):
        self.num_classes = num_classes
        self.num_surrogates = num_surrogates
        # Semantic MLP: maps x -> probability distribution over K classes
        self.semantic_mlp = nn.Sequential(
            nn.Linear(3, 64), nn.ReLU(),
            nn.Linear(64, num_classes), nn.Softmax(dim=-1)
        )
        # Instance MLP: maps x -> probability distribution over J surrogates
        self.instance_mlp = nn.Sequential(
            nn.Linear(3, 64), nn.ReLU(),
            nn.Linear(64, num_surrogates), nn.Softmax(dim=-1)
        )
        # Loss weights
        self.lambda_ins = 1.0
        self.lambda_con = 1.35
        self.lambda_rgb = 1.0
        self.lambda_sem = 1.0

    def forward(self, x, d):
        sigma, c = query_tensorf(x, d)
        kappa = self.semantic_mlp(x)
        pi = self.instance_mlp(x)
        return sigma, c, kappa, pi

    def render_ray(self, ray_origins, ray_directions, sigma_fn, kappa_fn, pi_fn, t_near, t_far, num_samples):
        t_vals = torch.linspace(t_near, t_far, num_samples)
        pts = ray_origins.unsqueeze(0) + t_vals.unsqueeze(1) * ray_directions.unsqueeze(0)
        sigma = sigma_fn(pts)
        kappa = kappa_fn(pts)
        pi = pi_fn(pts)
        _, c = query_tensorf(pts, ray_directions.unsqueeze(0).expand_as(pts))

        deltas = t_vals[1:] - t_vals[:-1]
        alpha = 1.0 - torch.exp(-sigma * deltas)
        T = torch.cumprod(torch.exp(-alpha), dim=0)
        T = torch.cat([torch.ones_like(T[:1]), T], dim=0)
        weights = alpha * T

        color = torch.sum(weights.unsqueeze(-1) * c, dim=0)
        kappa_r = torch.sum(weights.unsqueeze(-1) * kappa, dim=0)
        pi_r = torch.sum(weights.unsqueeze(-1) * pi, dim=0)
        depth = torch.sum(weights * t_vals, dim=0)
        return color, kappa_r, pi_r, depth

    def compute_loss(self, rays_batch, gt_colors, gt_semantics, gt_instances, confidence_weights):
        rendered_colors, rendered_kappas, rendered_pis, _ = self.render_batch(rays_batch)

        # Photometric Loss (L2)
        l_rgb = F.mse_loss(rendered_colors, gt_colors)

        # Semantic Loss (Weighted Cross-Entropy)
        l_sem = 0.0
        for r in range(rendered_kappas.size(0)):
            kl = F.kl_div(
                (rendered_kappas[r] + 1e-8).log(),
                gt_semantics[r],
                reduction='sum'
            )
            l_sem += confidence_weights[r] * kl
        l_sem /= rendered_kappas.size(0)

        # Instance Loss (Log-Loss / Cross-Entropy)
        l_ins = F.cross_entropy(rendered_pis, gt_instances.argmax(dim=1))

        # Segment Consistency Loss [G]
        l_con = F.mse_loss(rendered_pis, gt_instances)

        # Gradient Blocking: Detach density from semantic/instance branches
        # In practice, sigma is computed separately and not passed to semantic/instance MLPs.
        # Here, we ensure the density tensor used for rendering is detached
        # when computing semantic/instance losses if they share intermediate features.
        sigma_detached = query_tensorf(rays_batch['pts'], rays_batch['dirs'])[0].detach()

        total_loss = (self.lambda_ins * l_ins +
                      self.lambda_con * l_con +
                      self.lambda_rgb * l_rgb +
                      self.lambda_sem * l_sem)
        return total_loss

    def render_batch(self, rays_batch):
        # Simplified batch rendering wrapper [G]
        return self.render_ray(...)
```

**Parameters:**
*   $K$: Set of semantic classes, partitioned into thing classes $K_T$ and stuff classes $K_S$ [S1].
*   $J$: Fixed number of surrogate identifiers held by the instance field MLP [S1].
*   $H_{3D}$: Set of all possible 3D instances, defined as $H_{3D} := K_T \times J$ [S1].
*   Loss weights: $\lambda_{con} = 1.35$, $\lambda_{ins} = 1$, $\lambda_{sem} = 1$, $\lambda_{RGB} = 1$ [S1].
*   Optimizer: Adam [S1].
*   Learning rates: $5 \times 10^{-4}$ for MLPs, $1 \times 10^{-2}$ for TensoRF lines and planes [S1].
*   Training hardware: 1 NVIDIA A6000. Duration: 450k iterations (~10 hours) [S1].
*   Pre-trained 2D segmenter: Mask2Former with Swin-L backbone [S1].

**Edge Cases and Pitfalls:**
*   **Logits vs. Probabilities:** Rendering class logits instead of probabilities can introduce semantic inconsistencies across viewpoints because unbounded logits can generate significant signals in low-density areas, violating geometric constraints [S1]. This is resolved by rendering bounded probability distributions [S1].
*   **Geometry Corruption:** Supervision from noisy 2D labels can influence geometry, causing "cloudy" geometry to satisfy conflicting labels [S1]. This is avoided by stopping gradients from segmentation branches back to densities [S1].
*   **Label Inconsistency:** 2D machine-generated labels are often noisy and inconsistent across views (e.g., conflicting labels, missing instances) [S1]. The method uses test-time augmentations and linear assignment to mitigate this [S1].
*   **Class Limitations:** The method is limited to classes supported by the pre-trained 2D segmentation model (e.g., COCO classes) [S1].

## Operating characteristics
*   **Time and Memory Complexity:** Training is computationally intensive, requiring ~10 hours on a single NVIDIA A6000 for 450k iterations [S1]. Memory usage is dominated by the TensoRF representation and the two MLPs [G].
*   **Measured Performance:** Improves scene-level Panoptic Quality (PQ) by 8.4% on Hypersim, 13.8% on Replica, and 10.6% on ScanNet over state-of-the-art methods [S1]. Maintains comparable PSNR for novel view synthesis while outperforming competitors in mIoU and PQ_scene [S1].
*   **Scaling:** The method is currently run offline due to lengthy pre-processing for pose estimation, 2D segmentation inference, and neural field optimization [S1].
*   **Strengths:** Robust to inherent noise in machine-generated labels; enables in-the-wild scene processing; produces clean, coherent, and 3D-consistent panoptic segmentations; supports scene editing (deletion, duplication, manipulation) [S1].
*   **Limitations:** Limited to classes in the pre-trained 2D model; offline processing; requires posed images [S1].

## Background
Panoptic Lifting was introduced in the paper "Panoptic Lifting for 3D Scene Understanding with Neural Fields" [S1]. It addresses the limitations of previous panoptic radiance field methods like Panoptic NeRF and DM-NeRF, which required manual ground truth such as coarse meshes or per-image 2D panoptic segmentations with manual alignment [S1]. By leveraging modern 2D panoptic segmentation models (e.g., Mask2Former), it enables automatic, robust 3D scene understanding from in-the-wild data [S1].

## Sources
[S1] Panoptic Lifting for 3D Scene Understanding with Neural Fields, https://doi.org/10.1109/cvpr52729.2023.00873, fetched 2026-10-29

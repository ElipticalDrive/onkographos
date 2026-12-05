# Panoptic Radiance Field

Also called: Panoptic Lifting

## Overview
Panoptic Lifting learns a 3D panoptic radiance field from posed RGB images and machine-generated 2D panoptic segmentation masks, lifting noisy 2D labels into a consistent 3D representation [S1]. It differs from [Panoptic Neural Fields](20291-panoptic-neural-fields.md) and [Category-Level Semantic NeRF](20302-category-level-semantic-nerf.md) by requiring only unannotated, machine-generated 2D masks rather than manual ground truth or coarse 3D meshes [S1].

## How it works
**Inputs:** Posed RGB images $\{I\}$ and corresponding machine-generated 2D panoptic segmentation masks [S1].
**Outputs:** A panoptic radiance field $\Phi(\mathbf{x}, \mathbf{d})$ capable of rendering color, density, semantic class distributions, and instance identifiers for novel views [S1].

**Data Structures:**
The representation $\Phi(\mathbf{x}, \mathbf{d})$ assigns to each 3D point $\mathbf{x} \in \mathbb{R}^3$ and viewing direction $\mathbf{d} \in S^2$:
1.  Density $\sigma \in \mathbb{R}_{\ge 0}$ [S1].
2.  Semantic class distribution $\kappa$ over classes $K$ [S1].
3.  Distribution $\pi$ over surrogate identifiers $J$ [S1].
4.  RGB color $\mathbf{c} \in \mathbb{R}^3$ [S1].

The architecture leverages [Model Architecture and Encoding](13550-model-architecture-and-encoding.md) via TensoRF for color and density [S1]. Two separate small Multi-Layer Perceptrons (MLPs) model the semantic field ($\kappa$) and the instance field ($\pi$) [S1].
*   $K$: Set of semantic classes, partitioned into "thing" classes $K_T$ and "stuff" classes $K_S$ [S1].
*   $J$: Fixed set of class-agnostic, 3D-consistent surrogate identifiers [S1].
*   $H_{3D}$: Set of all possible 3D instances, defined as $H_{3D} := K_T \times J$ [S1].

**Rendering:**
For a ray $\mathbf{r}$ parameterized as $\mathbf{r} = \mathbf{p}_0 + t\mathbf{d}_r$, the rendered value of a vector field $f$ is:
$$ R[f | \mathbf{r}, \sigma] := \int_0^\infty \alpha_t(\mathbf{r}) \sigma(\mathbf{r}_t) f(\mathbf{r}_t, \mathbf{d}_{\mathbf{r}_t}) dt $$
where $\alpha_t(\mathbf{r}) := \exp \left(-\int_0^t \sigma(\mathbf{r}_s) ds\right)$ is the transmittance [S1].

**Training Procedure:**
1.  **Input Preparation:** For each training image, rays $\mathbf{r}$ are associated with RGB color $\hat{\mathbf{c}}_\mathbf{r}$, semantic class $\hat{k}_\mathbf{r} \in K$, and 2D instance ID $\hat{h}_\mathbf{r} \in H_I$ (defined only if $\hat{k}_\mathbf{r} \in K_T$) [S1].
2.  **Confidence Estimation:** To handle noisy 2D labels, test-time augmentations (horizontal flip, scale, brightness, contrast) are applied to input images [S1]. Segments are fused via clustering to obtain a semantic class distribution $\hat{\kappa}_\mathbf{r}$ and a confidence estimate $w_\mathbf{r}$ for each ray [S1].
3.  **Instance Mapping (Linear Assignment):** To resolve view-inconsistent 2D instance IDs, a linear assignment problem is solved [S1]. The cost is based on the model's current 3D predictions and the 2D masks [S1]. This maps each 2D instance $\hat{h}_\mathbf{r}$ to a unique 3D surrogate identifier via an injective mapping $\Pi^*_\mathbf{r}$ [S1].
4.  **Loss Computation:** The total loss is:
    $$ L_{tot}(\mathbf{R}) := \lambda_{ins} L_{ins}(\mathbf{R}_I) + \lambda_{con} L_{con}(\mathbf{R}_I) + \lambda_{RGB} L_{RGB}(\mathbf{R}_S) + \lambda_{sem} L_{sem}(\mathbf{R}_S) $$
    where $\mathbf{R}_S$ are rays sampled across the scene and $\mathbf{R}_I$ are rays from a single image [S1].
    *   $L_{RGB}$: L2 photometric loss on rendered color [S1].
    *   $L_{sem}$: Cross-entropy between rendered distribution $\kappa_\mathbf{r}$ and label distribution $\hat{\kappa}_\mathbf{r}$, weighted by confidence $w_\mathbf{r}$:
        $$ L_{sem}(\mathbf{R}) := -\frac{1}{|\mathbf{R}|} \sum_{\mathbf{r} \in \mathbf{R}} w_\mathbf{r} \sum_{k \in K} \hat{\kappa}_\mathbf{r}(k) \log \kappa_\mathbf{r}(k) $$
        [S1].
    *   $L_{ins}$: Log-loss (NCE) on the mapped 2D instance field supervised by the mapped surrogate identifiers [S1].
    *   $L_{con}$: Segment consistency loss to prevent object fragmentation due to label inconsistencies [S1].
5.  **Gradient Blocking:** Gradients from the semantic and instance branches are stopped from back-propagating to the density field to prevent "cloudy" geometry caused by conflicting labels [S1].
6.  **Optimization:** Adam optimizer [S1].

**Inference:**
For a novel view ray $\mathbf{r}$:
1.  Compute rendered semantic distribution $\kappa_\mathbf{r}$ [S1].
2.  Determine semantic class $k^* = \arg \max_{k \in K} \kappa_\mathbf{r}(k)$ [S1].
3.  If $k^* \in K_T$, compute surrogate ID $j^* = \arg \max_{j \in J} \pi_\mathbf{r}(j)$ [S1].
4.  Form 3D instance ID $(k^*, j^*) \in H_{3D}$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class PanopticLifting:
    def __init__(self, num_classes, num_surrogates, feature_dim):
        self.num_classes = num_classes
        self.num_surrogates = num_surrogates
        self.feature_dim = feature_dim
        # [G] Standard TensoRF grid/MLP module for density and color features
        self.tensorf_features = nn.Linear(feature_dim, 128)
        # Semantic MLP: outputs class probabilities directly (bounded)
        self.semantic_mlp = nn.Sequential(
            nn.Linear(feature_dim, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )
        # Instance MLP: outputs surrogate ID probabilities
        self.instance_mlp = nn.Sequential(
            nn.Linear(feature_dim, 128),
            nn.ReLU(),
            nn.Linear(128, num_surrogates)
        )
        self.lambda_ins = 1.0
        self.lambda_con = 1.35
        self.lambda_rgb = 1.0
        self.lambda_sem = 1.0

    def forward(self, ray_origins, ray_directions, near, far, num_samples):
        # Sample points along rays
        # [G] Standard uniform sampling strategy
        t_vals = torch.linspace(near, far, num_samples)
        z_vals = t_vals.unsqueeze(0)
        points = ray_origins.unsqueeze(1) + ray_directions.unsqueeze(1) * z_vals.unsqueeze(2)
        points_flat = points.reshape(-1, 3)

        # Get features from TensoRF backbone
        features = self.tensorf_features(points_flat)
        densities = F.relu(features[:, :1])

        # Compute alpha and transmittance
        delta = (far - near) / num_samples
        alphas = 1.0 - torch.exp(-densities * delta)
        transmittance = torch.cumprod(1.0 - alphas + 1e-10, dim=1)[:, :-1]
        weights = transmittance * alphas

        # Render Semantic Distribution (Bounded Probabilities)
        semantic_logits = self.semantic_mlp(points_flat)
        semantics = F.softmax(semantic_logits, dim=-1)
        rendered_semantics = torch.sum(weights.unsqueeze(-1) * semantics, dim=1)

        # Render Instance Distribution
        instance_logits = self.instance_mlp(points_flat)
        instances = F.softmax(instance_logits, dim=-1)
        rendered_instances = torch.sum(weights.unsqueeze(-1) * instances, dim=1)

        return densities, rendered_semantics, rendered_instances

    def compute_loss(self, rendered_colors, rendered_semantics, rendered_instances,
                     gt_colors, gt_semantics, gt_instance_ids, confidences):
        # L_RGB: L2 Photometric Loss
        l_rgb = F.mse_loss(rendered_colors, gt_colors)
        # L_Sem: Cross-Entropy Loss weighted by confidence
        l_sem = -torch.mean(confidences * torch.sum(gt_semantics * torch.log(rendered_semantics + 1e-8), dim=1))
        # L_Ins: Instance Loss (NCE/Log-loss)
        l_ins = F.cross_entropy(rendered_instances, gt_instance_ids.long())
        # [G] Segment consistency loss implementation not detailed in sources
        l_con = 0.0
        total_loss = (self.lambda_ins * l_ins +
                      self.lambda_con * l_con +
                      self.lambda_rgb * l_rgb +
                      self.lambda_sem * l_sem)
        return total_loss

    def render_panoptic(self, ray_origins, ray_directions, near, far, num_samples):
        _, semantics, instances = self.forward(ray_origins, ray_directions, near, far, num_samples)
        semantic_class = torch.argmax(semantics, dim=1)
        surrogate_id = torch.argmax(instances, dim=1)
        instance_id = torch.stack([semantic_class, surrogate_id], dim=1)
        return semantic_class, instance_id
```

## Operating characteristics
*   **Time Complexity:** Training is lengthy, requiring 450k iterations (~10 hours) on a single NVIDIA A6000 [S1].
*   **Memory Complexity:** Uses TensoRF for compact density/color storage and small MLPs for semantics/instances [S1].
*   **Performance:** Improves scene-level Panoptic Quality (PQ) by 8.4% on Hypersim, 13.8% on Replica, and 10.6% on ScanNet over state-of-the-art methods [S1]. Maintains comparable PSNR for novel view synthesis [S1].
*   **Strengths:** Robust to noisy, machine-generated 2D labels; produces 3D-consistent panoptic segmentations; enables scene editing (deletion, duplication, manipulation) [S1].
*   **Limitations:** Offline process due to pose estimation and segmentation inference; limited to classes supported by the pre-trained 2D segmenter (e.g., Mask2Former) [S1].

## Background
Panoptic Lifting was introduced in "Panoptic Lifting for 3D Scene Understanding with Neural Fields" (CVPR 2023) [S1]. It addresses the limitation of previous methods like [Panoptic Neural Fields](20291-panoptic-neural-fields.md) and [Category-Level Semantic NeRF](20302-category-level-semantic-nerf.md) which required manual ground truth (coarse meshes or per-image 2D panoptic segmentations) [S1]. It builds on [Model Architecture and Encoding](13550-model-architecture-and-encoding.md) using TensoRF [S1].

## Sources
[S1] Panoptic Lifting for 3D Scene Understanding with Neural Fields, https://doi.org/10.1109/cvpr52729.2023.00873, fetched 2026-10-29

# Anchor3DGS

Also called: Anchor-based 3D Gaussian Splatting

## Overview
Anchor3DGS is a pose-free, feed-forward framework that replaces pixel-aligned 3D Gaussian Splatting (3DGS) paradigms with a compact anchor-based representation [S1, unofficial]. It places a fixed number of 3D anchors on a geometry-aware scaffold, decoupling the final Gaussian count from input resolution and view count, thereby allocating capacity based on scene content rather than data density [S1, unofficial]. Unlike pixel-aligned methods that produce millions of Gaussians proportional to input views, Anchor3DGS achieves comparable dense-view quality and superior sparse-view quality with only ~0.26M Gaussians per scene [S1, unofficial]. It builds on [Anchor-based and Coupled Primitives](22458-anchor-based-and-coupled-primitives.md) by using a fixed anchor budget $N$ to predict $M$ Gaussians ($M \gg N$) via a learned network [G].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of $V$ input images (context views) with known or estimated poses and intrinsics. The number of views $V$ is randomly sampled between 2 and 16 during training [S1, unofficial]. Input images are resized such that the longer side is 448 pixels [S1, unofficial].
*   **Output:** A set of $K \times N$ 3D Gaussians (positions, scales, rotations, colors, opacities) and a refined rendered image [S1, unofficial].

**Data Structures:**
1.  **Anchor Embeddings ($Z$):** A tensor of shape $(N, D_z)$, where $N$ is the anchor budget and $D_z = 128$ is the embedding dimension [S1, unofficial].
2.  **Geometry Backbone:** A neural network (initialized with pretrained VGGT weights [S1, unofficial]) that predicts depth maps and camera poses from input images.
3.  **Gaussian Attributes:** For each anchor, a decoder predicts $K=8$ Gaussians [S1, unofficial]. Each Gaussian is defined by mean $\mu$, scale $s$, rotation $q$ (quaternion), opacity $\alpha$, and spherical harmonic coefficients for color [G].
4.  **Refinement Feature ($h$):** A per-Gaussian feature vector of dimension 16 used for rendering refinement [S1, unofficial].

**Numbered Steps:**

1.  **Geometry Prediction:** The geometry backbone processes the input images to predict depth maps and camera poses. Let $D_v$ be the predicted depth map for view $v$ [S1, unofficial]. The patch-embedding layer of the backbone is frozen; the rest is fine-tuned with a learning rate $0.1\times$ smaller than the rest of the network [S1, unofficial].
2.  **Anchor Initialization:** Anchors are initialized on a geometry-aware scaffold derived from the predicted depth maps. This avoids direct per-pixel allocation [S1, unofficial].
3.  **Occlusion-Aware Multi-View Aggregation:** Anchor features are encoded by aggregating information from multiple views. Instead of plain mean pooling, this step uses occlusion-aware aggregation to handle visibility conflicts between views [S1, unofficial].
4.  **Cross-Anchor Self-Attention:** Context is propagated to poorly-observed areas via cross-anchor self-attention on the anchor embeddings $Z$ [S1, unofficial].
5.  **Entropy-Guided Anchor Sampling:** To concentrate capacity on visually complex regions, anchors are sampled or weighted based on entropy metrics derived from the scene complexity [S1, unofficial]. Uniform grid subsampling is avoided as it degrades performance [S1, unofficial].
6.  **Gaussian Decoding:** For each anchor $n$, a decoder network predicts the attributes for $K$ Gaussians. The decoder takes the refined anchor embedding and outputs mean, scale, rotation, opacity, and a feature vector $h \in \mathbb{R}^{16}$ [S1, unofficial].
7.  **Rendering Refinement:** The initial splatted RGB image is refined using an enhancement UNet. The UNet takes the splatted image and the per-Gaussian feature vectors $h$ as input to recover fine high-frequency details [S1, unofficial].
8.  **Depth-Consistency Regularization:** A depth-consistency loss is applied during training. The depth rasterized from the decoded Gaussians is compared against the depth maps predicted by the geometry backbone [S1, unofficial].

**Formulas:**

The full training loss $\mathcal{L}$ is defined as [S1, unofficial]:

$$
\mathcal{L} = \lambda_{\text{mse}} \mathcal{L}_{\text{mse}} + \lambda_{\text{lpips}} \mathcal{L}_{\text{lpips}} + \lambda_{\text{depth}} \mathcal{L}_{\text{depth}}
$$

Where:
*   $\mathcal{L}_{\text{mse}}$ is the Mean Squared Error between the refined rendered image $\hat{I}$ and the ground-truth image $I$ [S1, unofficial].
*   $\mathcal{L}_{\text{lpips}}$ is the LPIPS loss [S1, unofficial].
*   $\mathcal{L}_{\text{depth}}$ is the depth consistency loss [S1, unofficial].
*   $\lambda_{\text{mse}} = 1.0$ [S1, unofficial].
*   $\lambda_{\text{lpips}} = 0.05$ [S1, unofficial].
*   $\lambda_{\text{depth}} = 0.1$ [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class GeometryBackbone(nn.Module):
    """Predicts depth maps and camera poses from input images. Initialized with pretrained VGGT weights [S1, unofficial]."""
    def __init__(self):
        super().__init__()
        # Architecture details not specified in sources [G].
    def forward(self, images):
        # Returns predicted depths [B, V, 1, H, W] and poses [B, V, 6]
        # Standard VGGT forward pass
        return torch.randn(1, 1, 1, 448, 448), torch.randn(1, 1, 6)

class OcclusionAwareAggregation(nn.Module):
    """Aggregates multi-view features with occlusion awareness instead of plain mean pooling [S1, unofficial]."""
    def forward(self, images, pred_depths, poses):
        # Projects features to anchor positions based on depth/poses
        # Returns anchor embeddings [B, N, D_z]
        return torch.randn(1, 32768, 128)

class CrossAnchorAttention(nn.Module):
    """Propagates context across anchors via self-attention [S1, unofficial]."""
    def forward(self, Z):
        # Standard multi-head self-attention on anchor embeddings
        return Z # Simplified attention operation

class GaussianDecoder(nn.Module):
    """Decodes K Gaussians per anchor from anchor embeddings [S1, unofficial]."""
    def __init__(self, D_z, K, D_h):
        super().__init__()
        self.K = K
        self.D_h = D_h
    def forward(self, Z):
        # Returns means, scales, rotations, opacities, and features h [B, N*K, ...]
        return {"means": torch.randn(1, 32768*8, 3), "scales": torch.randn(1, 32768*8, 3),
                "rotations": torch.randn(1, 32768*8, 4), "opacities": torch.randn(1, 32768*8, 1),
                "features": torch.randn(1, 32768*8, 16)}

class EnhancementUNet(nn.Module):
    """Refines the initial splatted image to recover high-frequency details [S1, unofficial]."""
    def forward(self, initial_render, features):
        return initial_render # Simplified refinement

def render_gaussians(means_2d, opacities, colors, depths):
    """Alpha-blend projected 2D Gaussians sorted by depth."""
    sorted_indices = torch.argsort(depths, descending=False)
    rendered_color = torch.zeros(3, device=means_2d.device)
    accumulated_alpha = 0.0
    for idx in sorted_indices:
        alpha = opacities[idx]
        c = colors[idx]
        rendered_color += c * alpha * (1.0 - accumulated_alpha)
        accumulated_alpha += alpha * (1.0 - accumulated_alpha)
    return torch.clamp(rendered_color, 0.0, 1.0)

def compute_depth_consistency(gaussians, pred_depths):
    """Compute depth consistency loss. Encourages depth rasterized from Gaussians to agree with predicted depth maps [S1, unofficial]."""
    # Rasterize depth from Gaussians (standard differentiable rasterization)
    rasterized_depth = gaussians["means"][:, :, 2] # Simplified depth extraction
    return F.l1_loss(rasterized_depth, pred_depths)

def compute_lpips(img1, img2):
    """Compute LPIPS loss between two images using pretrained VGG features [G]."""
    # Standard LPIPS computation omitted for brevity; returns scalar tensor
    return torch.tensor(0.0)

class Anchor3DGS:
    def __init__(self, N=32768, K=8, D_z=128, D_h=16):
        self.N = N
        self.K = K
        self.D_z = D_z
        self.D_h = D_h
        self.geometry_backbone = GeometryBackbone()
        self.agg_module = OcclusionAwareAggregation()
        self.attention_module = CrossAnchorAttention()
        self.decoder = GaussianDecoder(D_z, K, D_h)
        self.unet = EnhancementUNet()
        self.lambda_mse = 1.0
        self.lambda_lpips = 0.05
        self.lambda_depth = 0.1

    def forward(self, images, gt_images, gt_depths=None):
        B, V, C, H, W = images.shape
        pred_depths, poses = self.geometry_backbone(images)
        Z = self.agg_module(images, pred_depths, poses)
        Z = self.attention_module(Z)
        gaussians = self.decoder(Z)
        initial_render = torch.zeros(B, V, C, H, W)
        refined_render = self.unet(initial_render, gaussians["features"])
        loss_mse = F.mse_loss(refined_render, gt_images)
        loss_lpips = compute_lpips(refined_render, gt_images)
        loss_depth = compute_depth_consistency(gaussians, pred_depths)
        total_loss = (self.lambda_mse * loss_mse + self.lambda_lpips * loss_lpips + self.lambda_depth * loss_depth)
        return refined_render, gaussians, total_loss
```

**Parameters:**
*   **Anchor Budget ($N$):** 32,768 [S1, unofficial].
*   **Decoded Gaussians per Anchor ($K$):** 8 [S1, unofficial].
*   **Anchor Embedding Dimension ($D_z$):** 128 [S1, unofficial].
*   **Per-Gaussian Feature Dimension ($D_h$):** 16 [S1, unofficial].
*   **Optimizer:** AdamW, peak learning rate $2 \times 10^{-4}$, 1,000 warmup steps [S1, unofficial].
*   **Training Iterations:** 30,000 (approx. 2–3 days on 8 NVIDIA H20 GPUs) [S1, unofficial].
*   **Context Views:** Randomly sampled between 2 and 16 per scene during training [S1, unofficial].
*   **Input Resolution:** Max 448 pixels on the longer side during training; resized to 448x448 at inference [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Geometry Backbone Dependency:** Performance relies heavily on the prediction quality of the geometry backbone. Inaccurate poses or noisy depth maps degrade anchor placement and final rendering [S1, unofficial].
*   **Fixed Anchor Budget:** The fixed budget $N$ does not scale with scene size. Very large or unbounded scenes may suffer from insufficient capacity, suggesting a need for scene-adaptive budgets [S1, unofficial].
*   **Refinement Dependency:** Removing the enhancement UNet leads to consistent degradation, as splatted RGB alone struggles with high-frequency details [S1, unofficial].

## Subtopics

### SOGS (Second-Order Anchor for Advanced 3D Gaussian Splatting)
Uses second-order statistics (covariance) to augment anchor features [G]. Chooses this when feature covariance is critical for shape representation [G]. [Link](13171-sogs-second-order-anchor-for-advanced-3d-gaussian-splatting.md)

### Coupled Gaussian Primitives Rendering
Predicts residual offsets for coupled primitives [G]. Chooses this when explicit coupling between anchor and primitive attributes is preferred [G]. [Link](20018-coupled-gaussian-primitives-rendering.md)

## Operating characteristics
*   **Time Complexity:** Inference is feed-forward, taking seconds per scene (e.g., 2.9s on H800 GPU) [S1, unofficial]. Training takes ~2–3 days on 8 GPUs [S1, unofficial].
*   **Memory Complexity:** Storage is compact, ~35MB per scene [S1, unofficial].
*   **Gaussian Count:** Fixed at ~0.26M Gaussians per scene, independent of input resolution and view count [S1, unofficial].
*   **Performance:**
    *   **Sparse-View (3 views) on VR-NeRF:** PSNR 23.69 (Full model) vs 22.50 (w/o enhancement), 23.03 (w/o self-attention), 23.28 (w/o occ-aggregation), 22.16 (w/o entropy-sample) [S1, unofficial].
    *   **Dense-View (32 views) on VR-NeRF:** PSNR 24.56, SSIM 0.815, LPIPS 0.297 [S1, unofficial].
    *   **Comparison:** Uses an order of magnitude fewer Gaussians (0.26M vs several million) and smaller storage (35MB vs >650MB) than pixel-aligned methods while maintaining comparable quality in dense-view settings [S1, unofficial].
*   **Strengths:** High fidelity in sparse-view settings; compact representation; fast feed-forward inference; mitigates holes in poorly observed regions via self-attention [S1, unofficial].
*   **Limitations:** Relies on accurate geometry backbone predictions; fixed anchor budget may not suit very large scenes [S1, unofficial].

## Background
Anchor3DGS was introduced in the paper "Anchor3DGS: Feed-Forward 3D Gaussian Splatting with Compact Anchor-Based Representation" [S1, unofficial]. It addresses the limitations of pixel-aligned 3DGS methods, which require per-scene optimization and produce large numbers of Gaussians [S1, unofficial]. By decoupling Gaussian count from input views, it enables efficient novel view synthesis on object-centric, indoor, and outdoor scenes (VR-NeRF, MipNeRF360, DL3DV) [S1, unofficial].

## Sources
[S1] Anchor3DGS: Feed-Forward 3D Gaussian Splatting with Compact Anchor-Based Representation, https://doi.org/10.48550/arxiv.2610.21634, fetched 2026-10-26 (unofficial)

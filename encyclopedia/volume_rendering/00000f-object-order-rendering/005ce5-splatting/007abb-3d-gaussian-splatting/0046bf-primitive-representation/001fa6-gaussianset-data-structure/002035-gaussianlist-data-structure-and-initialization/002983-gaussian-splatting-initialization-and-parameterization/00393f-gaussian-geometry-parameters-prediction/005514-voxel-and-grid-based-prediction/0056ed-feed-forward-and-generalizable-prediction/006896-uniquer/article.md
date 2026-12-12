# UniQueR


## Overview
UniQueR is a feedforward framework for fast 3D reconstruction from unposed images using sparse learnable 3D queries [S1]. It predicts camera-to-world transforms and per-view local point maps, then uses queries to spawn Gaussians rendered via differentiable splatting for supervision [S1]. It sets itself apart from alternative sparse-query methods by decoupling the attention mechanism between image tokens and 3D queries to achieve $O(QNT + Q^2)$ complexity, enabling high-resolution inference without prohibitive memory costs [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** $N$ unposed RGB images $\{I_i\}_{i=1}^N$ of the same scene, where $I_i \in \mathbb{R}^{3 \times H \times W}$ [S1].
*   **Output:** A set of 3D Gaussians $\mathcal{G}$ and camera poses $\{P_i\}_{i=1}^N$ [S1].

**Data Structures:**
1.  **Image Tokens:** $T_i \in \mathbb{R}^{(HW/p) \times d}$, where $p$ is the patch size and $d$ is the token dimensionality [S1].
2.  **3D Queries:** A fixed set of $Q$ learnable queries $\mathcal{Q} = \{q_i\}_{i=1}^Q$ [S1]. Each query $q_i$ has an explicit 3D coordinate $p_i \in \mathbb{R}^3$ and a latent embedding [S1].
3.  **Gaussian Set:** $\mathcal{G} = \bigcup_{i=1}^Q \bigcup_{k=1}^K (p_i + \delta_{q_i} + \delta_{g_{ik}}, \Sigma_{ik}, c_{ik}, \alpha_{ik})$, where $K$ is the number of Gaussians spawned per query, $\delta_{q_i}$ is the query deformation, $\delta_{g_{ik}}$ is the local offset, $\Sigma_{ik}$ is the covariance, $c_{ik}$ is the color, and $\alpha_{ik}$ is the opacity [S1].

**Parameters:**
*   $Q = 4096$: Fixed budget of learnable 3D queries [S1].
*   $K = 64$: Number of Gaussians spawned per query [S1].
*   $\lambda_d = 0.1$: Weight for the scale-invariant rendered-depth loss [S1].
*   $\lambda_c = 0.2$: Weight for the backbone camera loss [S1].
*   Total Gaussians: $262,000$ ($4096 \times 64$) [S1].

**Numbered Steps:**

1.  **Image Tokenization:** Extract per-frame visual tokens using a DINOv2 backbone [S1]:
    $$ T_i = \text{DINO}(I_i) \in \mathbb{R}^{(HW/p) \times d} $$
    where $p$ is the patch size and $d$ is the token dimensionality [S1].

2.  **Cross-View Aggregation:** Apply an alternating-attention (AA) transformer to aggregate tokens across $N$ views [S1]:
    $$ \{T^{l+1}_i\} = \text{AA-Transformer}(\{T^l_i\}) $$
    where $l$ is the layer index [S1].

3.  **Geometric Decoding:** Decode aggregated tokens into per-frame camera poses $P_i \in SE(3)$, local point maps $X_i \in \mathbb{R}^{3 \times H \times W}$, and confidence maps $C_i \in \mathbb{R}^{H \times W}$ [S1]:
    $$ \{P_i, X_i, C_i\} = \text{Decoder}(\{T_i\}) $$
    These provide geometric priors for query initialization [S1].

4.  **Query Initialization:** Initialize $Q$ queries [S1]. Half of the coordinates are sampled from the predicted non-metric point maps $X_i$ (geometric grounding) [S1]. The remaining anchors are initialized uniformly in the normalized 3D scene range [S1].

5.  **Positional Encoding:** Convert predicted camera poses into Plücker ray embeddings for image tokens [S1]. Each query uses its 3D coordinate as its positional embedding [S1].

6.  **Query Refinement:** Update queries using a 12-layer Query Transformer with decoupled attention [S1]. In each layer $l$:
    $$ Q = \text{Cross-Attn}(Q, T) $$
    $$ Q = \text{Self-Attn}(Q) $$
    This design reduces complexity from $O((Q + NT)^2)$ to $O(QNT + Q^2)$, where $T = HW/p^2$ is the number of tokens per image [S1].

7.  **GS Spawning:** For each query $q_i$ at location $p_i$, predict a deformation $\delta_{q_i}$ [S1]. The center becomes $p_i + \delta_{q_i}$ [S1]. An MLP decodes $K$ local offsets $\delta_{g_{ik}}$ [S1]. Attribute heads predict opacity, scale, rotation, and color [S1].

8.  **Rendering:** Render Gaussian set $\mathcal{G}$ into RGB images $\hat{I}$ and depth maps $\hat{D}$ via differentiable splatting [S1].

9.  **Novel-View Supervision:** Supervise renderings of a superset of input views (e.g., 6 renderings for 3 inputs) [S1]. Held-out target views correct empty holes and discourage reproducing only input-view surfaces [S1].

10. **Staged Training:**
    *   **Stage 1:** Train at $224^2$ resolution for 100 epochs [S1]. $L_{rgb}$ includes $L1$ and $LPIPS$ [S1].
    *   **Stage 2:** Fine-tune at $448^2$ for 20 epochs [S1]. $L_{rgb}$ includes only $L1$ (LPIPS is omitted to reduce training time) [S1].
    *   The DINOv2 encoder, AA transformer, and point-map head are frozen [S1]. The camera head, Query Transformer, and GS heads are updated [S1].

11. **Post Optimization (TTO):** (Optional) Test-time optimization using predicted Gaussians and poses [S1]. Render back to input views, compute reconstruction losses, and backpropagate to refine Gaussian parameters [S1].

**Formulas:**
*   **Total Loss:**
    $$ \mathcal{L} = \mathcal{L}_{rgb} + \lambda_d \mathcal{L}_{depth} + \lambda_c \mathcal{L}_{cam} $$
    where $\mathcal{L}_{rgb}$ is the RGB reconstruction loss, $\mathcal{L}_{depth}$ is the scale-invariant rendered-depth loss, and $\mathcal{L}_{cam}$ is the backbone camera loss [S1].

*   **Complexity Reduction:**
    $$ \text{Complexity: } O(QNT + Q^2) \quad \text{vs} \quad O((Q + NT)^2) \text{ for full self-attention} $$
    where $T = HW/p^2$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class UniQueR:
    def __init__(self, Q=4096, K=64, patch_size=14, d=768):
        self.Q = Q
        self.K = K
        self.patch_size = patch_size
        self.d = d
        
        # Frozen backbone components
        self.dino_v2 = DINOv2Backbone()
        self.aa_transformer = AlternatingAttentionTransformer()
        self.decoder = GeometricDecoder()
        
        # Trainable components
        self.camera_head = CameraHead(d)
        self.query_transformer = QueryTransformer(num_layers=12, d=d)
        self.gs_spawner = GaussianSpawner(K=K, d=d)
        
        # Initialize queries
        self.query_coords = nn.Parameter(torch.zeros(Q, 3))
        self.query_embeds = nn.Parameter(torch.zeros(Q, d))

    def forward(self, images):
        N = len(images)
        # 1. Image Tokenization
        tokens = [self.dino_v2(I) for I in images]
        
        # 2. Cross-View Aggregation
        tokens = self.aa_transformer(tokens)
        
        # 3. Geometric Decoding
        poses = [self.camera_head(t) for t in tokens]
        point_maps, confs = self.decoder(tokens)
        
        # 4. Query Initialization
        half = self.Q // 2
        sampled = point_maps[:, :half, :].flatten(0, 1)
        uniform = torch.rand(self.Q - half, 3) * 2 - 1
        self.query_coords.data = torch.cat([sampled, uniform], dim=0)
        
        # 5. Positional Encoding
        plucker = [self.poses_to_plucker(p) for p in poses]
        
        # 6. Query Refinement
        for layer in self.query_transformer.layers:
            self.query_embeds = layer.cross_attn(self.query_embeds, tokens, plucker)
            self.query_embeds = layer.self_attn(self.query_embeds)
            
        # 7. GS Spawning
        deform = self.gs_spawner.predict_deformation(self.query_embeds)
        centers = self.query_coords + deform
        offsets, scales, rots, colors, opacities = self.gs_spawner.spawn(centers, self.query_embeds)
        
        # 8. Rendering
        rgb, depth = self.rasterize(centers, offsets, scales, rots, colors, opacities, poses)
        
        return rgb, depth, poses

    def poses_to_plucker(self, pose):
        # Converts SE(3) pose to Plücker ray embeddings
        return pose

    def rasterize(self, centers, offsets, scales, rots, colors, opacities, poses):
        # Differentiable splatting rasterizer
        return torch.zeros_like(poses[0]), torch.zeros_like(poses[0])

    def compute_loss(self, rgb, depth, poses, gt_rgb, gt_depth):
        l_rgb = F.l1_loss(rgb, gt_rgb)
        l_depth = F.l1_loss(depth, gt_depth)
        l_cam = F.l1_loss(poses, poses)
        return l_rgb + 0.1 * l_depth + 0.2 * l_cam

class DINOv2Backbone(nn.Module):
    def __init__(self): super().__init__()
    def forward(self, x): return torch.randn(x.shape[0], (x.shape[2]*x.shape[3])//14, 768)

class AlternatingAttentionTransformer(nn.Module):
    def __init__(self): super().__init__()
    def forward(self, tokens): return tokens

class GeometricDecoder(nn.Module):
    def __init__(self): super().__init__()
    def forward(self, tokens): return torch.randn(tokens[0].shape[0], 3, 224, 224), torch.randn(tokens[0].shape[0], 224, 224)

class CameraHead(nn.Module):
    def __init__(self, d): super().__init__(); self.lin = nn.Linear(d, 7)
    def forward(self, t): return self.lin(t)

class QueryTransformer(nn.Module):
    def __init__(self, num_layers, d):
        super().__init__()
        self.layers = [nn.ModuleList([CrossAttn(d), SelfAttn(d)]) for _ in range(num_layers)]
    def forward(self, Q):
        for cross, self_attn in self.layers:
            Q = cross(Q)
            Q = self_attn(Q)
        return Q

class CrossAttn(nn.Module):
    def __init__(self, d): super().__init__(); self.d = d
    def forward(self, Q, T, plucker):
        return Q + F.layer_norm(torch.matmul(Q, T.transpose(-2, -1)), (self.d,))

class SelfAttn(nn.Module):
    def __init__(self, d): super().__init__(); self.d = d
    def forward(self, Q):
        return Q + F.layer_norm(torch.matmul(Q, Q.transpose(-2, -1)), (self.d,))

class GaussianSpawner(nn.Module):
    def __init__(self, K, d): super().__init__(); self.K = K; self.d = d
    def predict_deformation(self, Q):
        return torch.zeros(Q.shape[0], 3)
    def spawn(self, centers, Q):
        offsets = torch.zeros(Q.shape[0], self.K, 3)
        scales = torch.zeros(Q.shape[0], self.K, 3)
        rots = torch.zeros(Q.shape[0], self.K, 4)
        colors = torch.zeros(Q.shape[0], self.K, 3)
        opacities = torch.zeros(Q.shape[0], self.K, 1)
        return offsets, scales, rots, colors, opacities
```

## Subtopics

### Decoupled Attention
A mechanism where queries attend to image tokens via cross-attention, followed by self-attention among queries [S1]. This reduces complexity from $O((Q+NT)^2)$ to $O(QNT+Q^2)$, enabling high-resolution processing [S1].

### Hybrid Query Initialization
Initializing half of the 3D queries from predicted point maps (geometric grounding) and the other half uniformly in 3D space to prevent instability in dense reconstruction [S1].

### Novel-View Supervision
Supervising the model on a superset of input views, including held-out target views, to prevent overfitting to input surfaces and fill empty holes [S1].

## Operating characteristics
*   **Time Complexity:** The attention complexity is $O(QNT + Q^2)$, where $Q=4096$, $N$ is the number of views, and $T=HW/p^2$ is the number of tokens per image [S1].
*   **Memory Complexity:** Substantial memory savings compared to full self-attention, enabling scaling to high-resolution images and more queries [S1].
*   **Measured Performance:**
    *   **Mip-NeRF 360 (3 views):** PSNR 22.70, SSIM 0.660, LPIPS 0.261, Inference Time 0.416s on A100 [S1].
    *   **RealEstate10K (2 views):** PSNR 20.50, SSIM 0.672, LPIPS 0.196 [S1].
*   **Scalability:** The query budget $Q$ is independent of the number and resolution of input views, though image-token count grows linearly with views [S1].
*   **Strengths:** Fast feedforward inference, high-fidelity reconstruction from sparse unposed views, efficient memory usage due to decoupled attention [S1].
*   **Limitations:** Requires staged training (Stage 1 at $224^2$, Stage 2 at $448^2$) [S1]. LPIPS is omitted in Stage 2 to reduce training time [S1]. Random-only query initialization is unstable [S1].
*   **When to use:** When fast, feedforward 3D reconstruction from sparse unposed images is required, and computational resources are limited compared to iterative optimization methods [S1].
*   **When not to use:** When ground-truth 3D boxes are available, other detection-based frameworks may be more stable [S1].

## Background
UniQueR was proposed by C. Peng et al. in the paper "UniQueR: Unified Query-Based Feedforward 3D Reconstruction" [S1]. It builds on the principles of feedforward reconstruction and 3D Gaussian Splatting [S1]. The method is designed to address the instability of random query initialization in dense reconstruction settings and the high computational cost of full self-attention on concatenated image/query tokens [S1]. It is used for novel-view synthesis on datasets like Mip-NeRF 360, VR-NeRF, and RealEstate10K [S1].

## Sources
[S1] UniQueR: Unified Query-Based Feedforward 3D Reconstruction, https://doi.org/10.1007/978-3-032-37032-7_20, fetched 2026-10-30

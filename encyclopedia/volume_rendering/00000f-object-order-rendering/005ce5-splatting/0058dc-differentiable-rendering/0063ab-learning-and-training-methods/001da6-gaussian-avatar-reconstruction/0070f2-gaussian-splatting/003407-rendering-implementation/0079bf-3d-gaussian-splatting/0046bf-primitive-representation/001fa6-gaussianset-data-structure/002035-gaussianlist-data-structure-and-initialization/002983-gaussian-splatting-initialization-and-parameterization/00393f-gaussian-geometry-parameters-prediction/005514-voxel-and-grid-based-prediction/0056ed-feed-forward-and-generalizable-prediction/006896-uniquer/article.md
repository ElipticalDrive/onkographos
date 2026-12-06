# UniQueR

Also called: Unified Query-Based Feedforward 3D Reconstruction

## Overview
UniQueR is a feedforward framework for fast 3D reconstruction from unposed images using sparse learnable 3D queries [S1]. It predicts camera-to-world transforms and per-view local point maps, then uses queries to spawn Gaussians rendered via differentiable splatting for supervision [S1]. It sets itself apart from sibling methods by decoupling the attention mechanism between image tokens and 3D queries to reduce computational complexity from quadratic to linear with respect to image resolution, enabling high-resolution input handling without prohibitive memory costs [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** $N$ unposed RGB images $\{I_i\}_{i=1}^N$, where $I_i \in \mathbb{R}^{3 \times H \times W}$ [S1].
*   **Output:** A set of 3D Gaussians $\mathcal{G}$ and camera poses $\{P_i\}_{i=1}^N$ [S1].

**Data Structures:**
1.  **Image Tokens ($T$):** Extracted from images. $T_i = \text{DINO}(I_i) \in \mathbb{R}^{(HW/p) \times d}$, where $p$ is patch size and $d$ is token dimensionality [S1].
2.  **3D Queries ($Q$):** A fixed set of $Q$ learnable queries [S1]. Each query $q_i$ has a latent embedding and an explicit 3D coordinate $p_i$ [S1].
3.  **Gaussian Set ($\mathcal{G}$):** Defined as $\mathcal{G} = \bigcup_{i=1}^Q \bigcup_{k=1}^K (p_i + \delta_{q_i} + \delta_{g_{ik}}, \Sigma_{ik}, c_{ik}, \alpha_{ik})$, where $\delta_{q_i}$ is query deformation, $\delta_{g_{ik}}$ is local offset, $\Sigma_{ik}$ is covariance, $c_{ik}$ is color, and $\alpha_{ik}$ is opacity [S1].

**Parameters:**
*   $Q = 4096$: Number of learnable 3D queries [S1].
*   $K = 64$: Number of Gaussians spawned per query [S1].
*   $\lambda_d = 0.1$: Weight for scale-invariant rendered-depth loss [S1].
*   $\lambda_c = 0.2$: Weight for backbone camera loss [S1].
*   Total Gaussians: $Q \times K = 262,144$ [S1].

**Algorithm Steps:**

1.  **Image Tokenization:**
    Extract per-frame visual tokens using a DINOv2 backbone:
    $$T_i = \text{DINO}(I_i) \in \mathbb{R}^{(HW/p) \times d}$$
    where $p$ is the patch size and $d$ is the token dimensionality [S1].

2.  **Cross-View Aggregation:**
    Apply an alternating-attention (AA) transformer to aggregate tokens across $N$ views:
    $$\{T^{l+1}_i\} = \text{AA-Transformer}(\{T^l_i\})$$
    where $l$ is the layer index. This alternates between intra-frame and inter-frame attention [S1].

3.  **Geometric Decoding:**
    Decode aggregated tokens into per-frame geometric annotations:
    $$\{P_i, X_i, C_i\} = \text{Decoder}(\{T_i\})$$
    where $P_i \in SE(3)$ is the camera pose, $X_i \in \mathbb{R}^{3 \times H \times W}$ is the local point map, and $C_i \in \mathbb{R}^{H \times W}$ is the confidence map [S1].

4.  **Query Initialization:**
    Initialize $Q$ queries. To address instability from random-only initialization in dense reconstruction [S1]:
    *   Half of the query coordinates are sampled from the predicted non-metric point maps $X_i$ [S1].
    *   The remaining anchors are initialized uniformly in the normalized 3D scene range [S1].
    *   Each query $q_i$ has an initial 3D coordinate $p_i$ and a latent embedding [S1].

5.  **Positional Encoding:**
    *   Convert predicted camera poses $P_i$ into Plücker ray embeddings to serve as positional encodings for image tokens [S1].
    *   Each query uses its 3D coordinate $p_i$ as its positional embedding [S1].

6.  **Query Refinement:**
    Update queries using a 12-layer Query Transformer with decoupled attention. In each layer:
    $$Q = \text{Cross-Attn}(Q, T)$$
    $$Q = \text{Self-Attn}(Q)$$
    This design reduces complexity from $O((Q + NT)^2)$ to $O(QNT + Q^2)$, where $T = HW/p^2$ is the number of tokens per image [S1].

7.  **Gaussian Spawning:**
    For each query $q_i$ at location $p_i$:
    *   Predict deformation $\delta_{q_i}$. The cluster center becomes $p_i + \delta_{q_i}$ [S1].
    *   An MLP decodes $K$ local offsets $\delta_{g_{ik}}$ [S1].
    *   Attribute heads predict opacity $\alpha_{ik}$, scale (via covariance $\Sigma_{ik}$), rotation, and color $c_{ik}$ for each of the $K$ Gaussians [S1].

8.  **Rendering:**
    Render the Gaussian set $\mathcal{G}$ into RGB images $\hat{I}$ and depth maps $\hat{D}$ via differentiable splatting [S1].

9.  **Novel-View Supervision:**
    Supervise renderings of a superset of input views (e.g., 6 renderings for 3 inputs). Held-out target views correct empty holes and discourage reproducing only input-view surfaces [S1].

10. **Staged Training:**
    *   **Stage 1:** Train at $224^2$ resolution for 100 epochs. $L_{rgb}$ includes $L1$ and LPIPS [S1].
    *   **Stage 2:** Fine-tune at $448^2$ for 20 epochs. $L_{rgb}$ includes only $L1$ (LPIPS is omitted to reduce training time) [S1].
    *   The DINOv2 encoder, AA transformer, and point-map head are frozen [S1]. The camera head, Query Transformer, and GS heads are updated [S1].

11. **Total Loss:**
    $$\mathcal{L} = \mathcal{L}_{rgb} + \lambda_d \mathcal{L}_{depth} + \lambda_c \mathcal{L}_{cam}$$
    where $\mathcal{L}_{depth}$ is scale-invariant rendered-depth loss and $\mathcal{L}_{cam}$ is backbone camera loss [S1].

12. **Post Optimization (TTO):**
    Test-time optimization using predicted Gaussians and poses. Render back to input views, compute reconstruction losses, and backpropagate to refine Gaussian parameters [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple

class UniQueR:
    def __init__(self, num_queries: int = 4096, gaussians_per_query: int = 64, 
                 patch_size: int = 14, token_dim: int = 768, num_views: int = 3):
        self.Q = num_queries
        self.K = gaussians_per_query
        self.p = patch_size
        self.d = token_dim
        self.num_views = num_views
        
        # Backbone components (frozen during training)
        self.dino_backbone = DINOv2Backbone() 
        self.aa_transformer = AlternatingAttentionTransformer()
        self.decoder = GeometricDecoder()
        
        # Trainable components
        self.camera_head = CameraPoseHead()
        self.query_transformer = QueryTransformer(num_layers=12, num_queries=num_queries, token_dim=token_dim)
        self.gs_spawner = GaussianSpawner(num_queries=num_queries, gaussians_per_query=gaussians_per_query)
        
        # Loss weights
        self.lambda_d = 0.1
        self.lambda_c = 0.2

    def forward(self, images: torch.Tensor) -> Tuple[List[torch.Tensor], torch.Tensor]:
        N, _, H, W = images.shape
        T = (H * W) // (self.p ** 2)
        
        # 1. Image Tokenization
        tokens = self.dino_backbone(images) # Shape: (N, T, d)
        
        # 2. Cross-View Aggregation
        aggregated_tokens = self.aa_transformer(tokens) # Shape: (N, T, d)
        
        # 3. Geometric Decoding
        poses, point_maps, confidence_maps = self.decoder(aggregated_tokens)
        
        # 4. Query Initialization
        queries = self.initialize_queries(point_maps, H, W)
        
        # 5. Positional Encoding
        plucker_embeddings = self.compute_plucker_embeddings(poses)
        query_positions = queries[:, :3] 
        
        # 6. Query Refinement
        refined_queries = self.query_transformer(queries, aggregated_tokens, plucker_embeddings, query_positions)
        
        # 7. Gaussian Spawning
        gaussians = self.gs_spawner(refined_queries)
        
        return poses, gaussians

    def initialize_queries(self, point_maps: List[torch.Tensor], H: int, W: int) -> torch.Tensor:
        Q = self.Q
        d = self.d
        half_Q = Q // 2
        
        # Sample half from point maps
        flat_points = [pm.reshape(3, -1) for pm in point_maps]
        all_points = torch.cat([fp for fp in flat_points], dim=1).T # (N*H*W, 3)
        
        indices = torch.randint(0, all_points.shape[0], (half_Q,))
        sampled_coords = all_points[indices]
        
        # Initialize remaining queries uniformly in normalized 3D scene range [-1, 1]
        uniform_coords = torch.rand(Q - half_Q, 3) * 2 - 1
        
        coords = torch.cat([sampled_coords, uniform_coords], dim=0) # (Q, 3)
        
        # Initialize latent embeddings (learnable parameters)
        latent_embeddings = torch.randn(Q, d)
        
        queries = torch.cat([coords, latent_embeddings], dim=1)
        return queries

    def compute_plucker_embeddings(self, poses: List[torch.Tensor]) -> torch.Tensor:
        # Convert SE(3) poses to ray origins and directions, then compute Plücker coordinates
        # Plücker coordinates: (origin x direction, direction)
        # Implementation depends on specific pose representation (e.g., rotation matrix R and translation t)
        # For each view, generate rays for each token position
        pass # Sources do not specify exact Plücker encoding implementation details.

    def loss_function(self, rendered_rgb: torch.Tensor, rendered_depth: torch.Tensor, 
                      gt_rgb: torch.Tensor, gt_depth: torch.Tensor, 
                      poses: List[torch.Tensor], gt_poses: List[torch.Tensor],
                      stage: int = 1) -> torch.Tensor:
        # L_rgb
        if stage == 1:
            l1_loss = F.l1_loss(rendered_rgb, gt_rgb)
            lpips_loss = compute_lpips(rendered_rgb, gt_rgb) # Standard perceptual loss
            l_rgb = l1_loss + lpips_loss
        else:
            l_rgb = F.l1_loss(rendered_rgb, gt_rgb)
            
        # L_depth: Scale-invariant depth loss
        l_depth = torch.mean(torch.abs(rendered_depth - gt_depth) / (rendered_depth + gt_depth + 1e-8))
        
        # L_cam: Camera pose loss (e.g., rotation and translation error)
        l_cam = compute_camera_pose_loss(poses, gt_poses) # Standard pose alignment loss
        
        total_loss = l_rgb + self.lambda_d * l_depth + self.lambda_c * l_cam
        return total_loss

    def post_optimization(self, gaussians: torch.Tensor, poses: List[torch.Tensor], 
                          input_images: torch.Tensor) -> torch.Tensor:
        # Render back to input views
        rendered = render_gaussians(gaussians, poses)
        # Compute reconstruction losses
        loss = compute_reconstruction_loss(rendered, input_images)
        # Backpropagate to refine Gaussian parameters
        pass # Sources do not specify exact TTO optimization loop details.

class DINOv2Backbone(nn.Module):
    def forward(self, x):
        # Returns tokens
        pass

class AlternatingAttentionTransformer(nn.Module):
    def forward(self, tokens):
        # Alternates intra-frame and inter-frame attention
        pass

class GeometricDecoder(nn.Module):
    def forward(self, tokens):
        # Returns poses, point maps, confidence maps
        pass

class CameraPoseHead(nn.Module):
    def forward(self, tokens):
        pass

class QueryTransformer(nn.Module):
    def __init__(self, num_layers, num_queries, token_dim):
        super().__init__()
        self.layers = nn.ModuleList([
            QueryTransformerLayer(num_queries, token_dim) for _ in range(num_layers)
        ])
    
    def forward(self, queries, tokens, plucker_embeddings, query_positions):
        for layer in self.layers:
            queries = layer(queries, tokens, plucker_embeddings, query_positions)
        return queries

class QueryTransformerLayer(nn.Module):
    def __init__(self, num_queries, token_dim):
        super().__init__()
        self.cross_attn = CrossAttention(num_queries, token_dim)
        self.self_attn = SelfAttention(num_queries)
    
    def forward(self, queries, tokens, plucker_embeddings, query_positions):
        # Cross-Attn(Q, T)
        queries = self.cross_attn(queries, tokens, plucker_embeddings, query_positions)
        # Self-Attn(Q)
        queries = self.self_attn(queries, query_positions)
        return queries

class CrossAttention(nn.Module):
    def __init__(self, num_queries, token_dim):
        super().__init__()
        # Implementation of cross attention between queries and image tokens
        pass

class SelfAttention(nn.Module):
    def __init__(self, num_queries):
        super().__init__()
        # Implementation of self attention among queries
        pass

class GaussianSpawner(nn.Module):
    def __init__(self, num_queries, gaussians_per_query):
        super().__init__()
        self.num_queries = num_queries
        self.K = gaussians_per_query
        # MLP for local offsets
        self.offset_mlp = nn.Sequential(
            nn.Linear(768, 512),
            nn.ReLU(),
            nn.Linear(512, 3 * gaussians_per_query) # 3 coords per gaussian
        )
        # Attribute heads
        self.opacity_head = nn.Linear(768, gaussians_per_query)
        self.scale_head = nn.Linear(768, 3 * gaussians_per_query)
        self.rotation_head = nn.Linear(768, 4 * gaussians_per_query) # Quaternions
        self.color_head = nn.Linear(768, 3 * gaussians_per_query)
        
    def forward(self, queries):
        # queries: (Q, 3 + d)
        latent = queries[:, 3:] # (Q, d)
        coords = queries[:, :3] # (Q, 3)
        
        # Predict deformation
        deformation = nn.Linear(768, 3)(latent) # (Q, 3)
        centers = coords + deformation
        
        # Predict local offsets
        offsets = self.offset_mlp(latent).reshape(self.num_queries, self.K, 3)
        
        # Predict attributes
        opacities = torch.sigmoid(self.opacity_head(latent))
        scales = torch.exp(self.scale_head(latent)).reshape(self.num_queries, self.K, 3)
        rotations = torch.nn.functional.normalize(self.rotation_head(latent)).reshape(self.num_queries, self.K, 4)
        colors = torch.sigmoid(self.color_head(latent)).reshape(self.num_queries, self.K, 3)
        
        # Final Gaussian centers
        final_centers = centers.unsqueeze(1) + offsets
        
        return {
            'centers': final_centers,
            'scales': scales,
            'rotations': rotations,
            'colors': colors,
            'opacities': opacities
        }
```

## Operating characteristics
*   **Time Complexity:** The decoupled attention design reduces theoretical attention complexity from $O((Q + NT)^2)$ to $O(QNT + Q^2)$, where $T = HW/p^2$ is the number of tokens per image [S1].
*   **Memory Complexity:** The decoupled attention yields substantial memory savings compared to full self-attention, enabling scaling to high-resolution images and more queries [S1].
*   **Performance:** On Mip-NeRF 360 with 3 views, UniQueR achieves PSNR 22.70, SSIM 0.660, LPIPS 0.261, and inference time 0.416s on A100 [S1]. On RealEstate10K with 2 input views, it achieves PSNR 20.50, SSIM 0.672, LPIPS 0.196 [S1].
*   **Model Size:** UniQueR has 502.31M trainable parameters; frozen backbone has 890.99M parameters (1.393B total) [S1].
*   **Strengths:** Fast inference, high-fidelity reconstructions at low computational cost, handles unposed images, decoupled attention enables high-resolution input [S1].
*   **Limitations:** Random-only query initialization is unstable without geometric priors; LPIPS is omitted in Stage 2 to reduce training time, potentially affecting perceptual quality [S1].
*   **When to use:** When fast, feedforward 3D reconstruction from unposed images is required, especially with high-resolution inputs [S1].
*   **When not to use:** When ground-truth 3D boxes are available for direct supervision (other methods may be more stable), or when extremely low latency is not a priority and iterative optimization is acceptable [S1].

## Background
UniQueR was proposed by C. Peng et al. in the paper "UniQueR: Unified Query-Based Feedforward 3D Reconstruction" [S1]. It builds on the principles of feedforward reconstruction models like VGGT [S1] and Pi3 [S1], which predict camera poses and point maps. It addresses the instability of random query initialization in dense reconstruction settings by using hybrid initialization from predicted point maps [S1]. It is used for novel-view synthesis on datasets like Mip-NeRF 360, VR-NeRF, and RealEstate10K [S1].

## Sources
[S1] UniQueR: Unified Query-Based Feedforward 3D Reconstruction, https://doi.org/10.1007/978-3-032-37032-7_20, fetched 2026-10-30

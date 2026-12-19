# GS-LRM
Also called: 3D Gaussian Splatting with Transformer-based Parameterization, GS-LRM Transformer Architecture, Large Reconstruction Model for 3D Gaussian Splatting

## Overview
GS-LRM is a feed-forward large reconstruction model that predicts high-quality 3D Gaussian Splatting (3DGS) primitives directly from 2–4 posed sparse images in approximately 0.23 seconds on a single A100 GPU [S2]. It solves the problem of efficient, high-fidelity sparse-view reconstruction for both object and scene captures by predicting per-pixel Gaussians, thereby avoiding the iterative optimization required by traditional 3DGS [S2]. Unlike previous Large Reconstruction Models (LRMs) that rely on fixed-resolution triplanes, GS-LRM scales with input resolution, handling large variations in scene complexity and scale [S2]. It differs from epipolar-based methods like [Epipolar 3D Gaussian Splatting](6070-epipolar-3d-gaussian-splatting.md) by using a straightforward transformer with self-attention to aggregate context from all intra-view and inter-view pixels, rather than restricting aggregation to epipolar lines [S2]. Builds on [Transformer-based Reconstruction](1794-transformer-based-reconstruction.md).

## How it works
**Inputs and Outputs:**
*   **Inputs:** $N$ multi-view images $I_i \in \mathbb{R}^{H \times W \times 3}$ and their camera intrinsic and extrinsic parameters [S2].
*   **Outputs:** A merged list of 3D Gaussian parameters for all $N$ views: position ($xyz$), color ($rgb$), scale ($scaling$), rotation ($rotation$), and opacity ($opacity$) [S2].

**Data Structures and Layout:**
The model processes tokens through a transformer backbone [S2].
*   **Patch Tokens:** After patchification, tokens have dimension $d=1024$ [S2].
*   **Transformer Output:** Tokens are decoded into 12 channels per pixel ($q=12$) [S2].
*   **Gaussian Parameter Layout (12 channels):**
    1.  Distance/Depth ($t$): 1 channel.
    2.  RGB Color: 3 channels.
    3.  Scale: 3 channels.
    4.  Rotation (Quaternion): 4 channels.
    5.  Opacity: 1 channel [S2].

**Numbered Steps:**

1.  **Ray Computation:** Compute ray origins $o$ and directions $d$ from camera parameters. Compute Plücker coordinates $P = [o, o \times d]$ [S2].
2.  **Tokenization:** Concatenate RGB images and Plücker coordinates channel-wise to form a 9-channel tensor $X_{in} = [I_i, P_i] \in \mathbb{R}^{H \times W \times 9}$ [S2].
3.  **Patchification:** Downsample spatial dimensions by a factor of $p=8$ using a convolution with kernel size 8 and stride 8 [S2]. This produces patch tokens $T_{ij} \in \mathbb{R}^d$ where $d=1024$ [S2]. The number of tokens per image is $HW/p^2$ [S2].
    $$ \{T_{ij}\}_{j=1,2,...,HW/p^2} = \text{Linear}(\text{Patchify}_p(\text{Concat}(I_i, P_i))) $$
    No positional embeddings are used, as Plücker coordinates naturally encode spatial information [S2].
4.  **Flattening:** Flatten the batch, view, and spatial dimensions into a single sequence of length $L = N \cdot (H/p) \cdot (W/p)$ [S2].
5.  **Transformer Encoding:** Process the sequence through $L=24$ transformer blocks [S2]. Each block uses Pre-Layer Normalization, Multi-Head Self-Attention (16 heads), and an MLP (hidden dim 4096, GeLU activation) with residual connections [S2].
    $$ \{T_{ij}\}^0 = \{T_{ij}\}, \quad \{T_{ij}\}^l = \text{TransformerBlock}^l(\{T_{ij}\}^{l-1}), \quad l=1,2,..., L $$
6.  **Reshaping:** Restore the batch, view, and downsampled spatial dimensions $[B, N, H/8, W/8, 1024]$ [S2].
7.  **Unpatchification:** Upsample spatial dimensions by a factor of 8 using a transposed convolution (kernel 8, stride 8) to produce 12 channels per pixel [S2].
8.  **Merging:** Flatten view and spatial dimensions to merge all Gaussians into a single list of shape $[B, N \cdot H \cdot W, 12]$ [S2].
9.  **Splitting:** Split the 12 channels into distance (1), RGB (3), scale (3), rotation (4), and opacity (1) [S2].
10. **Parameterization:** Transform raw outputs to valid physical ranges [S2]:
    *   **Distance to XYZ:** Convert predicted distance $t$ to 3D coordinates using ray origin $o$, direction $d$, and depth bounds $near, far$:
        $$ w = \sigma(t) $$
        $$ xyz = o + d \cdot (near \cdot (1 - w) + far \cdot w) $$
        where $\sigma$ is the sigmoid function [S2].
    *   **Scale:** Apply exponential activation with a bias of -2.3 and clip maximum to 0.3 to prevent degenerate line-shaped Gaussians:
        $$ \mathrm{scale} = \min \{\exp (\mathbf {G}_\mathrm {scale} - 2.3), 0.3\} $$
    *   **Rotation:** L2-normalize the quaternion output:
        $$ \mathrm{rotation} = \frac{\mathbf {G}_\mathrm {rotation}}{\|\mathbf {G}_\mathrm {rotation}\|_2} $$
    *   **Opacity:** Apply sigmoid activation with a bias of -2.0:
        $$ \mathrm{opacity} = \sigma (\mathbf {G}_{\mathrm {opacity}} - 2.0) $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def gs_lrm(images: torch.Tensor, rays_o: torch.Tensor, rays_d: torch.Tensor, near: float, far: float) -> dict:
    """
    GS-LRM inference.
    Args:
        images: [B, N, H, W, 3] RGB images
        rays_o: [B, N, H, W, 3] Ray origins
        rays_d: [B, N, H, W, 3] Ray directions
        near: float Near plane distance
        far: float Far plane distance
    Returns:
        dict with keys: xyz, rgb, scale, rotation, opacity
    """
    # 1. Tokenize: Concatenate RGB with Plücker coordinates (origin, cross(origin, dir))
    cross = torch.cross(rays_o, rays_d, dim=-1)
    x = torch.cat([images, rays_o, cross], dim=-1)  # [B, N, H, W, 9]

    # 2. Patchify: Conv kernel=8, stride=8 -> [B, N, H/8, W/8, 1024]
    # Note: In practice, Einops/Linear is used to avoid CUDNN kernel shaping constraints,
    # but conceptually equivalent to conv/deconv [S2].
    B, N, H, W, _ = x.shape
    patchify_weight = torch.nn.Parameter(torch.randn(1024, 9, 8, 8))
    x = F.conv2d(x.permute(0, 1, 4, 2, 3).reshape(-1, 9, H, W),
                 weight=patchify_weight, bias=None, stride=8)
    x = x.reshape(B, N, 1024, H // 8, W // 8)
    x = x.permute(0, 1, 3, 4, 2)

    # 3. Flatten spatial and view dims -> [B, N*H/8*W/8, 1024]
    H8, W8 = x.shape[2], x.shape[3]
    x = x.reshape(B, -1, 1024)

    # 4. Transformer encoding (24 Pre-LN blocks, MHA 16 heads, MLP 4096)
    # No bias terms in Linear or LayerNorm layers [S2]
    mha = torch.nn.MultiheadAttention(1024, 16, batch_first=True)
    mlp1 = torch.nn.Linear(1024, 4096)
    mlp2 = torch.nn.Linear(4096, 1024)
    for _ in range(24):
        x_norm = F.layer_norm(x, x.shape[-1:])
        attn_out, _ = mha(x_norm, x_norm, x_norm)
        x = x + attn_out
        x_mlp = F.layer_norm(x, x.shape[-1:])
        x = x + mlp2(F.gelu(mlp1(x_mlp)))

    # 5. Reshape back -> [B, N, H/8, W/8, 1024]
    x = x.reshape(B, N, H8, W8, 1024)

    # 6. Unpatchify: Transposed conv kernel=8, stride=8 -> [B, N, H, W, 12]
    unpatchify_weight = torch.nn.Parameter(torch.randn(12, 1024, 8, 8))
    x = F.conv_transpose2d(x.permute(0, 1, 4, 2, 3).reshape(-1, 1024, H8, W8),
                           weight=unpatchify_weight, bias=None, stride=8)
    x = x.reshape(B, N, 12, H, W)
    x = x.permute(0, 1, 3, 4, 2)

    # 7. Split and parameterize Gaussian attributes
    dist, rgb, scale, rot, op = torch.split(x, [1, 3, 3, 4, 1], dim=-1)
    
    # Distance to XYZ
    w = torch.sigmoid(dist)
    xyz = rays_o + rays_d * (near * (1 - w) + far * w)
    
    # Scale Clipping: exp(scale - 2.3), max 0.3
    scale = torch.clamp(torch.exp(scale - 2.3), max=0.3)
    
    # Rotation Normalization
    rot = rot / torch.norm(rot, dim=-1, keepdim=True)
    
    # Opacity Sigmoid with bias
    op = torch.sigmoid(op - 2.0)

    return {"xyz": xyz, "rgb": rgb, "scale": scale, "rotation": rot, "opacity": op}
```

**Parameters and Training Details:**
*   **Model Size:** 300M parameters [S2].
*   **Max Token Length:** 16K [S2].
*   **Optimizer:** AdamW ($\beta_1=0.9, \beta_2=0.95$, weight decay 0.05, excluding LayerNorm) [S2].
*   **Learning Rate:** Cosine decay with linear warmup. 2000 steps warmup, peak LR $4 \times 10^{-4}$ for 256-res training; 500 steps warmup, peak LR $1 \times 10^{-4}$ for 512-res finetuning [S2].
*   **Batch Size:** 8 objects/scenes per GPU for 256-res; 2 per GPU for 512-res [S2].
*   **Views:** 4 input + 4 novel supervision views for objects; 2 input + 6 novel supervision views for scenes [S2].
*   **Loss:** $\lambda=0.5$ balancing MSE and Perceptual loss [S2].
*   **Precision:** BF16 mixed-precision training [S2].

**Edge Cases and Pitfalls:**
*   **Degenerate Gaussians:** Large Gaussian scales can cause degeneration into long lines, spreading gradients to multiple pixels and hurting training stability [S2].
*   **Positional Embeddings:** Not used because Plücker coordinates vary across pixels and views, naturally serving as spatial embeddings [S2].
*   **Implementation Constraints:** CUDNN kernel shaping constraints require using Einops and Linear layers for patchify/unpatchify instead of conv/deconv, though they are conceptually equivalent [S2].

## Subtopics

### [Large 4D Gaussian Model (L4GM)](5704-large-4d-gaussian-model-l4gm.md)
L4GM is a feed-forward 4D large reconstruction model that generates per-frame 3D Gaussian Splatting (3DGS) representations from a single-view video input in approximately one second. It utilizes temporal self-attention to upsample the output to higher frame rates for temporal smoothness. Built on LGM, it differs from iterative optimization methods by performing inference in a single forward pass.

### [VolSplat](7674-volsplat.md)
VolSplat is a multi-view feed-forward framework for 3D Gaussian Splatting (3DGS) that replaces pixel-aligned Gaussian prediction with voxel-aligned prediction. It directly regresses 3D Gaussian primitives from a predicted 3D voxel grid, overcoming the alignment errors and view-biased density distributions inherent in pixel-aligned methods. By aggregating multi-view features into a shared 3D voxel container, it decouples feature fusion from camera view frustums, enabling adaptive density control based on scene complexity and robust multi-view consistency.

### [Sequential Gaussian Attribute Decoding](16432-sequential-gaussian-attribute-decoding.md)
Sequential Gaussian Attribute Decoding estimates 3D Gaussian Splatting attributes (color, opacity, rotation, scale, position offset) from tri-plane features by processing them in a fixed order rather than in parallel. It solves the problem of high degrees of freedom in joint attribute prediction by creating dependencies between attributes, allowing each decoder to specialize based on prior information. It differs from parallel decoders (e.g., HUGS [21]) which compute all attributes simultaneously.

### [Gaussian Decoding from Scene Tokens](17342-gaussian-decoding-from-scene-tokens.md)
Gaussian Decoding from Scene Tokens maps learned scene tokens into a set of freely placed 3D Gaussian primitives, allowing each token to represent a surface region with variable spatial extent and complexity. It differs from standard Gaussian Splatting by decoupling Gaussian center prediction from fixed ray intersections, enabling the decoder to place Gaussians anywhere in 3D space rather than anchoring them to specific rays. This approach builds on [3D Gaussian Splatting with Transformer-based Parameterization](6072-3d-gaussian-splatting-with-transformer-based-parameterizatio.md) by introducing a fusion stage that integrates geometry and appearance information before decoding.

### [Gaussian Parameterization and Initialization](19070-gaussian-parameterization-and-initialization.md)
This method defines the decoding strategy and data preprocessing required to transform raw transformer output tokens into valid 3D Gaussian parameters for the GS-LRM architecture. It maps unconstrained neural network outputs to physically meaningful Gaussian attributes while ensuring training stability through specific bias offsets and normalization constraints.

## Operating characteristics
*   **Time Complexity:** Inference is fast, taking approximately 0.23 seconds on a single A100 GPU [S2].
*   **Memory Complexity:** The model has 300M parameters [S2]. Training uses BF16 mixed precision, gradient checkpointing, and deferred backpropagation for rendering to save GPU memory [S2].
*   **Measured Performance:** Outperforms previous methods by 4dB PSNR for objects and 2.2dB PSNR for scenes [S2].
*   **Scaling:** The number of Gaussians scales with input resolution ($N \cdot H \cdot W$), unlike fixed-resolution triplane methods [S2].
*   **Strengths:** Handles both object and scene captures; scalable to high resolutions; feed-forward (no iterative optimization); sharp details and fewer floaters compared to triplane-based LRMs [S2].
*   **Limitations:** Requires posed input images (known camera parameters); performance depends on the quality and number of input views (2-4 views) [S2].

## Background
GS-LRM was proposed by Kai Zhang, Sai Bi, Hao Tan, Yuanbo Xiangli, Nanxuan Zhao, Kalyan Sunkavalli, and Zexiang Xu from Adobe Research and Cornell University [S2]. It was published in 2024 [S2]. The model is trained on Objaverse for object reconstruction and RealEstate10K for scene reconstruction [S2]. It builds upon the principles of 3D Gaussian Splatting [30] and Large Reconstruction Models (LRMs) [27, 32, 63, 68], extending them to handle scenes with large variations in scale and complexity by predicting per-pixel Gaussians [S2].

## Sources
[S1] From Volume Rendering to 3D Gaussian Splatting: Theory and Applications, https://doi.org/10.1109/sibgrapi67909.2025.11223276, fetched 2026-10-26
[S2] GS-LRM: Large Reconstruction Model for 3D Gaussian Splatting, https://doi.org/10.1007/978-3-031-72670-5_1, fetched 2026-10-26
[S3] From Volume Rendering to 3D Gaussian Splatting, https://www.visgraf.impa.br/Data/RefBib/PS_PDF/tutorial-sib2025/tutorial-sib2025.pdf, fetched 2026-10-28 (unofficial)

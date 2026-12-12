# GS-LRM
Also called: GS-LRM Transformer Architecture, Large Reconstruction Model for 3D Gaussian Splatting

## Overview
GS-LRM is a scalable, feed-forward large reconstruction model that predicts high-quality 3D Gaussian Splatting (3DGS) primitives from 2–4 posed sparse images in approximately 0.23 seconds on a single A100 GPU [S1]. It solves the problem of sparse-view 3D reconstruction by mapping multi-view image tokens directly to per-pixel Gaussian parameters via a transformer, enabling differentiable rendering for view synthesis [S1]. Unlike previous Large Reconstruction Models (LRMs) that rely on fixed-resolution implicit representations like triplanes, GS-LRM predicts per-pixel Gaussians, allowing it to naturally handle both object captures and scenes with large variations in scale and complexity without resolution bottlenecks [S1]. It differs from siblings like [Flash3D](1481-flash3d.md) and [Large Reconstruction Model (LRM)](5959-large-reconstruction-model-lrm.md) by explicitly outputting 3DGS primitives rather than NeRF or triplane features, and from [Reconstruction-based Generation](11811-reconstruction-based-generation.md) by its specific parameterization and training protocol for Gaussian splatting [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** $N$ multi-view images $\{I_i \in \mathbb{R}^{H \times W \times 3} \mid i = 1, \dots, N\}$ and their camera intrinsic and extrinsic parameters [S1].
*   **Outputs:** A merged list of 3D Gaussian parameters for all pixels across all views: $\{xyz, rgb, scaling, rotation, opacity\}$, totaling $N \cdot H \cdot W$ Gaussians [S1].

**Data Structures:**
*   **Image Tokens:** A sequence of vectors of dimension $d=1024$. The total number of tokens is $N \cdot \frac{H}{p} \cdot \frac{W}{p}$, where $p=8$ is the patch size [S1].
*   **Gaussian Parameters:** Each Gaussian is defined by 12 values: 3 for RGB, 3 for scale, 4 for rotation quaternion, 1 for opacity, and 1 for ray distance [S1].

**Numbered Steps:**

1.  **Ray Generation:** Compute ray origins $o$ and directions $d$ for each pixel from the camera intrinsic and extrinsic parameters [S1].
2.  **Pose Conditioning:** Compute Plücker ray coordinates $P_i$ for each image. This is done by concatenating the ray origin $o$ and the cross product of the origin and direction $cross(o, d)$ [S1].
3.  **Tokenization (Patchify):**
    *   Concatenate the image RGB $I_i$ and Plücker coordinates $P_i$ channel-wise to form a 9-channel feature map per view [S1].
    *   Divide the feature map into non-overlapping patches of size $p \times p$ (where $p=8$) [S1].
    *   Flatten each 2D patch into a 1D vector of length $p^2 \cdot 9 = 576$ [S1].
    *   Map each vector to a token of dimension $d=1024$ using a linear layer (or equivalently, a convolution with kernel 8 and stride 8) [S1].
    *   *Note:* No positional embeddings are used because Plücker coordinates vary across pixels and views, naturally serving as spatial embeddings [S1].
4.  **Sequence Formation:** Flatten the spatial and view dimensions to create a single sequence of tokens of shape $[B, N \cdot \frac{H}{p} \cdot \frac{W}{p}, d]$ [S1].
5.  **Transformer Encoding:**
    *   Apply Pre-Layer Normalization (LN) to the input tokens [S1].
    *   Pass the tokens through $L=24$ transformer blocks [S1].
    *   Each block consists of Multi-Head Self-Attention (16 heads) and a two-layered MLP (hidden dimension 4096, GeLU activation) [S1].
    *   Both layers use residual connections [S1].
6.  **Reshaping:** Reshape the output tokens back to $[B, N, \frac{H}{p}, \frac{W}{p}, d]$ [S1].
7.  **Decoding (Unpatchify):**
    *   Apply Pre-Layer Normalization (LN) [S1].
    *   Map the tokens to 12 channels using a linear layer (or equivalently, a transposed convolution with kernel 8 and stride 8) [S1].
    *   This results in a tensor of shape $[B, N, H, W, 12]$, where each pixel corresponds to one 3D Gaussian [S1].
8.  **Merging:** Flatten the view and spatial dimensions to merge all Gaussians into a single list of shape $[B, N \cdot H \cdot W, 12]$ [S1].
9.  **Splitting:** Split the 12-channel tensor into five components: distance (1), RGB (3), scaling (3), rotation (4), and opacity (1) [S1].
10. **Parameterization:**
    *   **Distance to XYZ:** Convert the predicted distance $t$ to 3D coordinates using ray origins $o$ and directions $d$. The distance is bounded by near and far planes using a sigmoid activation $w = \sigma(t)$:
        $$xyz = o + d \cdot (near \cdot (1 - w) + far \cdot w)$$
        where $\sigma(x) = \frac{1}{1 + \exp(-x)}$ [S1].
    *   **Scale:** Apply exponential activation with a bias offset and clip the maximum value:
        $$\mathrm{scale} = \min \{\exp (\mathbf {G}_\mathrm {scale} - 2.3), 0.3\}$$
        where $\mathbf {G}_\mathrm {scale}$ is the raw output [S1].
    *   **Rotation:** Normalize the predicted quaternion vector to unit length:
        $$\mathrm{rotation} = \frac{\mathbf {G}_\mathrm {rotation}}{\|\mathbf {G}_\mathrm {rotation}\|_2}$$
        [S1].
    *   **Opacity:** Apply sigmoid activation with a bias offset:
        $$\mathrm{opacity} = \sigma (\mathbf {G}_{\mathrm {opacity}} - 2.0)$$
        [S1].
    *   **RGB:** Directly interpret the model output as RGB values [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def gs_lrm(images: torch.Tensor, extrinsics: torch.Tensor, intrinsics: torch.Tensor, near: float, far: float) -> dict:
    """
    GS-LRM reconstruction pipeline.
    images: [B, N, H, W, 3]
    extrinsics: [B, N, 4, 4]
    intrinsics: [B, N, 4] (assuming standard pinhole model encoding)
    near, far: float
    """
    # 1. Ray Generation
    # [G] Standard ray generation from camera extrinsics and intrinsics.
    # Returns rays_o: [B, N, H, W, 3], rays_d: [B, N, H, W, 3]
    rays_o, rays_d = rays_from_camera(extrinsics, intrinsics)

    # 2. Pose Conditioning
    # Cross product of origin and direction
    cross_prod = torch.cross(rays_o, rays_d, dim=-1)
    # Concatenate RGB, origin, cross(origin, dir) -> 9 channels
    x = torch.cat([images, rays_o, cross_prod], dim=-1)  # [B, N, H, W, 9]

    # 3. Patchify
    # Conv kernel=8, stride=8, no bias. Output dim d=1024.
    # [G] Using conv2d for patchify as per source note on conceptual equivalence.
    B, N, H, W, C = x.shape
    x = x.permute(0, 1, 4, 2, 3).reshape(-1, C, H, W)  # [B*N, 9, H, W]
    # Initialize weight for demonstration; in practice loaded from model
    patchify_weight = torch.nn.Parameter(torch.randn(1024, 9, 8, 8))
    x = F.conv2d(x, patchify_weight, stride=8)  # [B*N, 1024, H/8, W/8]
    x = x.reshape(B, N, 1024, H//8, W//8)
    x = x.permute(0, 1, 3, 4, 2)  # [B, N, H/8, W/8, 1024]

    # 4. Flatten
    B, N, H8, W8, D = x.shape
    x = x.reshape(B, -1, D)  # [B, N*H8*W8, 1024]

    # 5. Transformer Encoding
    # Pre-LN
    x = F.layer_norm(x, (D,))
    # 24 Transformer Blocks
    for _ in range(24):
        # Self-Attention (16 heads)
        # [G] Standard MHA implementation.
        attn_out = multi_head_attention(x, num_heads=16)
        x = x + attn_out
        x = F.layer_norm(x, (D,))
        # MLP (Hidden 4096, GeLU)
        mlp_out = F.gelu(torch.nn.Linear(D, 4096)(x))
        mlp_out = torch.nn.Linear(4096, D)(mlp_out)
        x = x + mlp_out

    # 6. Reshape back
    x = x.reshape(B, N, H8, W8, D)

    # 7. Unpatchify
    # Pre-LN
    x = F.layer_norm(x, (D,))
    # Transposed Conv kernel=8, stride=8, no bias. Output dim 12.
    x = x.permute(0, 1, 4, 2, 3).reshape(-1, D, H8, W8)  # [B*N, 1024, H/8, W/8]
    unpatchify_weight = torch.nn.Parameter(torch.randn(12, 1024, 8, 8))
    x = F.conv_transpose2d(x, unpatchify_weight, stride=8)  # [B*N, 12, H, W]
    x = x.reshape(B, N, 12, H, W)
    x = x.permute(0, 1, 3, 4, 2)  # [B, N, H, W, 12]

    # 8. Merge
    x = x.reshape(B, -1, 12)  # [B, N*H*W, 12]

    # 9. Split
    distance, rgb, scaling, rotation, opacity = torch.split(x, [1, 3, 3, 4, 1], dim=-1)

    # 10. Parameterization
    # Distance to XYZ
    w = torch.sigmoid(distance)
    xyz = rays_o + rays_d * (near * (1 - w) + far * w)

    # Scale
    scaling = torch.exp(scaling - 2.3)
    scaling = torch.clamp(scaling, max=0.3)

    # Rotation
    rotation = rotation / torch.norm(rotation, dim=-1, keepdim=True)

    # Opacity
    opacity = torch.sigmoid(opacity - 2.0)

    return {
        "xyz": xyz,
        "rgb": rgb,
        "scaling": scaling,
        "rotation": rotation,
        "opacity": opacity
    }

def multi_head_attention(x, num_heads):
    # [G] Standard Multi-Head Attention implementation.
    # x: [B, L, D]
    # Returns: [B, L, D]
    B, L, D = x.shape
    head_dim = D // num_heads
    q = torch.nn.Linear(D, D)(x)
    k = torch.nn.Linear(D, D)(x)
    v = torch.nn.Linear(D, D)(x)
    q = q.view(B, L, num_heads, head_dim).transpose(1, 2)
    k = k.view(B, L, num_heads, head_dim).transpose(1, 2)
    v = v.view(B, L, num_heads, head_dim).transpose(1, 2)
    attn = F.scaled_dot_product_attention(q, k, v)
    attn = attn.transpose(1, 2).contiguous().view(B, L, D)
    out = torch.nn.Linear(D, D)(attn)
    return out

def rays_from_camera(extrinsics, intrinsics):
    # [G] Standard ray generation from camera parameters.
    # Returns rays_o: [B, N, H, W, 3], rays_d: [B, N, H, W, 3]
    pass
```

**Parameters:**
*   **Model Size:** 300M parameters [S1].
*   **Transformer Depth:** 24 layers [S1].
*   **Hidden Dimension:** 1024 [S1].
*   **Attention Heads:** 16 [S1].
*   **MLP Hidden Dimension:** 4096 [S1].
*   **Patch Size:** $8 \times 8$ [S1].
*   **Max Token Length:** 16K [S1].
*   **Optimizer:** AdamW ($\beta_1=0.9, \beta_2=0.95$, weight decay 0.05, except for LayerNorm) [S1].
*   **Learning Rate:** Cosine decay with linear warmup. 2000 steps warmup, peak LR $4 \times 10^{-4}$ for 256-res training; 500 steps warmup, peak LR $1 \times 10^{-4}$ for 512-res finetuning [S1].
*   **Batch Size:** 8 objects/scenes per GPU for 256-res; 2 objects/scenes per GPU for 512-res [S1].
*   **Views:** 4 input + 4 novel supervision views for objects; 2 input + 6 novel supervision views for scenes [S1].
*   **Loss:** $\lambda=0.5$ balancing MSE and Perceptual loss [S1].
*   **Precision:** BF16 mixed-precision [S1].

**Edge Cases and Pitfalls:**
*   **Degenerate Gaussians:** Large Gaussian scales can cause degeneration into long lines, spreading gradients to multiple pixels and hurting training stability. This is handled by clipping the scale to a maximum of 0.3 [S1].
*   **CUDNN Constraints:** CUDNN kernel shaping constraints require using Einops and Linear layers for patchify/unpatchify in implementation, though they are conceptually equivalent to conv/deconv [S1].
*   **Positional Embeddings:** Not used, as Plücker coordinates provide spatial distinction [S1].

## Subtopics

### [Large 4D Gaussian Model (L4GM)](5704-large-4d-gaussian-model-l4gm.md)
L4GM is a feed-forward 4D large reconstruction model that generates per-frame 3D Gaussian Splatting (3DGS) representations from a single-view video input in approximately one second. It utilizes temporal self-attention to upsample the output to higher frame rates for temporal smoothness. Built on LGM, it differs from iterative optimization methods by performing inference in a single forward pass.

### [Gaussian Parameterization and Initialization](19070-gaussian-parameterization-and-initialization.md)
This method defines the decoding strategy and data preprocessing required to transform raw transformer output tokens into valid 3D Gaussian parameters for the GS-LRM architecture. It maps unconstrained neural network outputs to physically meaningful Gaussian attributes while ensuring training stability through specific bias offsets and normalization constraints.

## Operating characteristics
*   **Time Complexity:** Inference is fast, taking approximately 0.23 seconds on a single A100 GPU for 2-4 input images [S1]. Training takes ~2 days on 64 A100 (40G VRAM) GPUs for 256-res training (80K iterations), plus 1 additional day for 512-res finetuning (20K iterations) [S1].
*   **Memory Complexity:** Uses Flash-Attention-v2, gradient checkpointing, and deferred backpropagation for rendering to save GPU memory [S1].
*   **Performance:** Outperforms previous methods by 4dB PSNR for objects and 2.2dB PSNR for scenes [S1].
*   **Strengths:** Scalable from object to scene reconstruction; handles large variations in scale and complexity; high-quality sparse-view reconstruction; fast inference [S1].
*   **Limitations:** Requires posed images; number of Gaussians scales with input resolution (unlike fixed-resolution triplanes) [S1].
*   **When to use:** When high-quality sparse-view 3D reconstruction is needed for both objects and scenes with fast inference requirements [S1].

## Background
GS-LRM was proposed by Kai Zhang, Sai Bi, Hao Tan, Yuanbo Xiangli, Nanxuan Zhao, Kalyan Sunkavalli, and Zexiang Xu from Adobe Research and Cornell University [S1]. It was published in 2024 (arXiv:2404.19702v1, 30 Apr 2024) [S1]. The method builds on the principles of Large Reconstruction Models (LRMs) but adapts them to predict explicit 3D Gaussian Splatting primitives instead of implicit NeRF or triplane representations, allowing for better handling of scene complexity and high-frequency details [S1]. It is trained on Objaverse for object reconstruction and RealEstate10K for scene reconstruction [S1].

## Sources
[S1] GS-LRM: Large Reconstruction Model for 3D Gaussian Splatting, https://doi.org/10.1007/978-3-031-72670-5_1, fetched 2026-10-26
[S2] From Volume Rendering to 3D Gaussian Splatting, https://www.visgraf.impa.br/Data/RefBib/PS_PDF/tutorial-sib2025/tutorial-sib2025.pdf, fetched 2026-10-28 (unofficial)

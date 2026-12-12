# Reconstruction-based Generation

Also called: Two-stage Gaussian Generation, Diffusion-guided Gaussian Reconstruction

## Overview
Reconstruction-based Generation decomposes 3D Gaussian Splatting (3DGS) synthesis into two distinct stages: multi-view image generation followed by 3D reconstruction [S1]. Unlike single-pass feed-forward methods that predict Gaussian attributes directly from input tokens, this approach first synthesizes a set of posed 2D views (and optionally depth or camera trajectories) using a pre-trained diffusion model, then treats these views as supervision for a standard multi-view reconstruction network [S1]. This design reuses mature reconstruction pipelines, making system-level engineering straightforward, but inherits the fundamental limitations of the multi-view generator, such as imperfect cross-view consistency [S1].

## How it works
**Inputs and Outputs:**
- **Input:** A text prompt or a single reference image [S1, S2].
- **Output:** A set of 3D Gaussian primitives [S1].

**Data Structures:**
1. **Multi-view Images:** A set of $N$ posed RGB images $\{I_1, \dots, I_N\}$ with corresponding camera poses [S1].
2. **Reconstructor Network:** An asymmetric U-Net or transformer-based decoder that maps 2D features to 3D Gaussian parameters [S2].

**Steps:**
1. **Multi-view Generation:** An off-the-shelf multi-view or video diffusion model synthesizes $N$ posed views from the input prompt [S1, S2].
2. **Feature Extraction:** The generated images are encoded into feature maps [S2].
3. **Gaussian Prediction:** The features are passed through an asymmetric U-Net to predict Gaussian attributes [S2]. The architecture is designed to accept high-resolution inputs while limiting the number of output Gaussians [S2].
4. **Parameterization:** Raw network outputs are converted into valid Gaussian parameters using standard activation functions [G].
5. **Optimization:** The reconstructor treats the generated views as supervision to solve a standard multi-view reconstruction problem [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def reconstruction_based_generation(reference_input: torch.Tensor, prompt: str, num_views: int = 4) -> list:
    """
    Two-stage generation: Diffusion -> Reconstruction.
    reference_input: [B, C, H, W] or None if text-only
    prompt: str
    """
    # Stage 1: Multi-view Generation
    # [Comment: Sources do not specify the exact diffusion model implementation.
    # An off-the-shelf model generates N posed views from the prompt.]
    images, poses = None, None  # External diffusion model call

    # Stage 2: 3D Reconstruction
    # Encode images into features using a standard convolutional encoder
    # [Comment: Specific encoder architecture varies (e.g., ResNet, ViT).]
    features = F.relu(F.conv2d(images.flatten(0, 1), torch.nn.Parameter(torch.randn(256, 3, 3, 3)), stride=2))
    features = features.reshape(images.shape[0], images.shape[1], -1, features.shape[-2], features.shape[-1])

    # Decode features into Gaussian attributes using an asymmetric U-Net
    # The U-Net accepts high-res inputs but limits output Gaussians [S2].
    gaussian_attrs = F.relu(F.conv_transpose2d(features.flatten(0, 1), torch.nn.Parameter(torch.randn(12, 256, 4, 4)), stride=4))
    gaussian_attrs = gaussian_attrs.reshape(images.shape[0], images.shape[1], -1, gaussian_attrs.shape[-2], gaussian_attrs.shape[-1])

    # Parse attributes: depth, scale (3), rotation (4), opacity (1), color (3)
    depth, scale_raw, rot_raw, op_raw, color = torch.split(gaussian_attrs, [1, 3, 4, 1, 3], dim=-1)

    # Convert to 3D positions using depth and camera poses
    # [Comment: Sources do not specify the exact back-projection formula.
    # Standard operation: xyz = depth * (R^T * (K^-1 * [u, v, 1])) + T]
    xyz = depth * poses[..., :3, :3].transpose(-2, -1) @ torch.stack([torch.ones_like(depth), torch.ones_like(depth), torch.ones_like(depth)], dim=-1) + poses[..., :3, 3]

    # Parameterize scales, rotations, and opacities
    scale = torch.exp(scale_raw)
    rot = rot_raw / torch.norm(rot_raw, dim=-1, keepdim=True)
    opacity = torch.sigmoid(op_raw)

    # Return list of Gaussians
    return list(zip(xyz, color, scale, rot, opacity))
```

**Edge Cases and Pitfalls:**
- **Cross-view inconsistency:** The diffusion model may generate views that are not geometrically consistent, leading to noisy or artifact-ridden Gaussians [S1].
- **Janus ambiguity:** Single-image to multi-view generation can suffer from front-back confusion [S1].
- **Texture oversaturation:** Diffusion models may produce overly saturated textures, requiring additional regularizers [S1].

## Subtopics

### LGM (Large Gaussian Model)
Uses off-the-shelf models to generate multi-view images from text or single images, then trains a U-Net-based network to generate 3DGS [S2].

### VividDream
Treats generated views as supervision for a GS reconstructor, leveraging standard multi-view reconstruction pipelines [S1].

### AGG (Augmented Gaussian Generation)
Introduces a hybrid generator that first generates a coarse 3DGS and then upsamples it through a U-Net-based super-resolution module [S2].

### BrightDreamer
Predicts the deviation of a set of fixed anchor points to determine Gaussian centers, rather than predicting point clouds directly [S2].

### GRM (Gaussian Reconstruction Model)
Utilizes existing multi-view generation models to train a pixel-aligned Gaussian representation for faithful 3D generation via a single feed-forward pass [S2].

## Operating characteristics
- **Time Complexity:** High. The two-stage process involves running a diffusion model (minutes to hours per prompt) followed by a reconstruction pass [S1].
- **Memory Complexity:** Moderate. The reconstruction network must handle multi-view inputs, but the number of output Gaussians is limited by the asymmetric U-Net design [S2].
- **Strengths:** Reuses mature reconstruction pipelines; straightforward system-level engineering; can leverage high-quality multi-view diffusion priors [S1].
- **Limitations:** Inherits limitations of the multi-view generator (inconsistency, Janus ambiguity); computationally expensive due to the diffusion stage [S1].
- **When to use:** When high-fidelity texture and geometry are prioritized over speed, and when access to pre-trained multi-view diffusion models is available [S1].

## Background
Reconstruction-based methods emerged as a response to the limitations of single-stage generative models, which often suffer from geometric inconsistencies and artifacts [S1]. By decoupling generation into multi-view synthesis and 3D reconstruction, this approach leverages the strengths of both diffusion models (for high-quality image generation) and multi-view reconstruction techniques (for geometric consistency) [S1]. The method was popularized by works such as LGM, which demonstrated the effectiveness of using off-the-shelf diffusion models to guide Gaussian Splatting generation [S2].

## Sources
[S1] A Survey on 3D Gaussian Splatting, https://doi.org/10.1145/3807511, fetched 2026-10-27
[S2] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26

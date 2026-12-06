# AnySplat Pipeline

Also called: Feed-forward 3D Gaussian Splatting from Unconstrained Views [S1, unofficial]

## Overview
The AnySplat Pipeline is a feed-forward, generalizable reconstruction method that predicts a set of 3D Gaussians directly from uncalibrated input images without requiring per-scene optimization [S1, unofficial]. It jointly predicts Gaussian parameters, depth maps, and camera poses in a single forward pass [S1, unofficial]. Unlike sibling methods that rely on fixed grids or require known intrinsics/extrinsics, AnySplat uses a transformer-based encoder-decoder to output pixel-wise Gaussians that are voxelized for stable rendering [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A tensor of $K$ uncalibrated RGB images with shape $[1, K, 3, 448, 448]$ (batch, views, channels, height, width) [S1, unofficial].
*   **Outputs:** A set of 3D Gaussians $\mathcal{G}$ and predicted camera poses (intrinsic and extrinsic matrices) [S1, unofficial].

**Data Structures:**
The method outputs a list of Gaussian parameters [S1, unofficial]. Each Gaussian $i$ is defined by mean $\mu_i \in \mathbb{R}^3$, scale $\sigma_i$, rotation $r_i$ (quaternion), scale $s_i \in \mathbb{R}^3$, and color $c_i$ [S1, unofficial]. The network also separately outputs a predicted depth map $D$ and camera poses $p$ (intrinsic and extrinsic matrices) [S1, unofficial].

**Steps:**
1.  **Feature Extraction:** Input images are normalized to $[-1, 1]$ and passed through a transformer-based geometry encoder to extract multi-view features [S1, unofficial].
2.  **Parameter Prediction:** Three decoder heads ($F_G, F_D, F_C$) process the encoded features: $F_G$ predicts Gaussian parameters ($\mu, \sigma, r, s, c$), $F_D$ predicts a depth map $D$, and $F_C$ predicts camera poses $p$ [S1, unofficial].
3.  **Gaussian Construction:** The predicted parameters are used to construct pixel-wise 3D Gaussians, where each pixel in the input views corresponds to a Gaussian primitive [S1, unofficial].
4.  **Differentiable Voxelization:** The constructed Gaussians are voxelized into a "pre-voxel" representation using a Differentiable Voxelization module [S1, unofficial].
5.  **Rendering:** Multi-view images and depth maps are rendered from the voxelized Gaussians using a differentiable rasterizer [S1, unofficial].
6.  **Loss Computation:** Rendered images are supervised by an RGB loss against ground truth images [S1, unofficial]. Rendered depth maps, the decoded depth $D$, and the predicted poses $p$ compute geometry losses [S1, unofficial].
7.  **Pseudo-Geometry Supervision:** The geometry losses are supervised by pseudo-geometry priors obtained from a pretrained Vision Geometry Transformer (VGGT) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def anysplat_pipeline(images: torch.Tensor, model) -> tuple:
    """
    Runs the AnySplat inference pipeline.
    
    Args:
        images: Input tensor of shape [1, K, 3, 448, 448] with values in [0, 1].
        model: The trained AnySplat model instance containing the encoder and decoder heads.
        
    Returns:
        gaussians: Predicted 3D Gaussian parameters.
        pred_context_pose: Dictionary containing predicted intrinsic and extrinsic matrices.
    """
    # Normalize images to [-1, 1] as per the source code snippet [S1, unofficial]
    normalized_images = (images + 1.0) * 0.5
    
    # Run inference [S1, unofficial]
    gaussians, pred_context_pose = model.inference(normalized_images)
    
    return gaussians, pred_context_pose

def compute_losses(rendered_images, rendered_depths, gt_images, 
                   pred_depth, pred_poses):
    """
    Computes the total loss for training.
    """
    # RGB Loss: supervised against ground truth images [S1, unofficial]
    rgb_loss = torch.mean(torch.abs(rendered_images - gt_images))
    
    # Geometry Losses: computed from rendered depth maps, decoded depth D, and poses p [S1, unofficial]
    # Supervision is provided by pseudo-geometry priors from pretrained VGGT [S1, unofficial]
    # Note: Exact geometry loss formulas are not provided in the sources.
    geometry_loss = torch.tensor(0.0)  # Not given in the sources.
    
    total_loss = rgb_loss + geometry_loss
    return total_loss
```

**Parameters:**
*   Input resolution: $448 \times 448$ [S1, unofficial].
*   Number of views $K$: Variable, not specified in the sources [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Pseudo-Geometry Dependency:** The quality of geometry supervision depends on the accuracy of the pretrained VGGT model [S1, unofficial].

## Subtopics

### [SubSplat](13524-subsplat.md)
SubSplat is a method for high-resolution novel-view synthesis that resolves the trade-off between network computational cost and rendering fidelity in pixel-aligned 3D Gaussian Splatting. It solves the problem of insufficient Gaussian density and artifacts when using low-resolution backbone inputs by introducing a Sub-pixel Gaussian Reparameterizer (SPGR). Unlike prior methods limited by fixed grids or image-space upsamplers, SubSplat subdivides each grid-anchored primary Gaussian into multiple fine-grained sub-pixel primitives, restoring structural density directly from low-resolution features while maintaining stable network latency.

### [Deformable Radial Kernel (DRK)](13699-deformable-radial-kernel-drk.md)
Deformable Radial Kernel (DRK) Splatting is a 3D scene representation method that replaces the fixed radial symmetry of Gaussian primitives with a flexible planar kernel defined by multiple radial basis functions. It solves the overparameterization and geometric fidelity limitations of Gaussian Splatting by allowing adaptive stretching, rotation, and sharp boundary control, enabling high-fidelity rendering with significantly fewer primitives. Unlike standard 2D Gaussian Splatting, which relies on smooth, elliptical distributions, DRK supports straight edges and sharp corners through L1/L2 norm blending and piecewise edge sharpening.

## Operating characteristics
*   **Strengths:** Does not require camera calibration or per-scene optimization. Can handle uncalibrated, unconstrained views [S1, unofficial].
*   **Limitations:** Relies on the accuracy of the pretrained VGGT for geometry supervision [S1, unofficial].

## Background
AnySplat was introduced by InternRobotics as a feed-forward approach to 3D Gaussian Splatting [S1, unofficial]. It builds on the principles of generalizable reconstruction and differentiable rendering [S1, unofficial]. The method leverages a pretrained Vision Geometry Transformer (VGGT) to provide pseudo-geometry priors, enabling the network to learn geometric consistency without explicit camera calibration [S1, unofficial].

## Sources
[S1] InternRobotics/AnySplat, https://github.com/InternRobotics/AnySplat, fetched 2026-10-27 (unofficial)

# AnySplat Pipeline

Also called: Feed-forward 3D Gaussian Splatting from Unconstrained Views

## Overview
AnySplat is a feed-forward generalizable reconstruction method that predicts 3D Gaussian parameters directly from uncalibrated input images to enable novel-view synthesis [S1, unofficial]. It distinguishes itself from sibling methods by employing a Differentiable Voxelization module to convert pixel-wise Gaussians into a structured pre-voxel representation, supervised by pseudo-geometry priors from a pretrained VGGT model [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of $K$ uncalibrated RGB images with tensor shape $[1, K, 3, 448, 448]$ (batch, views, channels, height, width) [S1, unofficial].
*   **Outputs:** A set of 3D Gaussians (position $\mu$, scale $\sigma$, rotation $r$, scale/opacity $s$, color $c$) and predicted camera poses (extrinsic $p_{ext}$, intrinsic $p_{int}$) [S1, unofficial].

**Data Structures:**
The method constructs pixel-wise 3D Gaussians which are then voxelized [S1, unofficial]. The specific layout of the "pre-voxel 3D Gaussians" is not explicitly defined in the sources beyond being a voxelized representation of the initial pixel-wise set [S1, unofficial].

**Steps:**
1.  **Feature Extraction:** Input images are processed by a transformer-based geometry encoder [S1, unofficial].
2.  **Parameter Prediction:** Three decoder heads ($F_G, F_D, F_C$) predict Gaussian parameters ($\mu, \sigma, r, s, c$) via $F_G$, a depth map $D$ via $F_D$, and camera poses $p$ via $F_C$ [S1, unofficial].
3.  **Gaussian Construction:** The predicted parameters are used to construct a set of pixel-wise 3D Gaussians [S1, unofficial].
4.  **Differentiable Voxelization:** The pixel-wise Gaussians are voxelized into pre-voxel 3D Gaussians using a Differentiable Voxelization module [S1, unofficial].
5.  **Rendering:** Multi-view images and depth maps are rendered from the voxelized Gaussians [S1, unofficial].
6.  **Loss Computation:** Rendered images are compared against ground truth RGB images to compute an RGB loss [S1, unofficial]. Rendered depth maps, decoded depth $D$, and predicted poses $p$ are used to compute geometry losses [S1, unofficial].
7.  **Supervision:** Geometries are supervised by pseudo-geometry priors obtained from a pretrained VGGT model [S1, unofficial].

**Pseudocode:**
The following pseudocode represents the inference pipeline as provided in the source [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torchvision.transforms as T

def inference_pipeline(model, image_paths, device):
    """
    Runs the AnySplat inference pipeline.
    
    Args:
        model: The trained AnySplat model.
        image_paths: List of paths to input images.
        device: PyTorch device.
        
    Returns:
        gaussians: Predicted 3D Gaussian parameters.
        pred_context_pose: Dictionary containing predicted extrinsic and intrinsic camera poses.
    """
    # Load and preprocess images to [-1, 1] range. Standard image processing. [G]
    transform = T.Compose([
        T.Resize((448, 448)),
        T.ToTensor(),
        T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    images = []
    for path in image_paths:
        img = transform(path)
        images.append(img)
    
    # Stack images: [1, K, 3, 448, 448]
    images = torch.stack(images, dim=0).unsqueeze(0).to(device)
    
    # Normalize to [0, 1] for inference as per source code snippet
    normalized_images = (images + 1) * 0.5
    
    # Run inference
    gaussians, pred_context_pose = model.inference(normalized_images)
    
    return gaussians, pred_context_pose
```

**Parameters:**
*   Input resolution: $448 \times 448$ pixels [S1, unofficial].
*   Number of views $K$: Not given in the sources, but the tensor dimension implies a variable number of views [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Uncalibrated Input:** The method accepts uncalibrated images, but accuracy depends on the quality of the pseudo-geometry priors from VGGT [S1, unofficial].

## Subtopics

### [SubSplat](13524-subsplat.md)
SubSplat is a method for high-resolution novel-view synthesis that resolves the trade-off between network computational cost and rendering fidelity in pixel-aligned 3D Gaussian Splatting. It solves the problem of insufficient Gaussian density and artifacts when using low-resolution backbone inputs by introducing a Sub-pixel Gaussian Reparameterizer (SPGR). Unlike prior methods limited by fixed grids or image-space upsamplers, SubSplat subdivides each grid-anchored primary Gaussian into multiple fine-grained sub-pixel primitives, restoring structural density directly from low-resolution features while maintaining stable network latency.

### [Deformable Radial Kernel (DRK)](13699-deformable-radial-kernel-drk.md)
Deformable Radial Kernel (DRK) Splatting is a 3D scene representation method that replaces the fixed radial symmetry of Gaussian primitives with a flexible planar kernel defined by multiple radial basis functions. It solves the overparameterization and geometric fidelity limitations of Gaussian Splatting by allowing adaptive stretching, rotation, and sharp boundary control, enabling high-fidelity rendering with significantly fewer primitives. Unlike standard 2D Gaussian Splatting, which relies on smooth, elliptical distributions, DRK supports straight edges and sharp corners through L1/L2 norm blending and piecewise edge sharpening.

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [S1, unofficial]
*   **Memory Complexity:** Not given in the sources. [S1, unofficial]
*   **Measured Performance:** Not given in the sources. [S1, unofficial]
*   **Strengths:** Handles uncalibrated input images and leverages pretrained VGGT for geometry priors [S1, unofficial].
*   **Limitations:** Relies on an external pretrained model (VGGT) for supervision and specific efficiency metrics are not provided [S1, unofficial].
*   **When to use:** When novel-view synthesis is required from uncalibrated, unconstrained views with access to pretrained geometry priors [S1, unofficial].
*   **When not to use:** When calibrated input is available and simpler pipelines suffice, or when computational resources for VGGT inference are unavailable [S1, unofficial].

## Background
AnySplat is part of the feed-forward generalizable reconstruction family, building on [Feed-forward Generalizable Reconstruction](24518-feed-forward-generalizable-reconstruction.md) [S1, unofficial].

## Sources
[S1] InternRobotics/AnySplat, https://github.com/InternRobotics/AnySplat, fetched 2026-10-27 (unofficial)

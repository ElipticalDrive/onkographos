# AnySplat Pipeline

Also called: Feed-forward 3D Gaussian Splatting from Unconstrained Views

## Overview
AnySplat is a feed-forward generalizable reconstruction method that predicts a set of 3D Gaussians directly from uncalibrated input images without per-scene optimization [S1, unofficial]. It solves the problem of requiring known camera poses and dense multi-view consistency by predicting geometry, appearance, and camera parameters simultaneously via a transformer-based encoder-decoder architecture [S1, unofficial]. Unlike its siblings which often assume calibrated inputs or fixed view configurations, AnySplat operates on unconstrained views, predicting poses and depth alongside Gaussian primitives [S1, unofficial].

## How it works
**Inputs and Outputs:**
The method takes $K$ uncalibrated RGB images as input [S1, unofficial]. The input tensor shape is $[1, K, 3, 448, 448]$ (batch, views, channels, height, width) [S1, unofficial]. The output is a set of 3D Gaussians $\mathcal{G}$ and predicted camera poses [S1, unofficial].

**Data Structures:**
The core data structure is the set of 3D Gaussians, parameterized by mean $\mu$, scale $s$, rotation $r$, and color $c$ [S1, unofficial]. Opacity $\alpha$ is part of the standard Gaussian parameterization but specific prediction details are not explicitly separated in the source [G]. The method also predicts a depth map $D$ and camera poses $p$ (intrinsic and extrinsic) [S1, unofficial].

**Steps:**
1. Input uncalibrated images are processed by a transformer-based geometry encoder to extract features [S1, unofficial].
2. Three decoder heads ($F_G, F_D, F_C$) predict Gaussian parameters ($\mu, s, r, c$), the depth map $D$, and camera poses $p$ [S1, unofficial].
3. The predicted outputs construct a set of pixel-wise 3D Gaussians [S1, unofficial].
4. The pixel-wise Gaussians are voxelized into pre-voxel 3D Gaussians using a Differentiable Voxelization module [S1, unofficial].
5. Multi-view images and depth maps are rendered from the voxelized Gaussians [S1, unofficial].
6. Rendered images are supervised by an RGB loss against ground truth images [S1, unofficial].
7. Rendered depth maps, the decoded depth $D$, and the predicted poses $p$ compute geometry losses [S1, unofficial].
8. Geometries are supervised by pseudo-geometry priors obtained from a pretrained VGGT model [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class AnySplatModel:
    def inference(self, images):
        # Forward pass through transformer encoder and decoder heads (F_G, F_D, F_C)
        # Returns: gaussians (3D Gaussian set), pred_context_pose (dict with 'extrinsic', 'intrinsic')
        pass

def run_inference(images):
    # images shape: [1, K, 3, 448, 448]
    normalized_images = (images + 1) * 0.5
    model = AnySplatModel()  # Trained transformer encoder-decoder
    gaussians, pred_context_pose = model.inference(normalized_images)
    pred_all_extrinsic = pred_context_pose['extrinsic']
    pred_all_intrinsic = pred_context_pose['intrinsic']
    return gaussians, pred_all_extrinsic, pred_all_intrinsic
```

**Parameters:**
- Input resolution: 448x448 pixels [S1, unofficial].
- Number of views $K$: Variable, depends on input [S1, unofficial].

**Edge Cases and Pitfalls:**
- Uncalibrated inputs: The method must handle varying camera intrinsics and extrinsics, which are predicted rather than assumed [S1, unofficial].

## Subtopics

### [SubSplat](13524-subsplat.md)
SubSplat is a method for high-resolution novel-view synthesis that resolves the trade-off between network computational cost and rendering fidelity in pixel-aligned 3D Gaussian Splatting. It solves the problem of insufficient Gaussian density and artifacts when using low-resolution backbone inputs by introducing a Sub-pixel Gaussian Reparameterizer (SPGR). Unlike prior methods limited by fixed grids or image-space upsamplers, SubSplat subdivides each grid-anchored primary Gaussian into multiple fine-grained sub-pixel primitives, restoring structural density directly from low-resolution features while maintaining stable network latency.

### [Deformable Radial Kernel (DRK)](13699-deformable-radial-kernel-drk.md)
Deformable Radial Kernel (DRK) Splatting is a 3D scene representation method that replaces the fixed radial symmetry of Gaussian primitives with a flexible planar kernel defined by multiple radial basis functions. It solves the overparameterization and geometric fidelity limitations of Gaussian Splatting by allowing adaptive stretching, rotation, and sharp boundary control, enabling high-fidelity rendering with significantly fewer primitives. Unlike standard 2D Gaussian Splatting, which relies on smooth, elliptical distributions, DRK supports straight edges and sharp corners through L1/L2 norm blending and piecewise edge sharpening.

## Operating characteristics
- **Time Complexity:** Inference time is constant per scene, as it is a feed-forward pass through the network [S1, unofficial]. Training time depends on the dataset size and the complexity of the VGGT pseudo-supervision [S1, unofficial].
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Handles uncalibrated views; no per-scene optimization required; generalizes to unseen scenes [S1, unofficial].
- **Limitations:** Relies on pseudo-geometry priors from VGGT, which may introduce biases [S1, unofficial].
- **When to use:** When camera poses are unknown or unavailable, and fast reconstruction is needed [S1, unofficial].
- **When not to use:** Not given in the sources.

## Background
AnySplat was introduced by InternRobotics as a feed-forward generalizable reconstruction method for 3D Gaussian Splatting [S1, unofficial]. It leverages a transformer-based encoder and three decoder heads to predict Gaussian parameters, depth, and camera poses simultaneously [S1, unofficial]. The method uses a pretrained VGGT model to provide pseudo-geometry priors for supervision during training, enabling operation without ground-truth camera poses [S1, unofficial].

## Sources
[S1] InternRobotics/AnySplat, https://github.com/InternRobotics/AnySplat, fetched 2026-10-27 (unofficial)

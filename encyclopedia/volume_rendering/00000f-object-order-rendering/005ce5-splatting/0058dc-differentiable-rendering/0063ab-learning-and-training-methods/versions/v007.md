# Learning and Training Methods

Also called: Differentiable Training Strategies, Optimization of Gaussian Splatting

## Overview
This family encompasses the optimization strategies and architectural modifications used to train differentiable volume rendering systems, specifically 3D Gaussian Splatting, from image data [G]. It solves the problem of converging scene representations (Gaussian parameters, neural weights, or camera poses) by propagating gradients from photometric and perceptual losses back through the differentiable rasterizer [G]. It sets itself apart from standard rendering by treating the scene representation as a learnable parameter set updated via gradient descent, distinguishing it from its siblings by covering diverse constraints such as pose-free initialization, multi-view neural fusion, background decoupling, and strict model-size control [G].

## Shared principles
All methods in this family rely on differentiable rendering to compute gradients from the rendered image to the scene parameters (position, covariance, opacity, spherical harmonics) and/or network weights [G]. The rendering process remains differentiable with respect to the scene representation [G]. Loss functions typically combine photometric reconstruction error, such as $\mathcal{L}_{L1}$ or $\mathcal{L}_{MSE}$, with perceptual or structural metrics like $\mathcal{L}_{MS-SSIM}$ or $\mathcal{L}_{LPIPS}$ [G].

## Subtopics

### [Pose-free and Feed-forward Training](6500-pose-free-and-feed-forward-training.md)
This family reconstructs 3D Gaussian Splatting scenes from uncalibrated or sparse image collections without relying on external Structure-from-Motion pipelines [G]. It sets itself apart from traditional 3DGS by eliminating iterative pose estimation, and from feed-forward alternatives by either initializing Gaussians via foundation model priors [InstantSplat](6136-instantsplat.md) or jointly optimizing poses as learnable parameters [Joint Pose Optimization](6888-joint-pose-optimization.md). Builds on [Learning and Training Methods](9068-learning-and-training-methods.md).

### [Point-Based Neural Renderer Architecture](11612-point-based-neural-renderer-architecture.md)
The Point-Based Neural Renderer is a differentiable rendering module that projects a 3D point cloud and camera pose into a 2D feature map by splatting points and blending them via alpha-compositing. It enables end-to-end training by allowing photometric and perceptual loss gradients to propagate back to optimized point attributes and network weights. Unlike methods that rely on a single input image, this architecture requires fusing multiple input views and renders each point cloud individually at target viewpoints before fusion.

### [Background Modeling](12931-background-modeling.md)
Background Modeling addresses static or slowly varying background elements in dynamic scene reconstruction, preventing foreground primitives from absorbing background pixels and causing halos or ghosting. It separates the background from the foreground by modeling it independently, either via a differentiable MLP with spherical harmonics for view-dependent appearance or via a per-camera residual network. This decoupling distinguishes it from sibling methods that integrate background into the primary scene representation [G].

### [Tuning-Free Model-Size Control](18931-tuning-free-model-size-control.md)
Tuning-Free Model-Size Control enforces a strict primitive count budget during 3D Gaussian Splatting training, guaranteeing the final model contains exactly the user-specified number of primitives regardless of scene complexity. Unlike MaskGaussian, which allows model size to vary by up to 7.8x across scenes, this method delivers the exact requested count in every instance by approaching the budget from above and applying a single terminal projection. The resulting models are 2.2× smaller than MaskGaussian and 1.40× faster to render, with paired quality differences bounded to $[-0.076, +0.085]$ dB.

### VS-Splat with GenDen Augmentation
#### definition
- [S1, unofficial] VS-Splat integrated with the GenDen add-on model.
#### number
- [S1, unofficial] On CO3D dataset, VS-Splat + GenDen yields PSNR 22.09, SSIM 0.865, LPIPS 0.208.

### Online Training
#### pitfall
- [S2] The DNS dataset is an exception in online training, where the process is not rendering-bound due to high-latency I/O operations required by out-of-core sampling.
#### number
- [S2] For all datasets except DNS, interactive performance was achieved in online training, with processes being rendering-bound.

## Background
The integration of differentiable rendering with Gaussian Splatting emerged as a solution to the limitations of iterative Structure-from-Motion (SfM) pipelines, which are sensitive to initialization and sparse views [G]. The foundational work on 3D Gaussian Splatting introduced differentiable rasterization, enabling direct optimization of Gaussian parameters [G]. Subsequent developments focused on specific training challenges: pose-free training to handle uncalibrated data [G], neural rendering architectures for multi-view fusion [G], background modeling to reduce artifacts [G], and model size control for efficient deployment [G]. The field continues to evolve with online training capabilities [S2].

## Sources
[S1] VS-Splat: Voxel-Selective feed-forward Gaussian Splatting for end-to-end 3D object reconstruction from sparse-views, https://doi.org/10.48550/arxiv.2609.12343, fetched 2026-10-26 (unofficial)
[S2] Interactive Volume Visualization via Multi-Resolution Hash Encoding ..., https://arxiv.org/abs/2207.11620, fetched 2026-10-26

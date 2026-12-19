# Domain-Specific and Advanced Configurations
## Overview
This family encompasses training configurations tailored to specific domains (e.g., dynamic humans [S1], inverse rendering with PBR [S1]) or advanced optimization techniques (e.g., HDR supervision [S2], personalization [S3, unofficial], and object detection [S1]) that deviate from standard NeRF training. It addresses problems such as computational bottlenecks in parametric model warping [S1], the need for physically based material estimation [S1], and the requirement for high-dynamic-range lighting realism [S2]. It sets itself apart from standard [Training Configuration](2332-training-configuration.md) by introducing domain-specific constraints, physics-based loss terms, and specialized data handling strategies [G].

## Shared principles

## Subtopics

### [Training Objective for Fine Representation](4686-training-objective-for-fine-representation.md)
This method defines the loss configuration for the fine-stage optimization in multi-resolution radiance field training. It addresses the problem of over-regularization during the high-fidelity refinement phase, where strict geometric constraints can hinder the network's ability to capture fine details. It sets itself apart from the coarse stage by retaining the same loss types but applying smaller weights to regularization terms, a modification found to yield slightly better visual quality empirically.

### [PBR-NeRF Joint Optimization](21723-pbr-nerf-joint-optimization.md)
PBR-NeRF Joint Optimization is a three-stage training procedure for inverse rendering that simultaneously recovers geometry, physically based rendering (PBR) materials, and environment illumination from multi-view images. It improves upon the NeILF++ baseline by decoupling geometry initialization from material-illumination estimation, then jointly refining all components using physics-based losses. Unlike standard NeRF training which optimizes only radiance, this method explicitly enforces energy conservation and microfacet BRDF properties, reducing artifacts in incident light fields and enhancing albedo, roughness, and metallicness estimation.

### [H-NeRF Training Configuration](21746-h-nerf-training-configuration.md)
H-NeRF training configuration specifies the hyperparameters, loss weights, and memory constraints required to optimize a Neural Radiance Field (NeRF) for dynamic human subjects using the implicit human model (imGHUM). It distinguishes itself from standard NeRF training by restricting imGHUM warping queries to a 3D bounding box and applying a multi-term loss function to jointly optimize appearance and parametric geometry.

#### NeRF-RPN Training Augmentation and Optimization
- **Step:** Randomly flip input scenes along x and y axes with probability 0.5. Randomly rotate input scenes along z-axis by π/2 with probability 0.5 [S1]. Randomly rotate scenes along z-axis by an angle α ∈ [−π/18, π/18] with probability 0.5 [S1].
- **Parameter:** Optimizer: AdamW with initial learning rate 0.0003 and weight decay 0.001. Loss weight λ = 5.0 for Eq. (3) and λ = 1.0 for Eq. (6) [S1].

#### HDR NeRF Training
- **Definition:** A variant of NeRF trained with 32-bit HDR images to produce 3-channel radiance in linear color space, reconciling the color space difference between NeRF (sRGB) and path tracing (linear) [S2].
- **Step:** Train the NeRF using 32-bit HDR images as ground truth supervision instead of standard 8-bit images [S2].
- **Parameter:** Color depth: 32-bit per channel for HDR NeRF, 8-bit per channel for standard LDR NeRF [S2].
- **Comparison:** HDR NeRF achieves higher lighting realism compared to 8-bit LDR NeRF, as shown in Figure 5 [S2].

#### NeRF Personalization
- **Definition:** A procedure to enhance visual quality for a specific subject or adapt to an unseen identity by fine-tuning the network [S3, unofficial].
- **Step:** 1. Fine-tune network with learning rate $10^{-5}$ for few iterations [S3, unofficial]. 2. Keep weights of multiplicative module frozen [S3, unofficial]. 3. Learn identity and latent codes for the target subject [S3, unofficial].
- **Parameter:** Learning rate for personalization: $10^{-5}$ [S3, unofficial].

## Background
Generic NeRF training assumes static scenes and Lambertian surfaces, which fails for dynamic humans [21746-h-nerf-training-configuration.md], inverse rendering tasks [21723-pbr-nerf-joint-optimization.md], or high-fidelity lighting [S2]. Domain-specific configurations address these limitations by introducing specialized training loops [G]. H-NeRF addresses computational challenges of integrating parametric human models [S1]. PBR-NeRF decouples geometry and material estimation [S1]. HDR NeRF reconciles color space discrepancies for hybrid rendering [S2]. NeRF-RPN introduces object detection-specific augmentations [S1]. NeRF Personalization allows for identity-specific adaptation [S3, unofficial]. The fine representation objective handles trade-offs between global structure and fine details in multi-resolution training [4686-training-objective-for-fine-representation.md].

## Sources
[S1] NeRF-RPN: A general framework for object detection in NeRFs, https://doi.org/10.1109/cvpr52729.2023.02253, fetched 2026-10-26
[S2] Dynamic Mesh-Aware Radiance Fields, https://doi.org/10.1109/iccv51070.2023.00042, fetched 2026-10-26
[S3] MI-NeRF: Learning a Single Face NeRF from Multiple Identities, https://arxiv.org/abs/2403.19920v2, fetched 2026-10-26 (unofficial)

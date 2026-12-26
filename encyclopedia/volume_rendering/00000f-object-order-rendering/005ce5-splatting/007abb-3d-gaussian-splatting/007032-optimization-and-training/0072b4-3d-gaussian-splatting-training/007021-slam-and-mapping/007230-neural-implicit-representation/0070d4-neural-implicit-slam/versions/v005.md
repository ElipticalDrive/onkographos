# Neural Implicit SLAM


## Overview
Neural Implicit SLAM is a simultaneous localization and mapping technique that constructs a continuous 3D scene representation using a neural network $F$ mapping spatial coordinates to scene properties, while simultaneously optimizing camera poses $T_t$ [S1, S3]. It formulates SLAM as a continuous online learning task where cached sampled rays are used to jointly update network weights and poses by minimizing photometric and geometric constraints [S3].

## Shared principles
Builds on [Neural Implicit Representation](22462-neural-implicit-representation.md). The family extends the parent's core mechanism by treating SLAM as a continuous online learning task optimized over cached sampled rays [S3]. For each pixel $\mathbf{x}$, $N$ points are sampled along the camera ray, and $F$ predicts appearance $\mathbf{c}_i$ and geometric properties $g_i$ at each position $\mathbf{p}_i$ [S3]. Rendering aggregates these predictions into rendered color $\tilde{\mathbf{c}}_{\mathbf{x}}$ and depth $\tilde{d}_{\mathbf{x}}$ via weighted sums using a geometric rendering function $G$ [S3]. Optimization jointly updates the network weights and camera poses to minimize photometric constraints $e^p_{\mathbf{x}} = \tilde{\mathbf{c}}_{\mathbf{x}} - \mathbf{c}_{\mathbf{x}}$ and geometric constraints $e^g_{\mathbf{x}} = \tilde{d}_{\mathbf{x}} - d_{\mathbf{x}}$ [S3]. Variants extend this core formulation with hybrid spatial encodings [S1], semantic cross-attention mechanisms [S1], feature-based loop closure [S1, S4], and IMU error correction [S2].

## Subtopics

### [Hybrid Implicit Neural Representation SLAM Sampling & Optimization](23458-hybrid-implicit-neural-representation-slam-sampling-optimiza.md)
Implements a real-time RGB-D SLAM framework that optimizes an implicit neural representation using hybrid spatial encodings (combining dense or hash grids with tri-planes) and a composite loss function. It distinguishes itself from standard neural implicit SLAM by employing ray sampling strategies tailored for distinct tracking and mapping iterations. Choose it when real-time performance and memory efficiency are prioritized over pure neural field training. See [Hybrid Implicit Neural Representation SLAM Sampling & Optimization](23458-hybrid-implicit-neural-representation-slam-sampling-optimiza.md).

### SLAIM
Introduces a coarse-to-fine tracking pipeline and improves photometric bundle adjustment for NeRF-based mapping [S1]. It maintains NeRF’s original volume density formulation while introducing a KL regularization over the ray termination distribution [S1]. Choose it when high-frequency NeRF renderings hinder image alignment. See [SLAIM](link).

### SNI-SLAM
A dense NeRF-based RGB-D SLAM system for accurate real-time 3D semantic mapping [S1]. It distinguishes itself by introducing a hierarchical semantic encoding and cross-attention mechanism to enable mutual reinforcement between appearance, geometry, and semantics modalities [S1]. Choose it when semantic consistency across multi-view appearances is required. See [SNI-SLAM](link).

### KN-SLAM
A NeRF-based SLAM method that integrates local feature correspondences for coarse pose initialization and joint optimization [S1]. It distinguishes itself by using global image features and local matches for explicit loop detection, followed by pose graph optimization [S1]. Choose it when explicit loop detection and global refinement are needed. See [KN-SLAM](link).

### VI-NeRF-SLAM
Merges traditional SLAM method benefits with NeRF mapping to facilitate immediate, dense 3D scene reconstruction online without prior training [S2]. It distinguishes itself by estimating pixel depth and pose based on constraints in reprojecting feature points, and includes dynamic error correction for IMUs [S2]. Choose it for grayscale or IMU-assisted scenarios requiring online reconstruction. See [VI-NeRF-SLAM](link).

### NeRF-SLAM Problem Formulation
Defines the task as a continuous online learning problem where a stream of synchronized RGB-D input frames is processed to optimize a neural implicit function $F$ and camera pose $T_t$ using cached sampled rays [S3]. It distinguishes itself by formalizing the weight calculation $w_i = G(F_{geo}(\mathbf{p}_i))$ and the joint minimization of photometric and geometric constraints [S3]. Choose it as a baseline formulation for implementing implicit SLAM systems. See [NeRF-SLAM Problem Formulation](link).

### SE3
Addresses loop closure correction for implicit maps by implementing an equivariant mapping from SE3 to feature space, synchronously adjusting camera poses and implicit map representations [S4]. It distinguishes itself by leveraging the frontend localization module of ORB-SLAM2 and using a voxel grid as the backend [S4]. Choose it when loop closure correction is required for implicit maps. See [SE3](link).

## Background
Neural Implicit SLAM emerged from the integration of Neural Radiance Fields (NeRF) [S1] with traditional SLAM pipelines. The problem formulation as a continuous online learning task with cached rays was formalized in [S3]. Variants like SLAIM [S1] and SNI-SLAM [S1] addressed specific issues like high-frequency rendering artifacts and semantic consistency. VI-NeRF-SLAM [S2] extended this to scenarios with IMU assistance and closed-loop management. SE3 [S4] tackled the irreversibility of implicit maps for loop closure.

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] Neural Radiance Field-based Visual Rendering: a Comprehensive Review, https://ieeexplore.ieee.org/abstract/document/11455380, fetched 2026-10-30
[S3] Benchmarking Implicit Neural Representation and Geometric Rendering in Real-Time RGB-D SLAM, https://doi.org/10.1109/cvpr52733.2024.02017, fetched 2026-10-26
[S4] Advancement in Neural Radiance Fields Propulsion for SLAM: A Novel Upgrade, https://www.atlantis-press.com/proceedings/icaic-24/126003439, fetched 2026-10-28

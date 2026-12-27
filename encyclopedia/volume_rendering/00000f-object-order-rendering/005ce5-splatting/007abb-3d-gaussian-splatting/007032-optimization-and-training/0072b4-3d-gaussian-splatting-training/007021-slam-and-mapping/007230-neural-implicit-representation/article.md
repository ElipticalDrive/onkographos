# Neural Implicit Representation


## Overview
Neural Implicit Representation constructs a continuous 3D scene model using a neural network that maps spatial coordinates (and optionally view directions) to scene properties such as color, density, or signed distance [G]. It solves the problem of representing complex geometry and appearance from sparse 2D observations by enabling differentiable rendering, which allows for high-quality novel view synthesis and simultaneous localization and mapping (SLAM) [G]. It differs from explicit voxel or mesh representations by providing a memory-efficient, resolution-independent continuous function, and from traditional ray-marching NeRFs by encompassing explicit variants like 3D Gaussian Splatting that replace neural inference with differentiable rasterization for real-time performance [12096-neural-radiance-field-nerf-representation.md].

## Shared principles
The family shares the core mechanism of defining a scene as a function $F$ parameterized by learnable weights (or explicit parameters in hybrid cases) that maps input coordinates to output attributes [G].

**Mathematical Formulation:**
For a given camera ray defined by origin $\mathbf{o}$ and direction $\mathbf{d}$, points $\mathbf{p}_i = \mathbf{o} + t_i \mathbf{d}$ are sampled along the ray [G]. The network $F$ predicts appearance $\mathbf{c}_i$ (color) and geometric properties $g_i$ (density $\sigma$ or depth) at each position [G].

**Rendering:**
The rendered color $\tilde{\mathbf{c}}$ and depth $\tilde{d}$ for a pixel are aggregated from these samples using a differentiable volume rendering function [G]. For standard implicit representations, this follows the alpha-compositing equation:
$$
\tilde{\mathbf{c}} = \sum_{i=1}^N T_i \alpha_i \mathbf{c}_i, \quad T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)
$$
where $\alpha_i$ is derived from the predicted density $\sigma_i$ and step size $\delta_i$ as $\alpha_i = 1 - \exp(-\sigma_i \delta_i)$ [G].

**Optimization:**
The system is trained by minimizing the difference between rendered outputs and ground truth observations [G]. The loss function typically combines photometric and geometric constraints:
$$
\mathcal{L} = \lambda_1 \mathcal{L}_{rgb} + \lambda_2 \mathcal{L}_{depth}
$$
Gradients are backpropagated through the differentiable rendering process to update the network weights or explicit parameters [G].

## Subtopics

### [Neural Radiance Field (NeRF) Representation](12096-neural-radiance-field-nerf-representation.md)
NeRF represents a scene as a continuous volumetric function mapping 3D coordinates and view directions to color and density. It is chosen when high-fidelity novel view synthesis is required and real-time rendering is not the primary constraint. It differs from explicit methods by evaluating a neural network at hundreds of points per ray, whereas explicit methods project primitives to the screen. See [Neural Radiance Field (NeRF) Representation](12096-neural-radiance-field-nerf-representation.md).

### [Neural Implicit SLAM](22159-neural-implicit-slam.md)
Neural Implicit SLAM formulates SLAM as a continuous online learning task where cached sampled rays are used to jointly optimize network weights and camera poses $T_t$. It is chosen for dense mapping and localization in dynamic or texture-poor environments where traditional feature-based methods fail. It differs from NeRF by integrating pose optimization directly into the mapping loop using photometric and geometric constraints on cached rays. See [Neural Implicit SLAM](22159-neural-implicit-slam.md).

### PIN-SLAM
PIN-SLAM is a globally consistent SLAM system using a point-based implicit neural (PIN) representation [S1]. It replaces grid structures with neural feature points, offering spatial flexibility and elastic correction during loop closure [S1]. Mapping alternates with odometry; the mapping step uses a hybrid neural SDF representation with explicit neural points and implicit MLP decoders, while odometry is performed via correspondence-free second-order scan-to-map optimization [S1]. A sliding window replay buffer ensures stable incremental updates, and loop closures trigger pose graph optimization and elastic deformation of neural points [S1].

## Background
The concept of Neural Radiance Fields was introduced by Mildenhall et al. in 2020, demonstrating high-quality novel view synthesis from unstructured image collections [G]. The field has since expanded to include explicit representations like 3D Gaussian Splatting for real-time rendering [12096-neural-radiance-field-nerf-representation.md], and integration into SLAM systems (e.g., PIN-SLAM, 2024) for dense mapping [S1]. It is widely used in computer vision for 3D reconstruction, augmented reality, and robotics mapping [G].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28

# Single MLP Implicit Function
## Overview
Single MLP Implicit Function is a family of methods that represent 3D geometry or volumetric properties as a continuous scalar field parameterized by a single Multi-Layer Perceptron (MLP) [G]. It solves the problem of representing complex 3D structures without discrete voxel grids or explicit mesh topology, enabling resolution-independent querying [G]. It differs from [Ray-marching on 3D Gaussians](1036-ray-marching-on-3d-gaussians.md) by using a neural function rather than a collection of parametric primitives, and from [NeuMesh Rendering Pipeline](13268-neumesh-rendering-pipeline.md) by lacking explicit mesh extraction components in its core definition [G].
## Shared principles
The family shares the core mechanism of mapping a 3D spatial coordinate $\mathbf{x} \in \mathbb{R}^3$ to a scalar value $s$ via a parameterized function $f_\theta$ [G]. The network architecture is typically an MLP with fully connected layers:
$$ f(\mathbf{p}) = W_n \circ f_{n-1} \circ \dots \circ f_0(\mathbf{p}) + b_n $$
where each layer computes $f_i(\mathbf{p}_i) = \phi(W_i \mathbf{p}_i + b_i)$ [G]. Common configurations include 4 fully connected layers or a single hidden layer with dimension 64 [G]. Activations include ReLU for image/volume reconstruction and Sine ($\phi = \sin$) for surface reconstruction from oriented point clouds [G].

Raw coordinates are transformed to enable high-frequency learning [G]. Schemes include Gaussian Random Fourier Features (GRFF) $\gamma(\mathbf{v}) = [\cos(2\pi \kappa B \mathbf{v}), \sin(2\pi \kappa B \mathbf{v})]$, where $B \sim \mathcal{N}(0, I)$ and $\kappa$ controls sharpness, fixed positional encoding mapping $\mathbf{x}$ to a higher-dimensional space using sinusoidal functions, and Hashgrid encoding to accelerate training and rendering [G].

Training involves sampling coordinates from $[-1, 1]^3$, randomly perturbing them within voxels to enforce continuity and prevent memorization, and optimizing by minimizing loss $\mathcal{L}(\theta)$ against target measurements like SDF constraints or sinogram values [G].
## Subtopics

### [Ray Marching with Neural SDF](2409-ray-marching-with-neural-sdf.md)
Approximates a Signed Distance Field (SDF) using a deep neural network and renders images by marching rays along the estimated distance field. It replaces texture lookups or voxel traversal with neural network queries to enable continuous, resolution-independent surface representation. Choose it when rendering surfaces without discrete grid constraints is required.

### [Implicit Neural Representation (INR)](19545-implicit-neural-representation-inr.md)
Maps 3D spatial coordinates to a scalar value (e.g., density or signed distance) using a parameterized function, typically a Multi-Layer Perceptron (MLP). It represents continuous volumetric data as a differentiable function, often trained by sampling coordinates from a discrete voxel grid to enforce continuity. Unlike discrete volume rendering, INR provides a continuous field that can be queried at arbitrary resolution, though it requires iterative optimization to fit specific data. Choose it when fitting specific data to a continuous field is necessary. It builds on [Single MLP Implicit Function](21357-single-mlp-implicit-function.md) by specifying the coordinate encoding and training procedures necessary for practical reconstruction [G].

### [Single MLP SDF](19626-single-mlp-sdf.md)
Parameterizes a Signed Distance Function (SDF) using a single Multi-Layer Perceptron (MLP) $f_\theta$ that maps 3D spatial coordinates $\mathbf{x}$ to a scalar distance value $\hat{s}$. It builds on [Single MLP Implicit Function](21357-single-mlp-implicit-function.md) by mapping coordinates to a scalar via a parameterized function [G]. Unlike [Ray Marching with Neural SDF](2409-ray-marching-with-neural-sdf.md), which may incorporate hierarchical structures or hybrid grids, this method defines the geometry solely through a standalone MLP. Choose it when a simple, standalone implicit surface representation is sufficient.

### Manifold Predictor M
#### definition
- [S1] An MLP that predicts the signed distance function (SDF) of a 3D manifold, used to determine ray-surface intersections for volume rendering.
#### parameter
- [S1] Sphere center for geometric initialization: (0, 0, -1.5) for FFHQ and Cats; (0, 0, 0) for CARLA.
- [S1] Initial isosurface spacing: The set {l_i} is set to generate initial isosurfaces evenly positioned across the whole 3D volume.
#### layout
- [S1] MLP structure: Input -> Linear -> ReLU -> Linear -> ReLU -> Linear -> FiLM SIREN (conditioned on latent z) -> Output. Hidden layer channel dimensions are 128 for FFHQ, 64 for Cats, and 256 for CARLA [S1].
#### code
- [S1] Ray-surface intersection calculation: Uniformly sample 64 points along each ray and calculate intersections via Eq. (5) in the main paper.
#### pitfall
- [S1] Background representation: For FFHQ and Cats, the farthest surface is fixed as a plane to represent the background.

## Background
The concept of using MLPs as implicit functions for 3D representation has evolved from early works on coordinate-based networks [G]. The specific application of Manifold Predictor M is detailed in [GRAM: Generative Radiance Manifolds for 3D-Aware Image Generation](https://doi.org/10.1109/cvpr52688.2022.01041) [S1].

## Sources
[S1] GRAM: Generative Radiance Manifolds for 3D-Aware Image Generation, https://doi.org/10.1109/cvpr52688.2022.01041, fetched 2026-10-27

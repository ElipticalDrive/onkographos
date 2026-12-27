# Neural and Implicit Representations


## Overview
Neural and Implicit Representations model 3D scenes or geometry as continuous functions parameterized by neural networks, typically Multi-Layer Perceptrons (MLPs) [G]. This family solves the problem of representing complex, high-frequency 3D geometry and appearance in a resolution-independent manner, enabling differentiable rendering and optimization from sparse or noisy input data [G]. It differs from [Distance-field ray marching](21-distance-field-ray-marching.md) by learning the Signed Distance Function (SDF) or density field from data rather than defining it analytically, and from [Ray-marching on 3D Gaussians](1036-ray-marching-on-3d-gaussians.md) by using a single continuous function rather than a collection of parametric primitives [G].

## Shared principles
The core mechanism involves a neural network $f_\theta: \mathbb{R}^3 \to \mathbb{R}^C$ (or $\mathbb{R}^1$ for SDFs) that maps a 3D spatial coordinate $\mathbf{x}$ to a scalar value (distance, density) or a vector (color, normal) [G]. The network is typically an MLP with fully connected layers:
$$ f(\mathbf{p}) = W_n \circ f_{n-1} \circ \dots \circ f_0(\mathbf{p}) + b_n $$
where each layer computes $f_i(\mathbf{p}_i) = \phi(W_i \mathbf{p}_i + b_i)$ [G]. Common configurations include 4 fully connected layers or a single hidden layer with dimension 64 [G]. Activations include ReLU for image/volume reconstruction and Sine ($\phi = \sin$) for surface reconstruction from oriented point clouds [G].

Raw coordinates are transformed to enable high-frequency learning [G]. Schemes include Gaussian Random Fourier Features (GRFF) $\gamma(\mathbf{v}) = [\cos(2\pi \kappa B \mathbf{v}), \sin(2\pi \kappa B \mathbf{v})]$, where $B \sim \mathcal{N}(0, I)$ and $\kappa$ controls sharpness, fixed positional encoding mapping $\mathbf{x}$ to a higher-dimensional space using sinusoidal functions, and Hashgrid encoding to accelerate training and rendering [G].

Training involves sampling coordinates from $[-1, 1]^3$, randomly perturbing them within voxels to enforce continuity and prevent memorization, and optimizing by minimizing loss $\mathcal{L}(\theta)$ against target measurements like SDF constraints or sinogram values [G].

## Subtopics

### [Ray-marching on 3D Gaussians](1036-ray-marching-on-3d-gaussians.md)
Evaluates the full Gaussian mixture along camera rays to accurately handle primitive overlap and compute the volumetric integral using an extinction-based model. It distinguishes itself from standard 3D Gaussian Splatting (3DGS) by performing adaptive sampling along rays, ensuring overlapping Gaussians are resolved with precision governed by sample count rather than relying on rasterization approximations. Unlike raytracing solutions for Gaussians, this method explicitly accounts for primitive overlap in the integration process. When to choose it: when precise overlap resolution is required over rasterization speed.

### [NeuMesh Rendering Pipeline](13268-neumesh-rendering-pipeline.md)
Represents scenes using a deformable mesh scaffold to decouple geometry and texture, enabling efficient ray marching with high-frequency detail synthesis. The method pre-computes near-far bounds from ray-to-mesh intersections to guide sampling and maintains rendering quality through a mesh-based representation. When to choose it: when decoupling geometry and texture for efficient high-frequency synthesis is beneficial.

### [Implicit Function Rendering Pipeline](15197-implicit-function-rendering-pipeline.md)
Combines an implicit scene representation, a sampling scheme (typically ray marching), and a differentiable renderer to produce images from ray bundles. It differs from explicit mesh-based rendering by avoiding mesh extraction and from standard volume rendering by using a neural network to define the scene's geometry and appearance continuously in space. When to choose it: when a fully differentiable, mesh-free rendering pipeline is needed.

### [MetaNLR++](15259-metanlr.md)
Combines a neural implicit shape representation (a Signed Distance Function) with 2D CNN-based image feature extraction, aggregation, and re-projection. It solves the problem of slow training and rendering times associated with previous neural lumigraph methods by leveraging meta-learning to specialize initializations, enabling high-quality convergence in minutes and real-time rendering. Unlike volumetric methods like NeRF, MetaNLR++ renders explicit surfaces via sphere tracing, and unlike earlier neural surface methods like NLR, it uses deep feature blending to inpaint geometry errors and avoid artifacts from imperfect shape reconstruction. When to choose it: when real-time novel view synthesis with fast convergence is required.

### [Kernel-Modulated Neural Representation for Light Fields](19435-kernel-modulated-neural-representation-for-light-fields.md)
A compact implicit neural representation for light fields that avoids parameter explosion at high angular resolutions by decomposing network kernels into shared descriptors and view-specific modulators. Unlike standard Implicit Neural Representations (INRs) that map spatial coordinates to color, KMNR maps uniform noise to Single Aperture Images (SAIs) conditioned on angular coordinates, enabling efficient compression and view synthesis. It distinguishes itself from sibling methods like [NeuMesh Rendering Pipeline](13268-neumesh-rendering-pipeline.md) by explicitly modeling angular dependencies through switchable convolutional kernels rather than geometric primitives or explicit coordinate encoding. When to choose it: when efficient light field compression and view synthesis are needed.

### [Implicit Neural Representation (INR) with Parametric Motion Field for 4D-CT](19597-implicit-neural-representation-inr-with-parametric-motion-fi.md)
Reconstructs a 4D dynamic scene (a 3D volume evolving over time) from limited-view sinogram data without requiring training data or phase information. It jointly estimates a static 3D scene template via an Implicit Neural Representation (INR) and a parametric motion field that warps the template over time. Unlike traditional 4D-CT methods that require sparse measurements spanning 360 degrees or phase-gating for periodic motion, this approach works with limited-view sampling (partial angular ranges) and uses self-supervised analysis-by-synthesis. When to choose it: when reconstructing dynamic scenes from limited-view CT scans without phase data.

### [MonoSDF](19617-monosdf.md)
Integrates data-driven monocular geometric priors (depth and surface normals) into the optimization of signed distance functions (SDFs). It solves the problem of poor reconstruction quality in textureless regions and limited-view scenarios, where standard photometric consistency fails. Unlike [Manhattan-SDF](15197-manhattan-sdf.md), which relies on dense multi-view stereo depth maps and strict Manhattan world assumptions requiring semantic segmentation, MonoSDF uses general-purpose monocular estimators, removing the need for semantic labels and enabling scalability to larger, unstructured scenes. When to choose it: when reconstructing scenes from monocular inputs with textureless regions.

### [Hypernetwork-based Object Embedding](21296-hypernetwork-based-object-embedding.md)
Generalizes neural scene representations across a class of objects by assuming instance weights lie in a low-dimensional subspace. It maps a compact embedding vector to the full weight vector of a scene representation network, enabling new object inference via optimization rather than direct evaluation. When to choose it: when generalizing scene representations across an object class via low-dimensional embeddings is desired.

### [Single MLP Implicit Function](21357-single-mlp-implicit-function.md)
Represents 3D geometry or volumetric properties as a continuous scalar field parameterized by a single Multi-Layer Perceptron (MLP) [G]. It solves the problem of representing complex 3D structures without discrete voxel grids or explicit mesh topology, enabling resolution-independent querying [G]. It differs from [Ray-marching on 3D Gaussians](1036-ray-marching-on-3d-gaussians.md) by using a neural function rather than a collection of parametric primitives, and from [NeuMesh Rendering Pipeline](13268-neumesh-rendering-pipeline.md) by lacking explicit mesh extraction components in its core definition [G]. When to choose it: when a simple, resolution-independent implicit field is sufficient [G].

### [Inverse Rendering of Translucent Objects](22842-inverse-rendering-of-translucent-objects.md)
Jointly estimates 3D shape, spatially-varying surface reflectance, homogeneous subsurface scattering (SSS) parameters, and environment illumination from a single viewpoint using only a pair of captured images: one with a flash and one without. It solves the ambiguity inherent in inverse rendering by decomposing the scene into surface reflectance and homogeneous SSS components, handling both simultaneously for arbitrary shapes under environment illumination. Unlike methods that assume pure SSS or ignore surface reflectance, this approach models glossy translucent materials where light undergoes multiple bounces inside the object, distinguishing it from glossy transparent materials that assume straight-line travel. It employs a hybrid rendering pipeline combining a physically-based renderer for direct illumination and a neural renderer for SSS, enabling efficient global illumination estimation without the high memory and compute costs of Monte Carlo path tracing. When to choose it: when estimating SSS and surface reflectance from flash photography is required.

### [Fast Inverse Rendering (FIRe)](23948-fast-inverse-rendering-fire.md)
Reconstructs 3D shapes from posed depth maps or silhouettes by replacing the computationally intensive sphere tracing step with a single neural network evaluation per ray. It achieves this by learning a Directional Distance Function (DDF) alongside a standard Signed Distance Function (SDF), allowing for real-time rendering and significantly faster optimization compared to methods like DIST that require multiple network evaluations per ray. When to choose it: when fast reconstruction from depth/silhouettes without iterative marching is needed.

### Implicit Face Model
An implicit face model that equivalently represents a 3DMM model using a neural network [S1]. It extracts facial expression and identity features from a face embedding vector and decouples them, then uses the implicit neural representation to drive facial expressions [S1]. When to choose it: when modeling facial expressions and identity via implicit neural representations is required [S1].

## Background
The concept of representing geometry implicitly via neural networks emerged as a solution to the limitations of explicit representations (meshes, voxels) regarding resolution and topology changes [G]. The field expanded to include neural radiance fields (NeRF) for view synthesis, and later specialized variants for specific domains like light fields, dynamic scenes, and inverse rendering [G]. The survey by [S1] highlights the application of these methods in human 3D avatar modeling, noting the shift from parametric models (like 3DMM) to implicit neural representations for capturing fine details and complex expressions [S1].

## Sources
[S1] Human 3D Avatar Modeling with Implicit Neural Representation: A Brief Survey, https://doi.org/10.1109/icsps58776.2022.00148, fetched 2026-10-26

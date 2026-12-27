# Neural volume rendering

Also called: SRN Rendering

## Overview
Neural volume rendering is a family of differentiable rendering techniques that synthesize images by querying a neural network or hybrid data structure along camera rays and integrating the outputs using the volume rendering equation [S2, unofficial]. It replaces explicit voxel grids or meshes with continuous, learnable radiance fields to represent 3D scenes [G]. It sets itself apart from traditional direct volume ray casting by using neural networks to predict density and color at arbitrary 3D coordinates, enabling novel view synthesis [S2, unofficial].

## Shared principles
All neural volume rendering methods share the following core mechanism, building on [Direct volume ray casting](19-direct-volume-ray-casting.md):

1.  **Neural Representation**: The scene is represented by a neural network or hybrid structure (e.g., MLP, hash grid, or voxel grid) that maps 3D spatial coordinates $\mathbf{x}$ and viewing direction $\mathbf{d}$ to raw density $\tilde{\sigma}$ and raw color $\tilde{\mathbf{c}}$ [G].
2.  **Activation**: Raw outputs are activated to ensure physical validity:
    *   Density: $\sigma = \text{softplus}(\tilde{\sigma})$ or $\text{relu}(\tilde{\sigma})$ to ensure $\sigma \ge 0$ [G].
    *   Color: $\mathbf{c} = \text{sigmoid}(\tilde{\mathbf{c}})$ to clamp values to $[0, 1]$ [G].
3.  **Differentiable Integration**: The rendering process is differentiable with respect to the network parameters, allowing gradient-based optimization to minimize the difference between rendered and ground-truth images [S2, unofficial].
4.  **Ray Sampling**: Rays are sampled along the camera path, and the neural network is queried at discrete points to approximate the volume rendering integral [S2, unofficial].

## Subtopics

### [NeRF Volumetric Rendering (Coarse/Fine Sampling)](979-nerf-volumetric-rendering-coarse-fine-sampling.md)
NeRF Volumetric Rendering is a differentiable volume rendering technique that synthesizes novel views of 3D scenes by querying a neural radiance field along camera rays and accumulating outputs using classical volume rendering. It solves the problem of insufficient sampling in high-frequency regions by employing a two-stage sampling strategy: a coarse network estimates the density distribution to guide a fine network that concentrates samples in high-opacity regions. This method sets itself apart from its siblings, such as [Iterative Ray Marching with Neural Volume Inference](1494-iterative-ray-marching-with-neural-volume-inference.md) which uses learned acceleration structures, and [DVGO Volume Rendering Forward Pass](2363-dvgo-volume-rendering-forward-pass.md) which uses hybrid voxel-MLP representations, by relying on a simple, differentiable stratified resampling of coarse alpha weights without auxiliary acceleration structures or complex data structures.

### [Iterative Ray Marching with Neural Volume Inference](1494-iterative-ray-marching-with-neural-volume-inference.md)
Iterative Ray Marching with Neural Volume Inference is a GPU-accelerated rendering technique that splits the evaluation of a neural volume along a ray into multiple kernel launches (iterations) to handle rays that do not fully converge (reach alpha $\ge 1$) in a single pass. It distinguishes itself from single-pass methods like [In-Shader Neural Volume Ray Marching](1495-in-shader-neural-volume-ray-marching.md) by using a counter-based compaction mechanism to track active rays between kernel launches, allowing for dynamic handling of varying ray depths and complex occlusion without fixed iteration limits.

### [In-Shader Neural Volume Ray Marching](1495-in-shader-neural-volume-ray-marching.md)
In-Shader Neural Volume Ray Marching is a rendering technique that evaluates the neural network (typically an MLP or hash-grid-based network) directly inside a CUDA kernel for each sample point along a ray, rather than pre-decoding the volume into a 3D texture or using sample-streaming. It solves the performance bottleneck of global GPU memory accesses by fusing hash grid encoding into the MLP and managing network inputs/outputs locally within threadblocks via shared memory.

### [DVGO Volume Rendering Forward Pass](2363-dvgo-volume-rendering-forward-pass.md)
The DVGO forward pass renders a 3D scene represented by a direct voxel grid of density and color features into a 2D image by querying the grid along camera rays and compositing the results. It differs from standard NeRF by replacing the multi-layer perceptron (MLP) with a direct lookup in a 3D texture (voxel grid), enabling significantly faster training and inference while maintaining view-dependent color through auxiliary feature vectors.

### [Volumetric Primitive Radiance Field Integrator](2536-volumetric-primitive-radiance-field-integrator.md)
The Volumetric Primitive Radiance Field Integrator is a path-tracing method for rendering volumetric scenes represented by ellipsoidal primitives using Gaussian or Epanechnikov kernels for density and spherical harmonics for emission. It differs from standard neural volume rendering methods like [NeRF Volumetric Rendering (Coarse/Fine Sampling)](979-nerf-volumetric-rendering-coarse-fine-sampling.md) by explicitly modeling the scene geometry as a collection of analytic ellipsoids rather than implicit neural fields, allowing for exact intersection tests and compact support kernels. It serves as the foundational integrator for the [Volumetric Primitive Tomography Integrator](2542-volumetric-primitive-tomography-integrator.md) and [Volumetric Primitive PRB Integrator](2543-volumetric-primitive-prb-integrator.md), providing the core ray-primitive interaction and differentiable radiance accumulation logic.

### [Neural Volume Raycasting Debug Visualization](2646-neural-volume-raycasting-debug-visualization.md)
This method provides a diagnostic visualization pipeline for neural volume models by rendering individual sample points as instanced spheres, colored by the network's predicted radiance and filtered by an opacity threshold. It differs from standard volume rendering by bypassing front-to-back compositing to inspect the raw distribution and magnitude of neural network outputs in 3D space.

### [Neural Network Volume Rendering via Fragment Program](6331-neural-network-volume-rendering-via-fragment-program.md)
This method renders volumetric data by mapping a 3D texture to a stack of view-aligned polygons and executing a neural network classifier directly within the fragment shader for each pixel. It solves the problem of interactive, high-dimensional classification of volume data by offloading the inference logic to the GPU, allowing users to evaluate training results in real-time. Unlike standard volume rendering which uses fixed transfer functions, this approach uses a learned neural network to determine opacity and color, and it differs from [In-Shader Neural Volume Ray Marching](1495-in-shader-neural-volume-ray-marching.md) by relying on rasterization of textured polygons rather than explicit ray marching through the volume.

### [Neuralangelo](9949-neuralangelo.md)
Neuralangelo is a framework for high-fidelity 3D surface reconstruction from multi-view RGB images using neural volume rendering, specifically designed to recover dense, detailed 3D surface structures without auxiliary data such as depth or segmentation. It distinguishes itself from sibling methods like [NeRF Volumetric Rendering (Coarse/Fine Sampling)](979-nerf-volumetric-rendering-coarse-fine-sampling.md) by combining multi-resolution 3D hash grids (Instant NGP-style) with neural surface rendering based on Signed Distance Fields (SDF). Unlike concurrent approaches that use displacement networks to correct shape, Neuralangelo controls detail levels through hierarchical hash grids and utilizes numerical gradients to compute higher-order derivatives as a smoothing operation.

### [Volumetric Ambient Occlusion prediction](10480-volumetric-ambient-occlusion-prediction.md)
Deep Volumetric Ambient Occlusion (DVAO) is a deep learning-based technique that predicts per-voxel ambient occlusion (AO) volumes for direct volume rendering (DVR). It solves the problem of computing realistic volumetric illumination efficiently by training a 3D convolutional neural network to map input scalar field data and transfer functions to an AO volume. Unlike traditional numerical integration methods, DVAO predicts the AO field once, which is then sampled via texture lookup during rendering, supporting real-time interaction when the transfer function changes. It is distinguished from sibling methods like [Local Ambient Occlusion (LAO)](link-to-lao) by its use of a global encoder-decoder architecture that incorporates transfer function information implicitly or explicitly, rather than computing occlusion locally per ray.

### [Denoising via Neural Auxiliary Features](10536-denoising-via-neural-auxiliary-features.md)
Denoising via Neural Auxiliary Features addresses the high-variance noise inherent in low-sample path-traced volume rendering by learning a mapping from noisy radiance and auxiliary geometric features to clean images. Unlike surface-only denoisers that rely on well-defined depth and normals, this family exploits spatial and volumetric correlations to reconstruct high-quality images from low-sample renderings (1–16 samples per pixel), trading unbiased Monte Carlo convergence for biased neural reconstruction. It sets itself apart from sibling methods like [NeRF Volumetric Rendering (Coarse/Fine Sampling)](979-nerf-volumetric-rendering-coarse-fine-sampling.md) and [Iterative Ray Marching with Neural Volume Inference](1494-iterative-ray-marching-with-neural-volume-inference.md) by operating directly on the rendered image domain using auxiliary buffers to suppress noise, rather than optimizing the underlying volume representation or modifying the ray marching process.

### [Neural Rays (NeuRay)](11940-neural-rays-neuray.md)
NeuRay is a neural volume rendering method designed to generalize to unseen scenes by explicitly modeling view visibility through 2D feature maps derived from multi-view stereo data. Unlike methods that rely solely on 3D coordinate queries for density and color, NeuRay constructs visibility feature maps $G$ from cost volumes or depth maps using a CNN, allowing the renderer to account for occlusions from input views during novel view synthesis. It sets itself apart by decoupling the estimation of visibility and local features into a 2D image-space processing step before aggregating them along rays, enabling effective fine-tuning on target scenes.

### [Hardware Accelerators for Neural Volume Rendering](13789-hardware-accelerators-for-neural-volume-rendering.md)

### [Real-time rendering via mesh extraction and feature aggregation](15270-real-time-rendering-via-mesh-extraction-and-feature-aggregat.md)
This method accelerates neural volume rendering by replacing slow volumetric integration with a mesh-based approach that pre-computes appearance features and uses a compact shape model for real-time frame generation. Unlike standard neural volume rendering methods which cannot generate frames at nearly a real-time rate, this surface-based method achieves real-time performance by extracting a mesh from a Signed Distance Field (SDF) and aggregating stored radiance features via hardware rasterization and a lightweight CNN.

### [Neural Network Architectures for Volume Representation](17108-neural-network-architectures-for-volume-representation.md)
#### Compositional Neural Volume Rendering
Compositional Neural Volume Rendering is a neural renderer that jointly uses a 4D voxel grid $V_t$ and global slot features $S_t$ to generate observed images via compositional NeRF, initialized by a non-compositional NeRF [S3, unofficial]. It computes averaged slot features $\hat{s}_{nt}$ for timestamp $t$ by averaging the current slot features $S_t$ and the averaged slot features from the previous episode $\bar{S}_{1:T}$ [S3, unofficial]. It queries colors $c_n$ from an MLP $\mathcal{N}_\phi$ given input $(\mathbf{x}, \mathbf{d}, \{\hat{s}_{nt}\})$ [S3, unofficial]. It estimates ray color $C(\mathbf{r})$ using quadrature: $C(\mathbf{r}) = \sum_{i=1}^P T_i (1 - \exp(-\bar{\sigma}_i \delta_i)) c_i$, where $T_i = \exp(-\sum_{j=1}^{i-1} \bar{\sigma}_j \delta_j)$ [S3, unofficial]. It differs from previous compositional NeRFs (e.g., uORF) by jointly using $V_t$ and $S_t$ instead of a single MLP mapping from sampling point, viewing direction, and slot features to densities and colors [S3, unofficial].

## Background
Neural volume rendering applies the differentiable volume rendering equation to neural representations of scenes [S2, unofficial]. It is used to train networks by comparing rendered images to reference images to generate loss [S2, unofficial]. Performance evaluations compare neural representations against raw volumes, noting trade-offs between render time, memory usage, and reconstruction quality metrics like PSNR and SSIM [S1].

## Sources
[S1] Adaptively Placed Multi-Grid Scene Representation Networks for Large-Scale Data Visualization, https://doi.org/10.1109/tvcg.2023.3327194, fetched 2026-10-26
[S2] Taichi NeRF (Part 1): Develop and Deploy Instant NGP without writing CUDA | Taichi Docs, https://docs.taichi-lang.org/blog/taichi-instant-ngp, fetched 2026-10-29 (unofficial)
[S3] DynaVol: Unsupervised Learning for Dynamic Scenes through Object-Centric Voxelization, https://doi.org/10.48550/arxiv.2305.00393, fetched 2026-10-26 (unofficial)

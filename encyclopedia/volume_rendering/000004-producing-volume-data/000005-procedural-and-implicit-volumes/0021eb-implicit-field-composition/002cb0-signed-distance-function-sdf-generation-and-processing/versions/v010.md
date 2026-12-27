# Signed Distance Function (SDF) Generation and Processing
## Overview
This family covers the generation, modification, and utilization of Signed Distance Functions (SDFs) for volume rendering and geometric representation [G]. It solves the problem of converting implicit geometric definitions into renderable volumetric data or interactive geometric primitives [G]. It builds on [Implicit Field Composition](2652-implicit-field-composition.md) by providing the specific mechanisms to generate, smooth, and query the SDF values required for composition [G].
## Shared principles
All methods in this family operate on a scalar field $d(\mathbf{x})$ representing the signed Euclidean distance from a point $\mathbf{x}$ to a zero-level set surface $S = \{\mathbf{x} : d(\mathbf{x}) = 0\}$ [G]. The gradient of the SDF, $\nabla d(\mathbf{x})$, provides the surface normal at the closest point on the surface, satisfying the Eikonal equation $|\nabla d(\mathbf{x})| = 1$ [G].
## Subtopics

### [SDF to Density Conversion](1282-sdf-to-density-conversion.md)
Transforms SDF values into volumetric density $\sigma$ for alpha-compositing. It differs from standard volume rendering by deriving density directly from an implicit function rather than pre-computed volumes, and from [VolSDF Volume Rendering](2551-volsdf-volume-rendering.md) by its reliance on exponential or sigmoid-based mappings to ensure alpha-invariance. Choose this when rendering implicit surfaces defined by SDFs using standard volume rendering techniques.

### [Constrained Jacobi Smoothing for SDFs](1583-constrained-jacobi-smoothing-for-sdfs.md)
Converts a binary volume into a smooth SDF by minimizing an energy functional using Jacobi iteration, subject to constraints that preserve the binary topology. Unlike Gaussian smoothing, which may alter topology and does not guarantee a signed distance function, this method preserves the exact sign of the level set and produces a valid SDF. Choose this when smoothing binary segmentations without altering the underlying shape topology.

### [SDF Volume Generation & Ping-Pong Buffering](4570-sdf-volume-generation-ping-pong-buffering.md)
Generates and maintains a 3D SDF volume on the GPU using a double-buffered ping-pong architecture, supporting both initial generation and interactive volumetric mutation. It differs from static SDF generation by integrating immediate brush-based modifications with iterative Eikonal propagation to restore distance field validity, and from simple voxel carving by ensuring the resulting scalar field satisfies the Eikonal equation locally [G]. Choose this for interactive sculpting or real-time SDF updates.

### [Script-to-Shader SDF Preprocessor](6349-script-to-shader-sdf-preprocessor.md)
Parses a custom high-level script language to generate GLSL code for SDF scene composition. It solves the problem of manually writing complex, nested GLSL SDF logic by allowing users to define scenes using declarative markers for boolean operations, loops, and materials. It sets itself apart from sibling methods by operating at the shader source generation stage rather than producing volumetric data or runtime geometry; it transforms a textual description of a scene into a functional fragment shader capable of rendering implicit surfaces. Choose this for complex procedural implicit surfaces defined in code.

### [Volume SDF](11033-volume-sdf.md)
Rebuilds a signed distance field from a given isocontour within a scalar volume, producing a new SDF at the same resolution as the input. It solves the problem of converting non-distance scalar fields (such as fog or density volumes) into proper signed distance fields for fast distance queries, or renormalizing existing SDFs that have been distorted. This method operates directly on volumetric data using either the Fast Marching Method (default) or the Fast Iterative Method. Choose this when converting scalar volumes (e.g., fog density) into geometrically valid SDFs.

### [RobotSDF](13070-robotsdf.md)
Generates an SDF representation of a multi-link robot model conditioned on a specific joint configuration. It solves the problem of creating differentiable, batched geometric representations for robotic arms to enable gradient-based planning and collision checking. It differs from static SDF methods by dynamically composing link-level SDFs via forward kinematics transforms, allowing the volume to change shape as joint angles vary. Choose this for dynamic robot simulation or gradient-based collision checking.

### [Volume Fairing via Signed Distance Functions](14492-volume-fairing-via-signed-distance-functions.md)
A preprocessing technique that smooths material boundaries in segmented volumetric data, addressing artifacts caused by slice gaps, misalignment, or temporal inconsistencies (e.g., different heart cycles). It differs from sibling methods by computing Euclidean Signed Distance Functions (ESDFs) on individual 2D slices rather than a full 3D volume, enabling efficient interpolation and fairing of multiple material boundaries through convex combinations of these 2D fields. Choose this for medical imaging or slice-based volume correction.

### [GSurf SDF Learning from Gaussians](20862-gsurf-sdf-learning-from-gaussians.md)
Fits an SDF directly to the centroids of 3D Gaussian primitives to provide geometric regularization and rich geometric cues for appearance modeling. It addresses holes and surface irregularities common in TSDF fusion by leveraging explicit 3D supervision from Gaussians, unlike NeuS-based methods which rely purely on 2D image supervision. The method ensures that the majority of Gaussian disks have high opacity to align closely with the surface, distinguishing it from vanilla 2DGS/3DGS which contain many semi-transparent primitives. Choose this when reconstructing surfaces from 3D Gaussian splatting representations.

### [Joint Learning of Implicit Surface and Meshing](6318-joint-learning-of-implicit-surface-and-meshing.md)
Jointly optimizes an SDF and a reconstructed mesh in an end-to-end pipeline, predicting surface meshes directly from input images without relying on explicit mesh training data or proxy meshes. Choose this for end-to-end implicit surface reconstruction and meshing from images.

### Multi-Property Implicit Rendering
- **Definition**: Extends the implicit SDF representation to encode spatially variant properties such as color, semantic segmentation, or material alongside 3D geometry [S1].
- **Step**: Train a network to predict both signed distance and the target property (e.g., color) for each 3D location. During rendering, query the network along rays to output both depth and the property value [S1].
- **Parameter**: Latent code size conditioning the network. Example: 512-dim. Significantly smaller than explicit mesh representations (vertices + triangles + texture map), enabling potential model compression [S1].

### Metric-Phase Fields (MPF)
- **Definition**: MPFs decouple metric proximity from phase/sign information by learning two continuous fields: an unsigned metric field $r(\mathbf{x}) \ge 0$ and a phase field $\theta(\mathbf{x})$ [S2, unofficial]. The phase field induces a bounded indicator $P(\mathbf{x}) = \tanh(\beta \theta(\mathbf{x}))$ in $(-1, 1)$ [S2, unofficial]. The composite field is $\phi(\mathbf{x}) = r(\mathbf{x})P(\mathbf{x}) + \theta(\mathbf{x})$ [S2, unofficial]. The surface is the zero level set $\{\mathbf{x} : \phi(\mathbf{x}) = 0\}$ [S2, unofficial].

### Procedural Synthetic TSDF Generation
- **Step**: Procedurally generate synthetic TSDFs using libsdf, an open-source C++ library implementing simple implicit geometric primitives [S3]. Randomly pick a sequence of randomly parametrized and oriented shapes from categories: flat surfaces, concave edges, convex edges, concave corners, convex corners, rounded surfaces, and rounded edges [S3]. Treat convexity and concavity as separate cases for non-oriented surfaces because the sign is inverted in the TSDF [S3].

### Holistic Scene Dynamics Function (HSD)
- **Definition**: A continuous function parameterized by time and object input data, used to procedurally generate unique, dynamic variations (such as affine transformations or material attributes) for 3D objects in a holistic SDF scene [S4].
- **Step**: Calculate the grid cell vector independently from the Instancing operator using the formula: $\text{gridCell} = \lfloor (\mathbf{p} + \text{interval} \times 0.5)/\text{interval} \rfloor$, where $\mathbf{p}$ is a point on the ray and interval is the repeat interval [S4]. Compute the dynamic variation by evaluating the HSD function with the current time and the calculated grid cell: $\text{variation} = f_{\text{HSD}}(\text{time}, \text{gridCell})$ [S4]. Apply the Instancing operator to the transformed point: $\text{InstancingOp}(\mathbf{p}, \text{interval})$ [S4].
- **Formula**: $f_{\text{HSD}} : D \times t \rightarrow V$, where $V$ is the dynamics variation for a given 3D object, $D$ is the object input data, and $t$ is the current simulation time [S4].
- **Parameter**: Input data $D$: Typically the object's world space position or its grid cell ID. Implementation methods: Can be a simple pseudorandom noise generator, trigonometric functions, Fractional Brownian Motions, or Vector Fields [S4].

### Auto-Encoder TSDF Compression
- **Definition**: A nonlinear compression method using an artificial neural network with a bottleneck layer to learn a low-dimensional feature representation of TSDF voxel blocks [S3].
- **Step**: Construct a fully connected neural network with symmetric encoder and decoder layers. Insert an intermediary hidden layer (bottleneck) with dimensionality smaller than the input and output layers. This layer serves as the code/feature layer. Train the network by setting the desired output equal to the input and minimizing the reconstruction error using back-propagation [S3].
- **Formula**: The descriptor $d_p$ is computed by chaining affine transformations and activation functions: $d_p = f(L_k \dots f(L_2 f(L_1 \mathbf{p} + \mathbf{b}_1) + \mathbf{b}_2) \dots + \mathbf{b}_k)$, where $L_i$ are layer weights, $\mathbf{b}_i$ are biases, and $f$ is an element-wise activation function [S3].

## Background
Signed Distance Functions are a foundational representation in geometric modeling and rendering [G]. The family article [S1] discusses differentiable rendering of implicit SDFs to encode spatially variant properties such as color and semantic segmentation [S1]. Auto-encoder compression for TSDFs is detailed in [S3]. Metric-Phase Fields for handling sign-ambiguous geometry are introduced in [S2, unofficial]. Procedural TSDF generation for training data is described in [S3]. Dynamic scene variations using HSD are covered in [S4]. Joint learning of implicit surfaces is presented in [Joint Learning of Implicit Surface and Meshing](6318-joint-learning-of-implicit-surface-and-meshing.md).
## Sources
[S1] DIST: Rendering Deep Implicit Signed Distance Function With Differentiable Sphere Tracing, https://doi.org/10.1109/cvpr42600.2020.00209, fetched 2026-10-26
[S2] Volume Rendering with Metric--Phase Fields for Thin Structures and Sign-Ambiguous Geometry, https://doi.org/10.48550/arxiv.2610.13088, fetched 2026-10-26 (unofficial)
[S3] Compressed Voxel-Based Mapping Using Unsupervised Learning, https://doi.org/10.3390/robotics6030015, fetched 2026-10-26
[S4] Real-time visualization of Dynamic Unlimited Objects Instancing, https://doi.org/10.24132/csrn.2018.2802.4, fetched 2026-10-26

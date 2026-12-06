# Spherical Harmonics Optimization


## Overview
Spherical Harmonics (SH) Optimization encompasses methods that adjust, compress, or replace the SH coefficients used to represent view-dependent color in 3D Gaussian Splatting [G]. It solves the problem of high memory consumption, training instability, and limited view-dependent fidelity inherent in the standard fixed-degree SH representation [G]. It sets itself apart from siblings by focusing on the optimization and parameterization of the color representation itself, rather than just the geometric primitives or the rendering pipeline [G].

## Shared principles
All methods in this family inherit the standard 3D Gaussian Splatting representation and rendering pipeline from [Scene Representation and Geometry Constraints](15421-scene-representation-and-geometry-constraints.md) [G]. The core variation across methods lies in the definition, storage, and optimization of $\mathbf{c}_i(\omega)$ and potentially $\alpha_i$, moving beyond the fixed SH coefficients used in base 3DGS [G]. Common strategies include post-processing transformation [DAVIGS](12021-davigs.md), factorized illumination [3iGS](13977-3igs-factorised-tensorial-illumination-for-3d-gaussian-splat.md), image-conditioned modulation [SWAG](14315-swag-splatting-in-the-wild-images-with-appearance-conditione.md), and neural field substitution [Compact View-dependent Color](12904-compact-view-dependent-color.md) [G].

## Subtopics

### [First-order Spherical Harmonics Distillation](9467-first-order-spherical-harmonics-distillation.md)
First-order Spherical Harmonics (SH) Distillation is a compression technique that reduces the SH degree of 3D Gaussian elements from the standard third-order (degree 3) to first-order (degree 1) to decrease parameter count and rendering computation cost. Unlike standard degree reduction which simply truncates coefficients, this method employs a distillation strategy where a "student" model with first-order SH approximates the directional radiance of a pretrained "teacher" model. It sets itself apart from siblings like [Spherical Harmonics Vector Quantization](14181-spherical-harmonics-vector-quantization.md) (which quantizes coefficients) and [Compact View-dependent Color](12904-compact-view-dependent-color.md) (which uses neural fields) by explicitly training a lower-degree SH representation to mimic the output of a higher-degree reference. Choose this method when compressing a pretrained high-degree model for faster inference without retraining from scratch.

### [Explicit Camera Jacobian Derivation](10077-explicit-camera-jacobian-derivation.md)
This method derives analytical Jacobians of the SE(3) camera pose with respect to 3D Gaussian Splatting (3DGS) primitives to enable efficient gradient-based camera pose optimization. It solves the problem of high computational overhead associated with automatic differentiation in differentiable rendering pipelines, particularly for SLAM systems where tracking must be performed in real-time. It sets itself apart from prior ray-intersection methods by providing the first analytical Jacobian specifically tailored for EWA splatting and 3DGS, ensuring the Jacobian dimensionality matches the 6 degrees of freedom of the Lie algebra without redundant computations. Choose this method for real-time SLAM or camera pose optimization where automatic differentiation is too slow.

### [Efficient Multi-View Training for 3D Gaussian Splatting](13982-efficient-multi-view-training-for-3d-gaussian-splatting.md)
This method enables stable optimization of 3D Gaussian Splatting (3DGS) by training on multiple views per iteration, addressing the high variance of gradients inherent in the standard single-view approach. It distinguishes itself from standard 3DGS by replacing the single-image mini-batch with a multi-image batch, while overcoming the rasterization overhead and adaptive density control incompatibilities that typically prevent such an implementation. Choose this method when training stability is compromised by high gradient variance in single-view batches.

### [Spherical Harmonics Vector Quantization](14181-spherical-harmonics-vector-quantization.md)
Spherical Harmonics Vector Quantization (SH VQ) is a compression technique for 3D Gaussian Splatting that replaces per-splat SH coefficients with indices pointing to a shared palette of distinct SH vectors, significantly reducing memory footprint at the cost of minor lighting artifacts. Unlike methods that exploit spatial correlation between neighboring Gaussians, SH VQ treats each splat's SH data independently, clustering millions of high-dimensional vectors into a fixed-size palette. This approach sets it apart from spatially-aware compression methods like [Hybrid Compression Method for Trained 3D Gaussian Splatting Models Based on VQ and HEVC](16750-hybrid-compression-method-for-trained-3d-gaussian-splatting-models-based-on-vq-and-hevc.md) by avoiding inter-splat prediction, which simplifies implementation but can introduce localized color inconsistencies. Choose this method when memory footprint is the primary constraint and minor lighting artifacts are acceptable.

### [Closed-Form Scene Appearance Estimation](16750-closed-form-scene-appearance-estimation.md)
Closed-Form Scene Appearance Estimation solves the problem of estimating view-dependent spherical harmonic (SH) coefficients for mesh vertices by formulating a global weighted least-squares problem across all calibrated input views. It differs from iterative optimization methods by providing an analytical solution to the normal system, utilizing adaptive regularization to handle varying view support and a matrix-free Preconditioned Conjugate Gradient (PCG) solver to avoid explicit matrix inversion. Choose this method for mesh-based scenes requiring fast, non-iterative SH coefficient estimation.

### [Adaptive SH Regularization](16786-adaptive-sh-regularization.md)
Adaptive SH Regularization suppresses non-DC (higher-order, $l > 0$) SH components for vertices with insufficient directional support, while preserving the DC ($l = 0$) component, to prevent overfitting under sparse or uneven observations. Unlike baselines that incorporate additional views through iterative optimization without adapting SH complexity, this method explicitly adapts SH complexity to available directional support, yielding more stable fidelity gains and improved conditioning of the linear system. Choose this method when training data has sparse or uneven view coverage to prevent overfitting.

### [Geometry-Guided Appearance Modeling](20876-geometry-guided-appearance-modeling.md)
Geometry-Guided Appearance Modeling (GAM) predicts view-dependent colors in 3D Gaussian Splatting by incorporating surface normals and learned geometric features derived from a Signed Distance Field (SDF). It addresses the failure of standard appearance modeling, which relies solely on spatial position and viewing direction, to capture fine-grained geometry and reflective surfaces. Unlike siblings that optimize fixed Spherical Harmonics coefficients or use post-processing transformations, GAM replaces the SH representation with a geometry-conditioned Multi-Layer Perceptron (MLP). Choose this method when capturing fine-grained geometry and reflective surfaces is critical.

#### SH Degree Zero Optimization

### definition
- Setting the maximum degree of Spherical Harmonics (SH) coefficients to 0 to remove superfluous operations and improve training speed, as higher-degree SH coefficients for color remain unchanged during training [S1, unofficial].

### step
- Modify the model code to delete operations relative to the max degree in the model and set the max degree parameter to 0 [S1, unofficial].

### pitfall
- In the original 3D Gaussian Splatting model, features represented by SH coefficients with degree > 0 are unchanged during all training, making them useless [S1, unofficial].

### number
- Directly changing the max degree to 0 yields a 16.25% improvement compared to the default. With specific changing code, it yields a 16.57% improvement but increases CPU-GPU process time [S1, unofficial].

## Background
The standard 3D Gaussian Splatting representation uses third-order Spherical Harmonics (degree 3) to encode view-dependent color, resulting in 48 coefficients per Gaussian (16 per RGB channel) [G]. This high dimensionality contributes significantly to memory usage and rendering latency [G]. Subsequent research identified inefficiencies in this representation, leading to various optimization strategies ranging from compression to analytical gradient derivation and alternative appearance models [G]. Specifically, setting the maximum SH degree to 0 removes superfluous operations and improves training speed, as higher-degree coefficients for color remain unchanged during training [S1, unofficial].

## Sources
[S1] I3DGS: Improve 3D Gaussian Splatting from Multiple Dimensions, https://arxiv.org/abs/2405.06408v1, fetched 2026-10-26 (unofficial)

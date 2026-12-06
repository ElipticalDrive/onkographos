# Geometry and Surface Priors

Also called: Geometric Constraints, Surface Alignment, Depth Priors

## Overview
Geometry and Surface Priors augment the standard photometric rendering loss with geometric constraints to align Gaussian centers and orientations with implicit distance fields, explicit meshes, or metric depth estimates, solving the lack of explicit geometric structure in vanilla 3DGS [G]. Unlike post-hoc mesh extraction methods like [SuGaR](9191-sugar.md), this family integrates priors directly into the training or re-initialization pipeline to enforce surface consistency and normal accuracy [G].

## Shared principles
All methods in this family augment the standard photometric rendering loss $\mathcal{L}_{rgb}$ with geometric loss terms [G]. The core mechanism involves two types of consistency constraints:

1. **Positional Consistency ($\mathcal{L}_{geo}$):** Encourages Gaussian centers $\mathbf{c}_i$ to lie on the zero-level set of a distance function (SDF or UDF) or to align with metric depth estimates. For SDF/UDF priors, this is typically formulated as minimizing the absolute distance value at the Gaussian center:
$$ \mathcal{L}_{geo} = \sum_i |S(\mathbf{c}_i)| $$
where $S(\mathbf{x})$ is the distance field value at position $\mathbf{x}$ [G]. For depth priors, this involves minimizing the difference between rendered depth and estimated depth [G].

2. **Normal Consistency ($\mathcal{L}_{norm}$):** Aligns the orientation of the Gaussians with the surface normal derived from the geometric prior. The Gaussian normal $\mathbf{n}_{gs,i}$ is typically derived from the principal axis of its covariance matrix $\Sigma_i$ (the eigenvector corresponding to the smallest eigenvalue, representing the normal to the Gaussian's plane) [G]. The prior normal $\mathbf{n}_{prior}$ is computed as the normalized gradient of the distance function:
$$ \mathbf{n}_{prior} = \frac{\nabla S(\mathbf{c}_i)}{\|\nabla S(\mathbf{c}_i)\|} $$
The loss minimizes the angular difference:
$$ \mathcal{L}_{norm} = \sum_i (1 - \mathbf{n}_{gs,i} \cdot \mathbf{n}_{prior}) $$
[G].

The total loss function generally takes the form:
$$ \mathcal{L}_{total} = \mathcal{L}_{rgb} + \lambda_{geo} \mathcal{L}_{geo} + \lambda_{norm} \mathcal{L}_{norm} $$
where $\lambda_{geo}$ and $\lambda_{norm}$ are hyperparameters balancing photometric fidelity against geometric accuracy [G].

## Subtopics

### [GaussianPro](9167-gaussianpro.md)
[GaussianPro](9167-gaussianpro.md) is a training optimization method for 3D Gaussian Splatting that improves geometric fidelity by introducing a progressive propagation strategy. Unlike standard densification which relies solely on position gradients, GaussianPro utilizes propagated depth and normal maps from neighboring views to guide the growth and adjustment of Gaussians. It sets itself apart by explicitly enforcing normal consistency between neighboring views and introducing planar constraints, ensuring that the discrete Gaussian representation aligns more closely with continuous surface geometry.

### [NeuSG](9172-neusg.md)
[NeuSG](9172-neusg.md) integrates the NeuS implicit surface reconstruction method into the 3D Gaussian Splatting representation to transfer explicit surface properties to discrete Gaussian primitives. Unlike sibling methods that rely on monocular depth priors or post-hoc mesh extraction, NeuSG directly couples a NeuS-style Signed Distance Function with a Gaussian rasterizer.

### [Monocular Depth Scale Alignment](9183-monocular-depth-scale-alignment.md)
[Monocular Depth Scale Alignment](9183-monocular-depth-scale-alignment.md) is a post-optimization step in 3D Gaussian Splatting pipelines that resolves the up-to-scale ambiguity inherent in multi-view reconstruction by aligning the metric scale of optimized 3D Gaussians with metric-scale monocular depth estimates. Unlike methods that integrate depth priors during training, this approach operates after the standard Gaussian optimization phase, fixing the Gaussian parameters and optimizing only a global scale factor.

### [Sparse-view 3D Gaussian Splatting with Depth Priors](9185-sparse-view-3d-gaussian-splatting-with-depth-priors.md)
[Sparse-view 3D Gaussian Splatting with Depth Priors](9185-sparse-view-3d-gaussian-splatting-with-depth-priors.md) addresses the challenge of 3D reconstruction from sparse-view inputs, where standard 3D Gaussian Splatting (3DGS) suffers from geometric ambiguity and artifacts due to insufficient multi-view constraints. It sets itself apart from sibling methods like [NeuSG](9172-neusg.md) and [GSDF](9205-gsdf.md) by explicitly integrating depth priors estimated from pre-trained 2D monocular depth estimation networks to supervise the Gaussian distribution, rather than relying solely on implicit neural fields or surface extraction techniques.

### [GSDF](9205-gsdf.md)
[GSDF](9205-gsdf.md) builds on [Geometry and Surface Priors](9270-geometry-and-surface-priors.md). GSDF is a training optimization technique that aligns the discrete 3D Gaussian representation with a continuous Signed Distance Function (SDF) prior to enhance geometry reconstruction quality. It sets itself apart from sibling methods like [NeuSG](9172-neusg.md) by explicitly transferring surface properties from a neural SDF to the Gaussians.

### [Surface and Geometry Alignment](9267-surface-and-geometry-alignment.md)
[Surface and Geometry Alignment](9267-surface-and-geometry-alignment.md) methods augment the standard photometric rendering loss of 3D Gaussian Splatting with geometric constraints to enforce surface consistency, normal accuracy, and structural coherence [G]. While vanilla 3DGS produces high-fidelity novel views, it lacks explicit geometric structure, resulting in floating, semi-transparent ellipsoids that are difficult to extract into watertight meshes or use for physics-based applications [G]. This family solves that by aligning Gaussian centers to implicit distance fields, explicit meshes, or metric depth estimates, and aligning their orientations to surface normals [G]. Unlike [SuGaR](9191-sugar.md), which operates as a post-hoc optimization on a trained model, methods like [Geo-Splatting](9201-geo-splatting.md) and [Surface-guided Gaussian Re-initialization](9199-surface-guided-gaussian-re-initialization.md) integrate geometric priors directly into the training or re-initialization pipeline to resolve issues like unbalanced aggregation and noisy material decomposition [G].

### [Joint 2D and 3D Priors](20090-joint-2d-and-3d-priors.md)
[Joint 2D and 3D Priors](20090-joint-2d-and-3d-priors.md) is a training optimization technique for 3D Gaussian Splatting that combines 2D diffusion priors (e.g., Stable Diffusion) and 3D diffusion priors (e.g., Zero-1-to-3) to supervise the reconstruction of novel views. It addresses the trade-off between geometry exploration and exploitation by using 2D priors to generate plausible unseen geometry and 3D priors to enforce geometric consistency and precision. Unlike methods relying solely on one prior, this approach balances high imagination with structural accuracy.

### 3DGSR
- [S1] A method that encourages consistency between Signed Distance Function (SDF) and 3DGS to enhance geometry reconstruction quality.

### Gaussian Splatting Surface Refinement
- [S2] Using pretrained volume rendering priors (UDF) to push Gaussians toward true surfaces by optimizing along the direction of increasing rendering weights, avoiding off-surface drift and discreteness.
- [S2] A post-training refinement strategy that uses a pretrained volume rendering prior to optimize Gaussian distributions toward true surfaces, particularly effective for open and thin structures.
- [S2] Integrate the prior into existing Gaussian Splatting variants (e.g., GaussianUDF, QGS) without modifying inference-time resource costs, as the prior network is bypassed during inference.
- [S2] Outperforms handcrafted renderers and closed-surface-tailored 3DGS methods on open and thin structures, where standard Gaussian distributions degrade severely.

## Background
The 3D Gaussian Splatting representation, introduced by Kerbl et al. [2023], provides real-time novel view synthesis but lacks an explicit geometric structure, making it difficult to extract watertight meshes or use for downstream tasks requiring precise geometry [G]. Early attempts to extract geometry relied on post-processing techniques like SuGaR [Suzuki et al., 2023], which optimizes a mesh to fit a trained Gaussian field [G]. However, these methods often suffer from floating artifacts and lack of surface consistency during training [G].

To address these limitations, subsequent works introduced geometric priors directly into the optimization loop. [NeuSG](9172-neusg.md) and [GSDF](9205-gsdf.md) integrate implicit neural representations, specifically Signed Distance Functions (SDFs), to guide the Gaussian positions and orientations [S1]. [NeuSG](9172-neusg.md) couples a NeuS-style SDF with the Gaussian rasterizer, while [GSDF](9205-gsdf.md) explicitly transfers surface properties from a neural SDF to the Gaussians [S1]. These methods ensure that Gaussian centers lie on the zero-level set of the SDF and their orientations align with the SDF gradients [S1].

Other approaches leverage monocular depth priors. [Monocular Depth Scale Alignment](9183-monocular-depth-scale-alignment.md) resolves scale ambiguity by aligning optimized Gaussians with metric-scale monocular depth estimates after training. [Sparse-view 3D Gaussian Splatting with Depth Priors](9185-sparse-view-3d-gaussian-splatting-with-depth-priors.md) integrates depth priors from pre-trained 2D monocular depth estimation networks to supervise Gaussian distribution in sparse-view settings, mitigating geometric ambiguity.

[GaussianPro](9167-gaussianpro.md) introduces a progressive propagation strategy using depth and normal maps from neighboring views to guide densification, enforcing normal consistency and planar constraints. [Joint 2D and 3D Priors](20090-joint-2d-and-3d-priors.md) combines 2D and 3D diffusion priors to balance geometry exploration and exploitation.

[VRP-UDF](9270-geometry-and-surface-priors.md) employs pretrained volume rendering priors (Unsigned Distance Functions) to push Gaussians toward true surfaces, particularly effective for open and thin structures where standard Gaussian distributions degrade [S2]. This approach integrates with existing variants like GaussianUDF and QGS without increasing inference costs [S2].

## Sources
[S1] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S2] VRP-UDF: Toward Unbiased Learning of Unsigned Distance Functions From Multi-View Images With Volume Rendering Priors., https://doi.org/10.1109/tpami.2026.3653901, fetched 2026-10-27

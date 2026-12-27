# Staged and Alternating Optimization


## Overview
Staged and Alternating Optimization is a family of training procedures that decouple a complex, coupled inverse rendering or volume reconstruction problem into sequential phases or alternating sub-problems [G]. It solves the problem of non-convex optimization landscapes where simultaneous optimization of all parameters (e.g., geometry, material, lighting, or camera poses) leads to convergence instability, local minima, or prohibitive computational cost [G]. Unlike simultaneous optimization methods, this approach isolates specific parameter subsets or resolution levels in each stage, leveraging the stability of simplified constraints for coarse recovery and the accuracy of full physical models for fine refinement [G]. Builds on [Optimization Procedures](7150-optimization-procedures.md).

## Shared principles
The family shares the mechanism of partitioning the parameter space $\theta$ into disjoint subsets $\{\theta_1, \theta_2, \dots, \theta_k\}$ or defining a temporal schedule of active parameters [G]. The optimization loop iterates through stages $s=1 \dots K$ [G]. In each stage $s$, a subset of parameters $\theta_s$ is updated by minimizing a loss function $\mathcal{L}_s$, while all other parameters $\theta_{j \neq s}$ are frozen or held constant [G]. Common mathematical structures include:
1. **Decoupled Objectives:** The total loss is split into stage-specific losses $\mathcal{L}_s(\theta_s, \theta_{fixed})$ [G].
2. **Freezing Mechanism:** Parameters not in the active set $\theta_s$ have their gradients zeroed out or are excluded from the optimizer's parameter list [G].
3. **Progressive Complexity:** Stages often progress from coarse to fine, either by increasing spatial resolution (e.g., texture upsampling, octree depth) or by switching from approximate renderers to physically-based differentiable renderers [G].
4. **Alternating Updates:** In specific variants, the method alternates between optimizing $\theta_A$ assuming $\theta_B$ is fixed, and vice versa, to handle coupled gradients where $\nabla_{\theta_A}$ depends on $\theta_B$ [S2].

## Subtopics

### [Stage-based Differentiable Volume/Radiance Field Training](4241-stage-based-differentiable-volume-radiance-field-training.md)
A stage-based optimization loop for differentiable volume or radiance field reconstruction that alternates between image-based and ray-based sampling modes, applies stochastic preconditioning with exponential alpha decay, and optionally upsamples parameters between stages [G]. Unlike [Staggered Optimization Scheme](5832-staggered-optimization-scheme.md) which focuses on temporal staggering, this method explicitly manages memory via ray batching and stabilizes gradients via stochastic preconditioning [G]. Choose when memory constraints require ray batching or when gradient stabilization via alpha decay is needed [G].

### [Staggered Optimization Scheme](5832-staggered-optimization-scheme.md)
The Staggered Optimization Scheme is a method for inverse rendering that decouples the joint optimization of geometric shape and Point Spread Function (PSF) parameters into two sequential sub-problems to mitigate bias and reduce computational cost [G]. Unlike simultaneous optimization, which suffers from high computational overhead and potential convergence instability due to the coupling between shape and blur, this scheme iterates between a shape update (using an approximate, fast Fourier Transform) and a PSF update (using an exact, full Fourier Transform) [G]. It is primarily designed for differentiable mesh rendering in fluorescence microscopy, where it outperforms joint optimization baselines like DM3D in reconstruction accuracy [G].

### [Two-Stage Inverse Rendering Optimization](7387-two-stage-inverse-rendering-optimization.md)
Two-Stage Inverse Rendering Optimization decouples the coupled optimization problem of geometry and reflectance into sequential phases to resolve ambiguities inherent in inverse rendering [G]. It first optimizes scene geometry using an approximate differentiable renderer (silhouette-based or Gaussian splatting) and subsequently optimizes reflectance parameters (albedo, roughness) and lighting using a physically-based differentiable renderer (ray-tracing) [G]. This separation distinguishes it from simultaneous optimization methods like [PhySG](16049-multi-stage-albedo-optimization.md) or [NeRF](4241-stage-based-differentiable-volume-radiance-field-training.md) by leveraging the stability of silhouette constraints for geometry and the physical accuracy of ray-tracing for material estimation [G].

### [Optimization Schedule](14063-optimization-schedule.md)
An optimization schedule defines the temporal progression of parameter updates, resolution levels, and loss weights during the training of differentiable volume rendering or radiance field models [G]. It addresses the problem of non-convex optimization landscapes where naive gradient descent fails to converge to high-fidelity solutions due to local minima or conflicting objectives [G]. Unlike simultaneous optimization, it decouples the problem into sequential stages or adaptive phases, progressively increasing model complexity or restricting parameter freedom to guide the optimizer [G]. Builds on [Staged and Alternating Optimization](12945-staged-and-alternating-optimization.md) [G].

### [Multi-Stage Albedo Optimization](16049-multi-stage-albedo-optimization.md)
Multi-stage albedo optimization is a staged training procedure for differentiable rendering that decouples albedo optimization from geometry and lighting parameters [G]. It optimizes albedo at a base resolution, prunes weak emitters, and refines the texture through two additional stages to reach a final resolution, freezing non-albedo parameters throughout [G]. It differs from simultaneous optimization by isolating texture recovery, and variants may use diffusion models to extract initial albedo priors instead of optimizing from scratch [G].

### [Differentiable uncalibrated imaging optimization](16123-differentiable-uncalibrated-imaging-optimization.md)
This method jointly optimizes the reconstruction of a volume (or radiance field) and the measurement coordinates (e.g., view angles, detector positions) by minimizing an objective function using automatic differentiation [G]. It solves the problem of tomographic reconstruction when the imaging geometry is unknown or inaccurate, a scenario known as uncalibrated imaging [G]. Unlike methods that assume fixed, known projection matrices, this approach treats the measurement coordinates as learnable parameters alongside the volume representation [G]. It is distinguished from sibling methods like [Stage-based Differentiable Volume/Radiance Field Training](4241-stage-based-differentiable-volume-radiance-field-training.md) by its specific focus on co-optimizing geometric parameters (angles/detectors) with the scene representation, rather than just resolution or material properties [G].

### Two-Stage Differentiable Inverse Rendering
A differentiable renderer based on path-space techniques, used in both implicit and explicit stages for inverse rendering optimization [S1]. It uses the Adam method implemented in PyTorch for inverse-rendering optimizations in both stages [S1]. For updating mesh vertex positions in the explicit stage, it uses Nicolet et al.’s approach instead of the Adam optimizer [S1].

### Alternating Normal and Point Update
Optimizes normals and point positions in an alternating fashion because gradients w.r.t. $n$ and $p$ assume the other stays fixed [S2]. It starts with normals, executes optimization for $T_n$ times, then optimizes point positions for $T_p$ times [S2].

## Background
The concept of staged optimization in inverse rendering and volume reconstruction emerged to address the ill-posed nature of recovering geometry, material, and lighting simultaneously [G]. Early works in differentiable rendering noted that optimizing all parameters at once often leads to poor convergence due to conflicting gradients [G]. The specific "Two-Stage" approach, separating geometry and reflectance, is detailed in [Two-Stage Inverse Rendering Optimization](7387-two-stage-inverse-rendering-optimization.md) [G]. The "Staggered" scheme for PSF and shape was developed for fluorescence microscopy applications [Staggered Optimization Scheme](5832-staggered-optimization-scheme.md) [G]. The "Alternating Normal/Point" update strategy originates from point-based surface processing literature [S2]. These methods collectively form the backbone of modern differentiable rendering pipelines, enabling high-fidelity reconstruction of complex scenes [G].

## Sources
[S1] Physics‐Based Inverse Rendering using Combined Implicit and Explicit Geometries, https://doi.org/10.1111/cgf.14592, fetched 2026-10-26
[S2] Differentiable surface splatting for point-based geometry processing, https://doi.org/10.1145/3355089.3356513, fetched 2026-10-26

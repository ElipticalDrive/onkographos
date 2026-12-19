# Staged and Alternating Optimization
## Overview
Staged and Alternating Optimization decomposes the coupled, ill-posed optimization of differentiable volume rendering or inverse rendering into sequential sub-problems to stabilize gradient descent and manage computational cost [G]. It sets itself apart from joint optimization methods by freezing specific parameter groups (e.g., geometry vs. material, or shape vs. PSF) while optimizing others, thereby avoiding bias and resolving ambiguities in non-convex landscapes [G].

## Shared principles
The family operates on a coupled optimization problem $\mathcal{J}(\theta)$ where parameters $\theta$ are partitioned into disjoint sets $\{\theta_1, \theta_2, \dots, \theta_k\}$ [G]. Instead of minimizing $\mathcal{J}$ with respect to all $\theta$ simultaneously, the method iterates through stages or alternates between subsets [G].

1.  **Decoupling:** The objective function is split or the parameter space is masked. In a stage-based approach, the optimization proceeds through a sequence of phases $p_i$, each with a specific active parameter mask $\theta_{\text{active}} \subseteq \theta$, resolution levels, and constraints [G]. In an alternating approach, the update of one parameter group assumes the other is fixed [S2].
2.  **Sequential Update:**
    *   **Staged:** The output of stage $i$ serves as the initialization for stage $i+1$ [G]. This often involves progressive upsampling of resolution or complexity [G].
    *   **Alternating:** Parameters are updated in a round-robin or block-coordinate descent fashion. For example, normals are optimized for $T_n$ steps, followed by point positions for $T_p$ steps [S2].
3.  **Loss Formulation:** The total loss $\mathcal{J}$ may be constant across stages, or specific loss terms may be weighted differently per stage to prioritize structure (e.g., silhouette) over detail (e.g., texture) [G].
4.  **Freezing:** During a specific stage or alternation step, gradients are computed only for the active parameters. The inactive parameters are frozen (their gradients are ignored or zeroed) [G].

## Subtopics

### [Stage-based Differentiable Volume/Radiance Field Training](4241-stage-based-differentiable-volume-radiance-field-training.md)
A stage-based optimization loop for differentiable volume or radiance field reconstruction that alternates between image-based and ray-based sampling modes, applies stochastic preconditioning with exponential alpha decay, and optionally upsamples parameters between stages. It addresses the instability and memory constraints of training large neural radiance fields by decoupling sampling strategies and progressively increasing scene complexity. Unlike [Staggered Optimization Scheme](5832-staggered-optimization-scheme.md) which focuses on temporal staggering, this method explicitly manages memory via ray batching and stabilizes gradients via stochastic preconditioning.

### [Staggered Optimization Scheme](5832-staggered-optimization-scheme.md)
The Staggered Optimization Scheme is a method for inverse rendering that decouples the joint optimization of geometric shape and Point Spread Function (PSF) parameters into two sequential sub-problems to mitigate bias and reduce computational cost. Unlike simultaneous optimization, which suffers from high computational overhead and potential convergence instability due to the coupling between shape and blur, this scheme iterates between a shape update (using an approximate, fast Fourier Transform) and a PSF update (using an exact, full Fourier Transform). It is primarily designed for differentiable mesh rendering in fluorescence microscopy, where it outperforms joint optimization baselines like DM3D in reconstruction accuracy.

### [Two-Stage Inverse Rendering Optimization](7387-two-stage-inverse-rendering-optimization.md)
Two-Stage Inverse Rendering Optimization decouples the coupled optimization problem of geometry and reflectance into sequential phases to resolve ambiguities inherent in inverse rendering. It first optimizes scene geometry using an approximate differentiable renderer (silhouette-based) and subsequently optimizes reflectance parameters (albedo, roughness) and lighting using a physically-based differentiable renderer (ray-tracing). This separation distinguishes it from simultaneous optimization methods like [PhySG](link) or [NeRF](link) by leveraging the stability of silhouette constraints for geometry and the physical accuracy of ray-tracing for material estimation.

### [Optimization Schedule](14063-optimization-schedule.md)
Optimization Schedule refers to the structured progression of hyperparameters, active variables, and resolution levels during iterative training of differentiable volume rendering or radiance field models [G]. It solves the problem of non-convex optimization landscapes by decoupling low-frequency structure optimization from high-frequency detail refinement, or by dynamically pruning the search space based on convergence metrics, rather than applying a static learning rate or fixed variable set throughout training.

### [Multi-Stage Albedo Optimization](16049-multi-stage-albedo-optimization.md)
Multi-stage albedo optimization is a training strategy for differentiable volume and radiance field rendering that decouples the optimization of surface reflectance from other scene parameters by optimizing albedo at increasing resolutions. It sets itself apart from single-stage optimization by explicitly separating low-frequency structure recovery from high-frequency detail refinement, and from [Stage-based Differentiable Volume/Radiance Field Training](4241-stage-based-differentiable-volume-radiance-field-training.md) by focusing specifically on the resolution progression of the albedo texture rather than just parameter groups.

### [Differentiable uncalibrated imaging optimization](16123-differentiable-uncalibrated-imaging-optimization.md)
This method jointly optimizes the reconstruction of a volumetric scene and the measurement coordinates (such as view angles or detector positions) by minimizing a differentiable objective function. It solves the problem of tomographic reconstruction when the imaging geometry is unknown or uncertain, treating the measurement parameters as learnable variables alongside the scene representation. It is distinguished from calibrated reconstruction methods by the simultaneous gradient-based update of both the scene and the imaging operator parameters.

### Two-Stage Differentiable Inverse Rendering
- **Definition:** A differentiable renderer based on path-space techniques, used in both implicit and explicit stages for inverse rendering optimization [S1].
- **Step:** Use the Adam method [KB14] implemented in pyTorch for inverse-rendering optimizations in both stages. For updating mesh vertex positions in the explicit stage, use Nicolet et al.’s approach [NJJ21] instead of the Adam optimizer [S1].

### Alternating Normal and Point Update
- **Step:** Optimize normals and point positions in an alternating fashion because gradients w.r.t. $n$ and $p$ assume the other stays fixed. Start with normals, execute optimization for $T_n$ times, then optimize point positions for $T_p$ times [S2].

## Background
The concept of decoupling optimization variables to handle ill-posed inverse problems originates from early inverse rendering and computer vision literature [G]. The specific application of staged optimization for differentiable volume rendering and radiance fields has been developed in recent years to address the non-convexity and high dimensionality of neural scene representations [G]. Key developments include the use of coarse-to-fine resolution schedules [G], the separation of geometry and material optimization [G], and the handling of uncalibrated imaging parameters [G]. The Staggered Optimization Scheme was specifically developed for 3D fluorescence microscopy [G].

## Sources
[S1] Physics‐Based Inverse Rendering using Combined Implicit and Explicit Geometries, https://doi.org/10.1111/cgf.14592, fetched 2026-10-26
[S2] Differentiable surface splatting for point-based geometry processing, https://doi.org/10.1145/3355089.3356513, fetched 2026-10-26

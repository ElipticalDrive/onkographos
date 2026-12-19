# Composite and Total Loss Functions

Also called: Composite Loss, Total Training Objective, Aggregated Loss

## Overview
This family defines the mathematical framework for aggregating multiple supervision signals—such as photometric fidelity, geometric consistency, semantic alignment, and regularization constraints—into a single scalar value for optimizing differentiable volume rendering representations [G]. It solves the problem of balancing competing objectives during end-to-end training [G]. What sets this family apart from its siblings is that it serves as the structural definition for how individual loss components are combined, weighted, and scheduled, rather than defining the specific metric for a single signal [G].

## Shared principles
The core mechanism of all methods in this family is the weighted summation of individual loss components $\mathcal{L}_k$ to form a total loss $L_{tot}$ [G]:

$$ L_{tot} = \sum_{k} \lambda_k \mathcal{L}_k $$

Where:
*   $\mathcal{L}_k$ represents a specific loss term (e.g., photometric, geometric, semantic, regularization) [G].
*   $\lambda_k$ is a scalar hyperparameter controlling the contribution of term $k$ [G].

The specific instantiation of this formula varies based on the representation (e.g., Gaussian Splatting, Voxel Grids, Implicit Neural Fields), the training stage (e.g., initialization, refinement, dynamic growth), and the scale of supervision [G]. The components $\mathcal{L}_k$ are computed per-pixel or per-voxel and then aggregated (summed or averaged) before weighting [G].

## Subtopics

### [Specific Method Implementations](9794-specific-method-implementations.md)
This family details concrete loss function formulations and training routines used in specific radiance-field optimization methods [G]. It covers implementations ranging from neural implicit fields to Gaussian splatting and sparse voxel representations [G]. These implementations differ in their component terms (e.g., Eikonal, closed-form color, PBR parameters) and their optimization schedules (e.g., delayed updates, early stopping) [G].

### [Total and Composite Training Objectives](16924-total-and-composite-training-objectives.md)
Total and Composite Training Objectives define the mathematical framework for aggregating multiple supervision signals into a single scalar value for optimizing differentiable volume rendering representations [G]. They solve the problem of balancing photometric fidelity, geometric consistency, semantic alignment, and regularization constraints during end-to-end training [G]. What sets this family apart from its siblings is that it serves as the structural definition for how individual loss components are combined, weighted, and scheduled, rather than defining the specific metric for a single signal [G].

### [ARAH Loss Function](19682-arah-loss-function.md)
The ARAH loss function is the composite training objective for the ARAH model, combining RGB color loss, Eikonal regularization, off-surface point loss, an inside point loss, and a skinning loss. It distinguishes itself from standard radiance field losses by incorporating geometric constraints tailored to articulated human meshes, specifically leveraging the canonical SMPL mesh for off-surface and inside point sampling.

### Subset Consistency Objective
#### step
- When subset consistency is disabled, training falls back to the standard single-branch supervised objective [S1].
#### formula
- When subset consistency is enabled, compute final objective: $L = 0.5 (L_{subset}^a + L_{subset}^b) + L_{con}$, where $L_{subset}^k = L_{ren}^k + L_{reg}^k$ for $k \in \{a,b\}$ [S1].

### Loss Function Composition
#### formula
- Total Loss = Rendering Loss + Regularization Loss + Rate Loss (conditional) [S2, unofficial]. Rendering Loss = $(1 - ssim\_weight) * L1 + ssim\_weight * SSIM$ [S2, unofficial]. Regularization Loss = $0.01 * mean(prod(scales))$ [S2, unofficial]. Rate Loss = $lambda\_weight * sum(bpp)$ [S2, unofficial].
#### parameter
- $ssim\_weight$: Weight for SSIM component in rendering loss [S2, unofficial].
- $rate\_loss\_start\_iteration$: Iteration after which rate loss is added to the total loss [S2, unofficial].

### HIVE Loss Function
#### definition
- The total loss function combining rendering loss, Eikonal loss, optional warping loss, and two new regularization terms (TV and Normal) for smooth surface reconstruction [S3, unofficial].
#### formula
- $L = L_{ori} + \lambda_{tv} * L_{tv} + \lambda_{normal} * L_{normal}$. $L$ is the total loss, $L_{ori}$ is the original method's loss, $\lambda_{tv}$ and $\lambda_{normal}$ are weights [S3, unofficial].
- $L_{tv} = \sum_{i,j,k} \sqrt{(V_{i+1,j,k} - V_{i,j,k})^2 + (V_{i,j+1,k} - V_{i,j,k})^2 + (V_{i,j,k+1} - V_{i,j,k})^2}$. Sum over all voxels in all $m$ hierarchical volumes. Encourages adjacent voxels to have similar characteristics [S3, unofficial].
- $ngrad(t) = \nabla^2 sdf(F(p(t)))$. The Hessian of the SDF function evaluated at the point on the ray [S3, unofficial].
#### parameter
- $Npix$: Number of pixels in one optimization step [S3, unofficial].
#### comparison
- Includes $L_{warp}$ only for NeuralWarp to enforce multi-view photo-consistency [S3, unofficial].

## Background
The concept of composite loss functions in differentiable rendering emerged alongside the rise of neural implicit representations and neural radiance fields (NeRF) [G]. Early works primarily relied on photometric reconstruction losses [G]. As the field evolved to include explicit surface reconstruction, regularization terms such as the Eikonal loss became standard to enforce signed distance function (SDF) properties [G]. The HIVE method [S3, unofficial] demonstrates the continued evolution of these composite objectives by adding hierarchical volume encoding and specific smoothness constraints (TV and Normal losses) to handle complex geometries. The inclusion of rate-distortion losses in compressed representations like CompGS [S2, unofficial] highlights the expansion of loss composition to include information-theoretic constraints.

## Sources
[S1] GlobalSplat: Efficient Feed-Forward 3D Gaussian Splatting via Global Scene Tokens, https://doi.org/10.1007/978-3-032-37595-7_10, fetched 2026-10-29
[S2] LiuXiangrui/CompGS, https://github.com/LiuXiangrui/CompGS, fetched 2026-10-27 (unofficial)
[S3] HIVE: HIerarchical Volume Encoding for Neural Implicit Surface Reconstruction, https://doi.org/10.48550/arxiv.2408.01677, fetched 2026-10-26 (unofficial)

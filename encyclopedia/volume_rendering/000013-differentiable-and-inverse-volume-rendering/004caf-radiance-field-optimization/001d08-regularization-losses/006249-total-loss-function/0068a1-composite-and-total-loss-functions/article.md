# Composite and Total Loss Functions

Also called: Composite Loss, Total Loss, Training Objective

## Overview
This family defines the structural mechanism for aggregating multiple supervision signals into a single scalar value for optimizing differentiable volume rendering representations [G]. It solves the problem of balancing photometric fidelity, geometric consistency, semantic alignment, and regularization constraints during end-to-end training [G]. What sets this family apart from its siblings is that it serves as the structural definition for how individual loss components are combined, weighted, and scheduled, rather than defining the specific metric for a single signal [G].

## Shared principles
The core mechanism of all methods in this family is the weighted summation of individual loss components $\mathcal{L}_k$ to form a total loss $L_{tot}$ [G]:

$$ L_{tot} = \sum_{k} \lambda_k \mathcal{L}_k $$

Where:
* $\mathcal{L}_k$ represents a specific loss term (e.g., photometric, geometric, semantic, regularization) [G].
* $\lambda_k$ is a scalar hyperparameter controlling the contribution of term $k$ [G].

The specific instantiation of this formula varies based on the representation (e.g., Gaussian Splatting, Voxel Grids, Implicit Neural Fields), the training stage (e.g., initialization, refinement, dynamic growth), and the scale of supervision [G]. The components $\mathcal{L}_k$ are computed per-pixel or per-voxel and then aggregated (summed or averaged) before weighting [G].

## Subtopics

### [Specific Method Implementations](9794-specific-method-implementations.md)
This family details concrete loss function instantiations used to optimize radiance fields and 3D Gaussian Splatting representations [G]. They differ from siblings [Total and Composite Training Objectives](16924-total-and-composite-training-objectives.md) and [ARAH Loss Function](19682-arah-loss-function.md) by targeting specific representation artifacts such as shape-radiance ambiguity, physically-based rendering plausibility, or hierarchical proposal consistency [G].

### [Total and Composite Training Objectives](16924-total-and-composite-training-objectives.md)
Total and Composite Training Objectives aggregate multiple supervision signals into a single scalar value for optimizing differentiable volume rendering representations [G]. They solve the problem of balancing photometric fidelity, geometric consistency, semantic alignment, and regularization constraints during end-to-end training [G]. What sets this family apart from its siblings is that it serves as the structural definition for how individual loss components are combined, weighted, and scheduled, rather than defining the specific metric for a single signal [G].

### [ARAH Loss Function](19682-arah-loss-function.md)
The ARAH loss function is the composite training objective for the ARAH model, combining RGB color loss, Eikonal regularization, off-surface point loss, an inside point loss, and a skinning loss. It distinguishes itself from standard radiance field losses by incorporating geometric constraints tailored to articulated human meshes, specifically leveraging the canonical SMPL mesh for off-surface and inside point sampling.

### Subset Consistency Objective
When subset consistency is disabled, training falls back to the standard single-branch supervised objective [S1]. When subset consistency is enabled, the final objective is computed as $\mathcal{L} = 0.5 (\mathcal{L}_{\mathrm{subset}}^{a} + \mathcal{L}_{\mathrm{subset}}^{b}) + \mathcal{L}_{\mathrm{con}}$, where $\mathcal{L}_{\mathrm{subset}}^{k} = \mathcal{L}_{\mathrm{ren}}^{k} + \mathcal{L}_{\mathrm{reg}}^{k}$ for $k \in \{a,b\}$ [S1].

### Loss Function Composition
The total loss is defined as Rendering Loss + Regularization Loss + Rate Loss (conditional) [S2, unofficial]. The Rendering Loss equals $(1 - \text{ssim\_weight}) \times \text{L1} + \text{ssim\_weight} \times \text{SSIM}$ [S2, unofficial]. The Regularization Loss equals $0.01 \times \text{mean}(\text{prod}(\text{scales}))$ [S2, unofficial]. The Rate Loss equals $\lambda_{\text{weight}} \times \text{sum}(\text{bpp})$ [S2, unofficial]. The parameter $\text{ssim\_weight}$ controls the weight for the SSIM component in the rendering loss [S2, unofficial]. The parameter $\text{rate\_loss\_start\_iteration}$ specifies the iteration after which rate loss is added to the total loss [S2, unofficial].

### HIVE Loss Function
The total loss function combines rendering loss, Eikonal loss, optional warping loss, and two new regularization terms (TV and Normal) for smooth surface reconstruction [S3, unofficial]. The total loss is defined as $\mathcal{L} = \mathcal{L}_{\text{ori}} + \lambda_{\text{tv}} \cdot \mathcal{L}_{\text{tv}} + \lambda_{\text{normal}} \cdot \mathcal{L}_{\text{normal}}$, where $\mathcal{L}$ is the total loss, $\mathcal{L}_{\text{ori}}$ is the original method's loss, and $\lambda_{\text{tv}}$ and $\lambda_{\text{normal}}$ are weights [S3, unofficial]. The TV regularization is computed as $\mathcal{L}_{\text{tv}} = \sum_{i,j,k} \left[ \sqrt{(V_{i+1,j,k} - V_{i,j,k})^2 + (V_{i,j+1,k} - V_{i,j,k})^2 + (V_{i,j,k+1} - V_{i,j,k})^2} \right]$, summed over all voxels in all $m$ hierarchical volumes [S3, unofficial]. This encourages adjacent voxels to have similar characteristics [S3, unofficial]. The normal gradient is computed as $\mathbf{n}_{\text{grad}}(t) = \nabla^2 \text{sdf}(F(p(t)))$, representing the Hessian of the SDF function evaluated at the point on the ray [S3, unofficial]. The parameter $\text{Npix}$ denotes the number of pixels in one optimization step [S3, unofficial]. The formulation includes $\mathcal{L}_{\text{warp}}$ only for NeuralWarp to enforce multi-view photo-consistency [S3, unofficial].

## Background
Not given in the sources.

## Sources
[S1] GlobalSplat: Efficient Feed-Forward 3D Gaussian Splatting via Global Scene Tokens, https://doi.org/10.1007/978-3-032-37595-7_10, fetched 2026-10-29
[S2] LiuXiangrui/CompGS, https://github.com/LiuXiangrui/CompGS, fetched 2026-10-27 (unofficial)
[S3] HIVE: HIerarchical Volume Encoding for Neural Implicit Surface Reconstruction, https://doi.org/10.48550/arxiv.2408.01677, fetched 2026-10-26 (unofficial)

# Regularization and Gradient Losses


## Overview
This family defines regularization terms for neural Signed Distance Field (SDF) networks to enforce geometric validity, smoothness, and training stability [S1, S2, unofficial][S3]. It complements the parent method [SDF Training with Eikonal Loss](2553-sdf-training-with-eikonal-loss.md) by extending supervision to surface regression, spatial smoothness, incremental mapping stability, and voxel-specific gradient consistency [S1, S2, unofficial][S3]. Unlike occupancy-based losses, these terms directly optimize signed distance values and their spatial derivatives to ensure the output represents a valid metric field [G].

## Shared principles
All methods in this family operate on a neural network $f_\theta(\mathbf{x})$ that predicts a scalar SDF value $s$ for a 3D query point $\mathbf{x} \in \mathbb{R}^3$ [S1, S2, unofficial][S3]. The core mechanism involves computing the spatial gradient $\nabla f_\theta(\mathbf{x})$ via automatic differentiation or analytical differentiation of interpolation functions, and applying a penalty term to the loss function [S1, S2, unofficial][S3]. The general form of the total loss $\mathcal{L}_{total}$ is $\mathcal{L}_{total} = \mathcal{L}_{data} + \sum_i \lambda_i \mathcal{L}_{reg, i}$, where $\mathcal{L}_{data}$ is the primary reconstruction loss and $\mathcal{L}_{reg, i}$ are the regularization terms weighted by hyperparameters $\lambda_i$ [S1, S2, unofficial][S3]. Key shared properties include: computing gradients with respect to input coordinates $\mathbf{x}$, which may involve differentiating through interpolation or ray marching steps [G]; ensuring metric consistency by enforcing gradient magnitude approximations ($||\nabla f|| \approx 1$) and spatial smoothness [S1, unofficial]; and sampling points $\mathbf{x}$ from specific distributions (surface points, random volumetric points, voxel centers, or LiDAR ray samples) depending on the loss [S1, S2, unofficial][S3].

## Subtopics

### [Surface SDF Loss](14235-surface-sdf-loss.md)
A regression loss that minimizes the L1 distance between predicted SDF values and ground truth SDF values. It directly optimizes geometric accuracy. Choose this when ground truth surface geometry is available and precise surface alignment is required. It differs from smoothness losses by focusing on value accuracy at specific locations rather than gradient consistency across space.

### [SDF Smoothness Loss](15313-sdf-smoothness-loss.md)
Regularizes the field by penalizing the difference between spatial gradients at adjacent points ($\mathbf{p}$ and $\mathbf{p} + \varepsilon$). It encourages geometric smoothness and reduces high-frequency artifacts. Choose this when the predicted SDF exhibits noisy gradients or jagged surfaces. It differs from the Eikonal loss by enforcing local gradient consistency rather than just unit magnitude.

### [SHINE-Mapping Loss Function](18802-shine-mapping-loss-function.md)
A composite objective for incremental mapping using LiDAR data. It combines Binary Cross Entropy (on sigmoid-mapped SDFs), Eikonal loss, and a forgetting prevention regularization ($L_r$). Choose this for large-scale, incremental 3D mapping where catastrophic forgetting of previously observed areas must be prevented. It differs from siblings by explicitly incorporating historical parameter constraints to maintain consistency with old data.

### [Local Eikonal Loss](19082-local-eikonal-loss.md)
Enforces the Eikonal equation ($||\nabla f|| = 1$) specifically at the centers of active voxels in a hierarchical grid, using analytical gradients from trilinear interpolation. Choose this when using voxel-based SDF representations to ensure gradient consistency within the structured lattice. It differs from global Eikonal loss by operating on the voxel structure rather than random dense coordinates, and from smoothness loss by focusing on magnitude rather than gradient differences.

### Sparse Points SDF Loss
Extracts sparse points and weights, filters points inside a unit sphere, and computes the mean absolute SDF value weighted by point confidence [S2, unofficial]. The loss is currently scaled by a factor of 0.0 in the reference implementation [S2, unofficial].

### SparseNeuS Sparseness Regularization
A regularization term that penalizes points behind visible surfaces to prevent uncontrollable free surfaces [S3]. The loss is defined as $\mathcal{L}_{sparse} = \frac{1}{||Q||} \sum_{q \in Q} \exp(-\tau |s(q)|)$, where $\tau$ controls the penalty strength [S3]. It encourages SDF values of points behind visible surfaces to be large, ensuring compact geometry [S3].

### SDF Rescaling Term for Points Behind Visible Surfaces
A related regularization term that encourages SDF values of points behind visible surfaces to be far from zero, defined as $|s(q)| \cdot \tau$ [S3]. This prevents the generation of arbitrary geometry in unobserved regions when extracting the 0-level set mesh [S3].

## Background
The regularization of neural implicit surfaces originated with early SDF networks [G]. The Eikonal loss enforcing $||\nabla f||=1$ was introduced to ensure true distance fields [G]. SparseNeuS introduced sparseness regularization for sparse views [S3]. Voxel-based methods like SVRecon developed local Eikonal constraints for hierarchical grids [S1, unofficial]. Incremental mapping approaches incorporate forgetting prevention to maintain historical consistency [S1, unofficial].

## Sources
[S1] SVRecon: Sparse Voxel Rasterization for Surface Reconstruction, https://doi.org/10.48550/arxiv.2511.17364, fetched 2026-10-26 (unofficial)
[S2] autonomousvision/sdfstudio, https://github.com/autonomousvision/sdfstudio, fetched 2026-10-26 (unofficial)
[S3] SparseNeuS: Fast Generalizable Neural Surface Reconstruction from Sparse Views, https://doi.org/10.1007/978-3-031-19824-3_13, fetched 2026-10-26

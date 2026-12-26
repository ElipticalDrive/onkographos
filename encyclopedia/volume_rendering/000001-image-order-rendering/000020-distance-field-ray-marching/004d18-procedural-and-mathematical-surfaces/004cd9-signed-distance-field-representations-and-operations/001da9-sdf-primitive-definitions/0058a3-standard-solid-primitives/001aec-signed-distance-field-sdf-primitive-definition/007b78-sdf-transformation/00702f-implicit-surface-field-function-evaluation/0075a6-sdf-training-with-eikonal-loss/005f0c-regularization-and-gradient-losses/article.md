# Regularization and Gradient Losses
## Overview
This family defines regularization terms for neural Signed Distance Field (SDF) networks to enforce geometric validity, smoothness, and training stability. It extends the parent [SDF Training with Eikonal Loss](2553-sdf-training-with-eikonal-loss.md) by adding constraints on surface regression, spatial gradient continuity, incremental mapping stability, and voxel-specific gradient consistency. Unlike occupancy-based losses, these terms directly optimize signed distance values and their spatial derivatives to ensure the output represents a valid metric field [S1, S2, unofficial][S3].

## Shared principles
All methods operate on a neural network $f_\theta(\mathbf{x})$ predicting a scalar SDF value for a 3D query point $\mathbf{x} \in \mathbb{R}^3$ [S1, S2, unofficial][S3]. The core mechanism computes the spatial gradient $\nabla f_\theta(\mathbf{x})$ via automatic differentiation or analytical differentiation of interpolation functions, then applies a penalty term to the total loss $\mathcal{L}_{total} = \mathcal{L}_{data} + \sum_i \lambda_i \mathcal{L}_{reg, i}$ [S1, S2, unofficial][S3]. Key shared properties include computing gradients with respect to input coordinates $\mathbf{x}$, which may involve differentiating through interpolation functions [S1, unofficial]; enforcing metric consistency by approximating gradient magnitude ($||\nabla f|| \approx 1$) and spatial smoothness [S1, unofficial]; and sampling points $\mathbf{x}$ from specific distributions (surface points, random volumetric points, voxel centers, or LiDAR ray samples) depending on the loss [S1, S2, unofficial][S3].

## Subtopics

### [Surface SDF Loss](14235-surface-sdf-loss.md)
A regularization term that penalizes predicted distance values at specified surface points. It operates alongside the SDF Loss by adding a penalty term to the total loss, distinguishing it from occupancy-based or smoothness regularization methods. Choose it when precise surface alignment is required.

### [SDF Smoothness Loss](15313-sdf-smoothness-loss.md)
Regularizes the reconstructed surface by penalizing the difference between spatial gradients at adjacent sampled points, encouraging geometric smoothness. Unlike the Eikonal loss which enforces a unit-norm constraint on gradient magnitude, this loss enforces continuity of the gradient across local neighborhoods. Choose it when the predicted SDF exhibits noisy gradients or jagged surfaces.

### [SHINE-Mapping Loss Function](18802-shine-mapping-loss-function.md)
A composite regularization and supervision scheme for training neural SDF representations using direct range sensor data. It combines a Binary Cross Entropy loss on sigmoid-mapped projected signed distances with Eikonal regularization and a parameter-sensitivity-based forgetting prevention term. Unlike vision-based methods that rely on volume-rendered depth, this method uses direct geometric projections. Choose it for incremental mapping to prevent catastrophic forgetting.

### [Local Eikonal Loss](19082-local-eikonal-loss.md)
A regularization term that enforces the Eikonal equation ($||\nabla f|| = 1$) specifically at the centers of active voxels in a hierarchical grid. It replaces dense random coordinate sampling with a local Eikonal constraint applied at voxel centers after level $L > 9$. Choose it when using voxel-based SDF representations to ensure gradient consistency within the structured lattice.

### Sparse Points SDF Loss
Extracts sparse points and weights, filters points inside a unit sphere, and computes the mean absolute SDF value weighted by point confidence, though the reference implementation scales the result by a factor of 0.0 [S2, unofficial].

### SparseNeuS Sparseness Regularization
A regularization term that penalizes uncontrollable free surfaces behind visible surfaces to generate compact geometry. The loss is defined as $\mathcal{L}_{sparse} = \frac{1}{||Q||} \sum_{q \in Q} \exp(-\tau |s(q)|)$, where $\tau$ controls the penalty strength based on the absolute SDF value [S3].

### SDF Rescaling Term for Points Behind Visible Surfaces
A related regularization term that encourages the SDF values of points located behind visible surfaces to be far from zero, preventing uncontrollable free surfaces when extracting the 0-level set SDF to generate a mesh. It is defined as $|s(q)| \cdot \tau$, where $\tau$ is a hyperparameter to rescale the SDF value [S3].

## Background
The regularization of neural implicit surfaces originated with early SDF networks [G]. The Eikonal loss enforcing $||\nabla f||=1$ was introduced to ensure true distance fields [G]. SparseNeuS introduced sparseness regularization for sparse views [S3]. Voxel-based methods like Vipe developed local Eikonal constraints for hierarchical grids [S1, unofficial]. Incremental mapping approaches incorporate forgetting prevention to maintain historical consistency [S1, unofficial].

## Sources
[S1] SVRecon: Sparse Voxel Rasterization for Surface Reconstruction, https://doi.org/10.48550/arxiv.2511.17364, fetched 2026-10-26 (unofficial)
[S2] autonomousvision/sdfstudio, https://github.com/autonomousvision/sdfstudio, fetched 2026-10-26 (unofficial)
[S3] SparseNeuS: Fast Generalizable Neural Surface Reconstruction from Sparse Views, https://doi.org/10.1007/978-3-031-19824-3_13, fetched 2026-10-26

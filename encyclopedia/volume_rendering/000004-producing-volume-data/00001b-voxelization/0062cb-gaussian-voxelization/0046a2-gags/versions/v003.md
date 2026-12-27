# GaGS
Also called: Gaussian Voxelization with Sparse Convolution for Deformation

## Overview
GaGS is a method for learning spatial-temporal deformation of 3D Gaussians in dynamic scenes by voxelizing Gaussian distributions and extracting geometry-aware features via sparse convolutions [S1][S2, unofficial]. It sets itself apart from sibling methods by explicitly combining positional features (via MLP on point clouds) with local geometric features (via 3D U-Net on voxels) to predict deformation, rather than relying solely on implicit deformation fields or 4D Gaussian formulations [S1][S2, unofficial].

## How it works
**Inputs:** A set of 3D Gaussians $G_k$ initialized from the first frame, each defined by mean $\mu_k$, covariance $\Sigma_k$, opacity $\alpha_k$, and features $F_k$ [S2, unofficial]. A target timestamp $t$ for deformation prediction [S2, unofficial].
**Outputs:** Deformed 3D Gaussians at timestamp $t$, specifically updated positions and rotations [S2, unofficial].

**Data Structures:**
1. Point Cloud: A list of 3D coordinates $\{\mu_k\}$ representing the Gaussian centers [S2, unofficial].
2. Voxel Grid: A sparse 3D grid where Gaussians are discretized [S1][S2, unofficial]. Exact fields, sizes, and bit packing are not given in the sources.
3. Feature Vectors: Positional features $F_{pos}$ are the output of the positional MLP [S2, unofficial]. Geometric features $F_{geo}$ are the output of the 3D U-Net [S2, unofficial]. Geometry-aware features $F_{geom}$ are the concatenation of $F_{pos}$ and $F_{geo}$ [S2, unofficial].
4. Rotation Representation: A 6D rotation representation is used internally instead of quaternions for each Gaussian [S2, unofficial].

**Steps:**
1. Initialize 3D Gaussians from the first frame of the dynamic scene [S2, unofficial].
2. Extract the 3D coordinates $\{\mu_k\}$ of the Gaussians, treat them as a point cloud, and pass them through a Multi-Layer Perceptron (MLP) to extract positional features $F_{pos}$ [S2, unofficial].
3. Voxelize the point cloud of Gaussian centers into a 3D voxel grid [S1][S2, unofficial], then extract local geometric features from the voxel grid using a 3D U-Net to produce $F_{geo}$ [S2, unofficial].
4. Concatenate $F_{pos}$ and $F_{geo}$ to form the geometry-aware features $F_{geom}$ [S2, unofficial].
5. Feed $F_{geom}$ into an MLP to predict the deformation parameters for the Gaussians at the target timestamp $t$ [S2, unofficial].
6. The MLP outputs updates for position and rotation, which are applied to the canonical Gaussians [S2, unofficial].

**Formulas:** Formulas are not given in the sources.

**Parameters:** Network architectures consist of MLPs for positional features and deformation prediction, and a 3D U-Net for geometric feature extraction [S2, unofficial]. Specific layer counts, hidden dimensions, and kernel sizes are not given in the sources. Typical parameter values are not given in the sources.

**Edge Cases and Pitfalls:** Using quaternions directly can lead to learning difficulties due to non-linearity and singularities, which the 6D representation mitigates [G]. Discretizing continuous Gaussians into voxels may lose fine geometric details, partially addressed by the 3D U-Net [S1][S2, unofficial]. The deformation prediction is conditioned on the target timestamp $t$ [S2, unofficial].

## Operating characteristics
Time complexity depends on the number of Gaussians $N$, the voxel grid resolution, and the depth of the MLPs and 3D U-Net [G]. Sparse convolution reduces complexity compared to dense 3D convolutions [G]. Memory complexity is proportional to the number of non-empty voxels and the feature dimensions [G]. Sparse voxel storage helps manage memory [G]. Strengths include explicitly capturing local geometric information via 3D U-Net, which may improve deformation accuracy in complex dynamic scenes [S2, unofficial], and using a 6D rotation representation to aid in learning smooth rotations [S2, unofficial]. Limitations include requiring voxelization, which introduces discretization artifacts [S1][S2, unofficial], and a two-branch architecture that increases computational overhead compared to single-branch methods [S2, unofficial]. When to use and when not to use are not given in the sources.

## Background
GaGS was proposed as a method to handle dynamic scenes by learning deformation in a canonical space [S1][S2, unofficial]. It is part of the broader effort to extend 3D Gaussian Splatting to 4D (space-time) representations [S1]. The method addresses the limitation of static 3D Gaussians by introducing a geometry-aware feature extraction network that leverages sparse convolutions [S1][S2, unofficial].

## Sources
[S1] A Survey on 3D Gaussian Splatting, https://doi.org/10.1145/3807511, fetched 2026-10-27
[S2] Dynamic Scene Reconstruction: Recent Advance in Real-time Rendering and Streaming, https://doi.org/10.48550/arXiv.2503.08166, fetched 2026-10-29 (unofficial)

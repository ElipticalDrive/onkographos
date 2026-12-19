# Surface and SDF-Based Representations


## Overview
Surface and SDF-based representations replace the standard volume density $\sigma$ of NeRF with a Signed Distance Function (SDF) or Unsigned Distance Function (UDF) to explicitly model scene geometry as a zero-level set [S1, unofficial][S2]. This approach enables high-fidelity surface reconstruction and mesh extraction, distinguishing itself from density-based methods that only implicitly represent geometry through opacity [S1, unofficial]. By tying density to the distance field, these methods achieve sharper surface boundaries and allow for the disentanglement of geometry and appearance via surface normals [G].

## Shared principles
The core mechanism involves mapping a 3D coordinate $\mathbf{x}$ to a scalar distance value $d(\mathbf{x})$ (or $s(\mathbf{x})$) using a neural network, typically an MLP with positional encoding [G]. This distance value is then transformed into volume density $\sigma(\mathbf{x})$ to enable standard volume rendering integration [G]. The general mapping from SDF $s$ to density $\sigma$ follows an exponential or softplus form controlled by a temperature or sparsity parameter $\beta$ [G]. Common formulations ensure $\sigma$ is high near the zero-crossing ($s=0$) and decays rapidly away from it [G]. Rendering proceeds by sampling points along a ray, evaluating the SDF/UDF, computing density, and integrating color [G].

## Subtopics

### [I2-SDF](18170-i2-sdf.md)
I2-SDF is a neural implicit framework that jointly recovers shape, radiance, and material fields from multi-view images. It distinguishes itself by decomposing radiance into material and emission components using surface-based, differentiable Monte Carlo raytracing, enabling physically based relighting. It uses a two-stage training scheme: Stage 1 trains geometry, radiance, and emission fields; Stage 2 trains material fields while freezing the others. [See [I2-SDF](18170-i2-sdf.md)]

### [SDF-based Volume Rendering with Laplacian CDF](18174-sdf-based-volume-rendering-with-laplacian-cdf.md)
This method renders geometry by predicting an SDF value $s$ and a variance parameter $\beta$, then transforming $s$ into opacity $\sigma$ using the Cumulative Distribution Function (CDF) of a Laplace distribution. It enables tight surface extraction and inverse CDF sampling. [See [SDF-based Volume Rendering with Laplacian CDF](18174-sdf-based-volume-rendering-with-laplacian-cdf.md)]

### [Explicit Mesh and Surface Reconstruction](18458-explicit-mesh-and-surface-reconstruction.md)
This family of methods extracts or optimizes an explicit polygonal mesh from implicit neural radiance fields or SDFs, enabling real-time rendering and standard geometric processing [G]. Unlike sibling methods that rely on dense volumetric integration, explicit reconstruction directly maps neural outputs to triangle meshes, often using density thresholding or distillation strategies [18147-neural-duplex-radiance-fields-ndrf.md].

### NeuralUDF
NeuralUDF reconstructs surfaces with arbitrary topologies (including open surfaces) using an Unsigned Distance Function (UDF) rather than an SDF [G]. It avoids the need for 3D ground truth by enforcing color consistency and using probabilistic models to locate surface intersections despite the UDF's non-monotonicity [G]. It computes a surface existence probability $h(t_i)$ using a logistic distribution and a visibility indicator $\hat{\Psi}(t_i)$ to handle occlusion ambiguities [G]. [See [NeuralUDF](20281-neuraludf.md)]

### [IDR (Implicit Differentiable Renderer)](20341-idr-implicit-differentiable-renderer.md)
IDR reconstructs 3D geometry and appearance by learning a neural SDF and a view-dependent renderer. It explicitly models the surface light field using surface normals, allowing effective disentanglement of geometry and appearance. Unlike methods assuming fixed poses, IDR jointly optimizes camera parameters to recover from miscalibration errors. [See [IDR](20341-idr-implicit-differentiable-renderer.md)]

### SDF-based NeRF
Uses an SDF representation instead of volume densities to reconstruct scenes from RGB-D data, converting SDF values to densities for the NeRF formulation [S1, unofficial].

### NeuS (Neural Implicit Surface)
A scene representation using two neural implicit functions encoded by MLPs to model accurate surface geometry and appearance from unconstrained Internet photos with varying lighting [S2]. It ties volume density to an SDF and reparameterizes transmittance to achieve maximal slope at the zero-crossing [S1, unofficial]. The SDF is defined as $d = \text{MLP}_{SDF}(x)$ [S2].

### Signed Surface Approximation Network
A versatile architecture for 3D surface reconstruction introduced by Rakotosaona et al. that distills volumetric representations from NeRF-driven approaches [S3].

## Background
The integration of Signed Distance Functions into neural rendering was pioneered to address the ambiguity of volume density in representing sharp surfaces [G]. Azinovic et al. [AMBG* 21] proposed using SDFs for RGB-D data [S1, unofficial]. NeuS [WLL* 21] formalized the tie between volume density and SDF, reparameterizing transmittance for unbiased surface estimation [S1, unofficial]. VolSDF [YGKL21b] introduced an alternative SDF-to-density mapping with provably bounded error [S1, unofficial].

## Sources
[S1] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S2] Neural 3D Reconstruction in the Wild, https://doi.org/10.1145/3528233.3530718, fetched 2026-10-29
[S3] A Critical Analysis of NeRF-Based 3D Reconstruction, https://doi.org/10.3390/rs15143585, fetched 2026-10-26

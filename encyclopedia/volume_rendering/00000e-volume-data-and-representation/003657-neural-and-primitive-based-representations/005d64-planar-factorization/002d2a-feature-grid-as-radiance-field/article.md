# Feature Grid as Radiance Field

Also called: Chen et al. 2022, EgoNeRF representation, TensoRF: Tensorial Radiance Fields, Tensor Decomposition for Efficient Storage, Tensor Factorization

## Overview
Feature Grid as Radiance Field (commonly known as TensoRF) is a neural radiance field representation that compactly encodes scene geometry and appearance by decomposing 3D voxel grids into low-rank tensor components [S1, S3]. It solves the high memory consumption of traditional voxel-based methods (like Plenoxels) and the slow training times of MLP-based NeRFs by factoring the feature tensor into vector and matrix factors [S1]. Unlike its sibling [K-planes](3317-k-planes.md), which uses a fixed set of orthogonal planes, TensoRF employs a more general tensor decomposition (CP or vector-matrix) that can capture complex spatial correlations with fewer parameters, achieving comparable quality to NeRF while training significantly faster (e.g., 30 minutes) [S2, unofficial].

## How it works
The method represents the radiance field using explicit feature grids for density and appearance, which are decomposed into low-rank tensor components [S3]. The input is a continuous 3D coordinate $\mathbf{x}$ and viewing direction $\mathbf{d}$; the output is volume density $\sigma(\mathbf{x})$ and color $\mathbf{c}(\mathbf{x}, \mathbf{d})$ [S3].

### Data Structures
The scene is represented by two primary feature grids:
1.  **Density Grid ($\mathcal{G}_\sigma$):** Stores volume density [S3]. In the EgoNeRF variant, this is a balanced spherical grid of resolution $2N_y^r \times N_y^\theta \times N_y^\phi$ with a single channel [S3].
2.  **Appearance Grid ($\mathcal{G}_a$):** Stores neural appearance features [S3]. In the EgoNeRF variant, this is a grid of resolution $2N_y^r \times N_y^\theta \times N_y^\phi \times C$, where $C$ is the feature dimension [S3].

These grids are decomposed using tensor factorization [S2, unofficial][S3]. The general form for a grid $\mathcal{G}$ involves summing outer products of lower-rank factors [S3]:
*   **Vector-Matrix Decomposition:** Factors are vectors and matrices [S3]. For example, $\mathcal{G}_\sigma$ is decomposed into terms like $\mathbf{v} \otimes \mathbf{M}$, where $\mathbf{v}$ is a vector and $\mathbf{M}$ is a matrix [S3].
*   **CP Decomposition:** Can also be used, representing the tensor as a sum of rank-1 components [S2, unofficial].

In the EgoNeRF implementation, the decomposition is defined over spherical coordinates $(R, \Theta, \Phi)$ and a binary attribute $y \in \{\text{Yin, Yang}\}$ [S3]:
$$
\mathcal{G}_\sigma^y = \sum_{n=1}^{N_\sigma} \mathbf{v}_{\sigma,n}^{y,R} \otimes \mathbf{M}_{\sigma,n}^{y,\Theta\Phi} + \mathbf{v}_{\sigma,n}^{y,\Theta} \otimes \mathbf{M}_{\sigma,n}^{y,\Phi R} + \mathbf{v}_{\sigma,n}^{y,\Phi} \otimes \mathbf{M}_{\sigma,n}^{y,R\Theta}
$$
$$
\mathcal{G}_a^y = \sum_{n=1}^{N_a} \mathcal{A}_{a,n}^{y,R} \otimes \mathbf{b}_{3n-2}^y + \mathcal{A}_{a,n}^{y,\Theta} \otimes \mathbf{b}_{3n-1}^y + \mathcal{A}_{a,n}^{y,\Phi} \otimes \mathbf{b}_{3n}^y
$$
where $\otimes$ denotes the outer product, and $\mathbf{v}, \mathbf{b}, \mathcal{A}, \mathbf{M}$ are the learned vector and matrix factors [S3]. The final grids are the union over $y \in Y$:
$$
\mathcal{G}_\sigma = \bigcup_{y \in Y} \mathcal{G}_\sigma^y, \quad \mathcal{G}_a = \bigcup_{y \in Y} \mathcal{G}_a^y
$$
[S3].

### Algorithm Steps
1.  **Query:** Given a 3D position $\mathbf{x}$, retrieve the feature vector from the decomposed density grid $\mathcal{G}_\sigma$ and appearance grid $\mathcal{G}_a$ using trilinear interpolation $\mathcal{T}$ [S3].
    *Note: For tensor decompositions, interpolation is applied to the individual factors (vectors/matrices) before combining them, or the combined tensor is interpolated if stored explicitly during inference [G]. The source defines the output as $\mathcal{T}(\mathcal{G}, \mathbf{x})$ [S3].*
2.  **Decode Density:** Compute volume density $\sigma(\mathbf{x})$ directly from the interpolated density features:
    $$ \sigma(\mathbf{x}) = \mathcal{T}(\mathcal{G}_\sigma, \mathbf{x}) $$
    [S3].
3.  **Decode Color:** Compute color $\mathbf{c}(\mathbf{x}, \mathbf{d})$ by feeding the interpolated appearance features and the viewing direction $\mathbf{d}$ into a small Multi-Layer Perceptron (MLP) $f_{\text{MLP}}$:
    $$ \mathbf{c}(\mathbf{x}, \mathbf{d}) = f_{\text{MLP}}(\mathcal{T}(\mathcal{G}_a, \mathbf{x}), \mathbf{d}) $$
    [S3].

### Parameters
*   **Grid Resolution:** EgoNeRF uses balanced spherical grids of resolution $2N_y^r \times N_y^\theta \times N_y^\phi$ [S3].
*   **Rank ($N_\sigma, N_a$):** The number of components in the tensor decomposition. Higher rank increases accuracy but also memory usage [S3].
*   **MLP Size:** A "tiny MLP" is used for color decoding [S3].

### Edge Cases and Pitfalls
*   **Inference Latency:** The method retains reliance on neural networks (the MLP for color and interpolation logic) for evaluating radiance, which introduces latency during inference and prevents real-time frame rates on standard hardware [S1].
*   **Memory Scaling:** While more efficient than full 3D grids, memory usage still grows with scene complexity and rank [S1].

## Subtopics

### [Masked Wavelet Representation for Compact Neural Radiance Fields](9619-masked-wavelet-representation-for-compact-neural-radiance-fi.md)
Masked Wavelet Representation (MW-NeRF) reduces the memory footprint of grid-based neural radiance fields by applying a Discrete Wavelet Transform (DWT) to grid coefficients, using a trainable binary mask to zero out unnecessary coefficients, and compressing the result with run-length and Huffman encoding. It sets itself apart from standard grid-based methods like [Feature Grid as Radiance Field](5508-feature-grid-as-radiance-field.md) by leveraging the higher sparsity of wavelet coefficients compared to spatial coefficients and per-scene optimized masking, achieving state-of-the-art performance within a 2 MB memory budget.

### [3D Bilateral Grid Slicing](10529-3d-bilateral-grid-slicing.md)
3D Bilateral Grid Slicing is a technique for storing and retrieving spatially-varying affine transformations conditioned on 3D position and color guidance, primarily used for color correction or style transfer in neural rendering. It solves the problem of view-dependent color correction by learning a continuous function that maps pixel coordinates and colors to affine matrices, allowing efficient approximation of non-linear color transformations like Image Signal Processing (ISP). It sets itself apart from its parent, [Feature Grid as Radiance Field](5508-feature-grid-as-radiance-field.md), by explicitly modeling color-space dependencies via a guidance dimension, and from siblings like [Low-rank 4D Bilateral Grid](10587-low-rank-4d-bilateral-grid.md) by operating in 3D space (2D spatial + 1D guidance) rather than 4D (3D spatial + 1D guidance).

### [DiF-Grid](19788-dif-grid.md)
DiF-Grid is a two-factor neural field representation that decomposes a radiance field into a local coefficient field and a global basis field, both implemented as 3D feature grids. It achieves state-of-the-art results on single-scene radiance field reconstruction tasks with high accuracy and efficiency. It sets itself apart from single-factor baselines (like Instant-NGP or Plenoxels) by jointly optimizing local and global factors, achieving superior compactness and quality, while using standard PyTorch instead of custom CUDA frameworks.

### Monoplanar Latent Representation
A novel, diffusion-friendly representation used for decoding volumetric density fields [S4]. It serves as the latent space for the diffusion model [S4]. It is an implicit neural representation for a volume $\mathcal{V}$ defined on the cube $[-1, 1]^3$, based on a single projection, which compresses the cloud database by sampling a window across a single projected axis to extract final features [S4]. It defines a continuous two-dimensional field of features $g: \mathbb{R}^2 \rightarrow \mathbb{R}^N$ based on a grid, where $g(x, y)$ returns a 1-dimensional vector with $N$ sampled values using bicubic interpolation [S4]. It defines a function $f(z; \mathcal{F})$ that samples the feature grid $\mathcal{F}$ at positions $z - 1 + k * \Delta$, for $k \in \{0 \dots N-1\}$, where $\Delta = 2/(N-1)$, using linear interpolation, with sampled positions constrained to $[-1, 1]$ [S4]. It applies a convolutional upsampler to increase the resolution of the feature grid to $256 \times 256 \times 64$ [S4]. The function $g$ is parameterized with a coarse grid $\theta$ of size $128 \times 128$ and 32 features [S4]. The final latent code size is about 2MB, resulting in a 50x compression compared to the 100MB memory consumption of a single cloud [S4].

## Operating characteristics
*   **Time Complexity:** Training is significantly faster than MLP-based NeRFs, with TensoRF training in approximately 30 minutes [S2, unofficial].
*   **Memory Complexity:** The low-rank tensor factorization reduces space complexity from $O(n^3)$ for full 3D grids to $O(n^2)$ [S3].
*   **Measured Performance:** Comparable quality to NeRF with much lower memory usage [S2, unofficial].
*   **Strengths:** Memory-efficient and fast training [S1][S2, unofficial].
*   **Limitations:** Retains reliance on neural networks for evaluation, introducing inference latency and preventing real-time frame rates on standard hardware [S1]. Requires considerable memory and computation as scene complexity increases [S1].

## Background
The method was introduced by Chen et al. in 2022 under the name TensoRF [S1][S2, unofficial]. It expands on voxel-based techniques, including Plenoxels, by compactly representing radiance fields via tensor decomposition [S1]. The approach factors complete 3D voxel grids into low-rank tensor components across spatial dimensions rather than storing them whole, significantly reducing memory consumption while preserving expressive power [S1]. It is used in various neural rendering applications, including egocentric view synthesis (EgoNeRF) [S3] and diffusion-based volume generation (Monoplanar Latent Representation) [S4].

## Sources
[S1] Optimization of 3D Gaussian Splatting for Accurate Image Reconstruction, https://doi.org/10.59232/dst-v4i2p101, fetched 2026-10-26
[S2] Neural Rendering — Technologies & Tricks, https://www.chengjianglong.com/ml/3D-Neural_Rendering_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S3] Balanced Spherical Grid for Egocentric View Synthesis, https://doi.org/10.1109/cvpr52729.2023.01592, fetched 2026-10-29
[S4] Light Transport-aware Diffusion Posterior Sampling for Single-View Reconstruction of 3D Volumes, https://arxiv.org/abs/2501.05226v3, fetched 2026-10-26

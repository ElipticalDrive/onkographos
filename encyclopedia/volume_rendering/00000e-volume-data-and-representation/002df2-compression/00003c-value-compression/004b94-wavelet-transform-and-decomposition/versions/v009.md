# Wavelet Transform and Decomposition

Also called: Wavelet Decomposition for Volume Rendering

## Overview
Wavelet Transform and Decomposition is a family of value compression techniques that decompose a volumetric scalar field into a hierarchy of coefficients representing different frequency bands, enabling multi-resolution access and efficient storage [S1]. Unlike pyramidal decomposition methods which oversample the volume by storing full-resolution detail bands alongside coarser approximations, wavelet-based methods typically maintain a compact representation without increasing the total data capacity [S1]. The family encompasses various filter banks and decomposition strategies tailored for specific data characteristics and compression goals [G].

## Shared principles
See [Value compression](6-value-compression.md) for the shared principles of this family.

## Subtopics

### [Triadic frequency band decomposition](828-triadic-frequency-band-decomposition.md)
Triadic frequency band decomposition is a lossy compression method that partitions a scalar field into disjoint $4^3$ blocks, decomposes each block into a multiresolution representation of three frequency bands (high-frequency differences, mid-frequency differences, and mean), and encodes these into vectors of length 64, 8, and 1 respectively. It relies on hardware-friendly dependent texture fetches for on-chip decoding. It is chosen when GPU-based rendering with limited memory bandwidth requires block-local, hardware-accelerated decompression. See [Triadic frequency band decomposition](828-triadic-frequency-band-decomposition.md).

### [Laplacian Pyramid](2250-laplacian-pyramid.md)
The Laplacian Pyramid is a multiresolution decomposition technique that represents a volume by a coarse approximation and a set of detail residuals (deltas) between the original data and a prediction derived from the coarser level. It solves the problem of high inter-pixel correlation in volume data by decorrelating the signal, concentrating values around zero to reduce entropy and enable efficient compression. A known characteristic of the scheme is oversampling, as it stores a low-resolution version alongside full-resolution difference signals. It is chosen when a simple, invertible pyramid structure is needed for visualization, accepting the redundancy for ease of implementation. See [Laplacian Pyramid](2250-laplacian-pyramid.md).

### [Wavelet Kernel Selection](7035-wavelet-kernel-selection.md)
Wavelet Kernel Selection determines the specific filter coefficients used in the separable 1D filter bank of a wavelet transform for volume data compression. It solves the trade-off between computational reversibility and energy compaction efficiency, selecting between integer-based kernels for lossless coding and floating-point kernels for lossy coding. It is distinguished from sibling methods by its focus on the specific algebraic properties of the basis functions (e.g., vanishing moments, orthogonality) rather than the hierarchical decomposition structure itself. It is chosen when the compression mode (lossless vs. lossy) and data characteristics (e.g., axial resolution) dictate specific filter requirements. See [Wavelet Kernel Selection](7035-wavelet-kernel-selection.md).

### [Q2 Finite Element Compression](17905-q2-finite-element-compression.md)
Q2 Finite Element Compression is a compression scheme for multidimensional functions that uses a hierarchical basis of quadratic polynomials (Q2) to decompose a function into coarse coefficients and detail coefficients, allowing sparse storage based on a threshold. It is chosen when the volume data is naturally defined on a finite element mesh or when polynomial approximation offers better sparsity than linear wavelets. See [Q2 Finite Element Compression](17905-q2-finite-element-compression.md).

### [WaveRange Compression](23742-waverange-compression.md)
WaveRange Compression is a data compression workflow for 3D atmospheric simulation restart files that maximizes compression ratio by concatenating decomposed sub-domains into a single 3D array per field before applying a wavelet transform and range coding. It differs from independent sub-domain processing by leveraging global statistical properties to achieve higher compression, at the cost of increased memory usage and sequential execution requirements. It is chosen for large-scale scientific simulations where global compression efficiency outweighs the memory overhead. See [WaveRange Compression](23742-waverange-compression.md).

### [Multiplicative Multiresolution Decomposition](23798-multiplicative-multiresolution-decomposition.md)
Multiplicative Multiresolution Decomposition (MMD) is a nonlinear filter bank technique for volumetric image compression that exploits multiplicative relationships between pixel pairs to generate low and high frequency coefficients. It is designed to produce many zero coefficients in homogeneous regions, similar to wavelet transforms, but achieves this through a nonlinear ratio-based analysis rather than linear convolution. Unlike linear wavelet transforms which rely on additive differences, MMD uses a multiplicative structure to enhance sparsity in medical images, which often contain large uniform areas. It is chosen when the data exhibits strong multiplicative correlations in homogeneous regions. See [Multiplicative Multiresolution Decomposition](23798-multiplicative-multiresolution-decomposition.md).

### Coarse-to-fine measurement integrator
A specialized integration algorithm that speeds up measurement integration by adapting to observed structure, while guaranteeing results identical to a naive highest-resolution integrator across the entire field of view [S2]. It exploits a hierarchical measurement update approach that uses information provided by the map itself to accelerate integration [S2]. It derives an error bound to enable early stopping during the coarse-to-fine observation integration process [S2]. It skips updates that do not change the state of the map to achieve further performance improvements [S2]. This method is used in wavelet-based volumetric mapping frameworks to efficiently update occupancy posteriors [S2].

### Bayesian occupancy posterior update in wavelet domain
This method incrementally updates the map's Bayesian occupancy posterior at each point $x$ by adding the sensor log-odds term to the prior log-odds [S2]. It performs the update directly in the compressed wavelet representation, enabled by the linearity of the wavelet transform [S2]. The update follows the formula:
$$ L_p(m_x | z_{1:t}) = L_p(m_x | z_{1:t-1}) + L_s(m_x | z_t) $$
where $L_p(m_x | z_{1:t})$ is the log-odds occupancy posterior at spatial point $x$ in map $m$ after measurements $z_{1:t}$, $L_p(m_x | z_{1:t-1})$ is the prior log-odds from previous measurements, and $L_s(m_x | z_t)$ is the log-odds contribution of the new beam endpoint measurement $z_t$ [S2]. This allows for efficient, consistent map updates without manual compression passes [S2].

### WaveRange Software Architecture
WaveRange is a C/C++ software framework providing standalone executables and a library interface for compressing and reconstructing floating-point simulation data via wavelet transform and range coding [S3]. It reads input floating-point data files, calls `encoding_wrap` or `encoding_wrap_f` to compress, and writes output files; for reconstruction, it calls `decoding_wrap` or `decoding_wrap_f` [S3]. Disk I/O is handled by the user when used as a library [S3]. The lower-level functions for discrete wavelet transform and range coding are in C, stored in `waveletcdf97_3d/` and `rangecod/` respectively [S3]. The C++ code in `core/` implements the data flow [S3]. The FluSI interface requires the HDF5 library, while generic and MSSG interfaces have no external dependencies [S3].

## Background
Wavelet decomposition for volume rendering was described by K. G. Nguyen and D. Saupe [S1]. The technique is derived from wavelet transformations which use a set of basic functions called wavelets to reconstruct the original signal, linked into a hierarchy that allows accessing the volume or part of it at different resolutions [S1]. It is used in the context of DICOM image visualization and lossless compression methods for medical images [S1]. The algorithm computes a tree from leaves to a common root, storing the volume at increasing resolutions [S1]. The benefit of using this decomposition is that it doesn't increase the capacity of the volume like pyramidal decomposition [S1]. It can be used to implement lossy compression by setting a threshold for the high-pass filter which will discard too fine a detail [S1]. Calculation time is strongly influenced by image size, quality, and the selected filter [S1].

## Sources

[S1] Innovative Computing Systems in Volume Rendering for the Medical Images, https://doi.org/10.1145/3003733.3003752, fetched 2026-11-01
[S2] Efficient volumetric mapping of multi-scale environments using wavelet-based compression, https://zenodo.org/records/7993757, fetched 2026-10-27
[S3] WaveRange: wavelet-based data compression for three-dimensional numerical simulations on regular grids, https://doi.org/10.1007/s12650-021-00813-8, fetched 2026-10-29

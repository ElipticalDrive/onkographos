# Wavelet Transform and Decomposition

Also called: Wavelet Decomposition for Volume Rendering

## Overview
Wavelet Transform and Decomposition is a family of compression and multi-resolution techniques that decompose a volume $V$ into a hierarchy of coefficients using wavelet basis functions, enabling access to data at varying resolutions [S1]. It solves the problem of large memory footprint and slow rendering of volumetric datasets by providing a sparse, hierarchical representation where coarse structures are stored at the root and fine details are deeper in the tree [S1]. Unlike pyramidal decomposition, which increases the total data capacity due to oversampling, wavelet decomposition maintains or reduces storage size while supporting efficient lossy compression via thresholding of high-frequency detail coefficients [S1].

## Shared principles
All methods in this family share the mechanism of decomposing the input volume $V$ into a set of coefficients $C$ using a linear transform, followed by encoding and optional decoding for rendering [S1]. 
1. **Transform:** The volume is decomposed using a separable 1D filter bank applied along each axis [G]. For a 3D volume, this results in subbands representing different frequency components [G]. In wavelet transforms, these are typically approximation (low-pass) and detail (high-pass) coefficients [G]. In Laplacian pyramids, they are detail residuals between levels of a Gaussian pyramid [see [Wavelet and Pyramid Transforms](3856-wavelet-and-pyramid-transforms.md)].
2. **Hierarchy:** The decomposition is recursive [S1]. The approximation subband from level $j$ is further decomposed at level $j+1$, creating a tree-like structure of coefficients [S1]. This allows for multi-resolution access, where coarse data is available at the root and fine details are deeper in the tree [see [Value compression](6-value-compression.md)].
3. **Quantization and Entropy Encoding:** Coefficients are quantized (lossy) or kept precise (lossless) [S1].
4. **Reconstruction:** To render, the necessary coefficients are decoded and the inverse transform is applied [G]. This can be done globally (full reconstruction) or locally (block-wise or point-wise) to support adaptive resolution rendering [G].

## Subtopics

### [Triadic frequency band decomposition](828-triadic-frequency-band-decomposition.md)
Partitions volume into $4^3$ blocks and decomposes them into three frequency bands (high, mid, mean) encoded via vector quantization into codebooks. Chosen for hardware-friendly dependent texture fetches.

### [Laplacian Pyramid](2250-laplacian-pyramid.md)
Represents volume as coarse approximation plus detail residuals (deltas) between original and prediction from coarser level. Chosen for oversampled representation guaranteeing perfect reconstruction through simple addition, unlike orthogonal wavelets.

### [Wavelet Kernel Selection](7035-wavelet-kernel-selection.md)
Determines specific filter coefficients (e.g., Haar, 5x3, 9x7) for the separable 1D filter bank. Chosen to trade off computational reversibility (lossless) vs energy compaction efficiency (lossy).

### [Q2 Finite Element Compression](17905-q2-finite-element-compression.md)
Decomposes function into coarse and detail coefficients using a hierarchical basis of quadratic polynomials. Chosen for linear complexity and efficient parallelization through local operations, unlike separable filter banks.

### [WaveRange Compression](23742-waverange-compression.md)
Concatenates decomposed sub-domains into a single 3D array before applying wavelet transform and range coding. Chosen for maximizing compression ratio in atmospheric simulation restart files by leveraging global statistical properties.

### [Multiplicative Multiresolution Decomposition](23798-multiplicative-multiresolution-decomposition.md)
Nonlinear filter bank exploiting multiplicative relationships between pixel pairs to generate coefficients. Chosen for producing many zero coefficients in homogeneous regions (e.g., medical images) via nonlinear ratio-based analysis.

### Coarse-to-fine measurement integrator
A specialized integration algorithm that speeds up measurement integration by adapting to observed structure, while guaranteeing results identical to a naive highest-resolution integrator across the entire field of view [S2]. It exploits a hierarchical measurement update approach that uses information provided by the map itself to accelerate integration [S2]. It derives an error bound to enable early stopping during the coarse-to-fine observation integration process [S2]. It skips updates that do not change the state of the map to achieve further performance improvements [S2].

### Bayesian occupancy posterior update in wavelet domain
Performs incremental updates to the map's Bayesian occupancy posterior at each point $x$ by adding the sensor log-odds term to the prior log-odds [S2]. The update is performed directly in the compressed wavelet representation, enabled by the linearity of the wavelet transform [S2]. The update formula is $L_p(m_x | z_{1:t}) = L_p(m_x | z_{1:t-1}) + L_s(m_x | z_t)$, where $L_p(m_x | z_{1:t})$ is the log-odds occupancy posterior at spatial point $x$ in map $m$ after measurements $z_{1:t}$, $L_p(m_x | z_{1:t-1})$ is the prior log-odds from previous measurements, and $L_s(m_x | z_t)$ is the log-odds contribution of the new beam endpoint measurement $z_t$ [S2].

### WaveRange Software Architecture
A C/C++ software framework providing standalone executables and a library interface for compressing and reconstructing floating-point simulation data via wavelet transform and range coding [S3]. The workflow involves reading input floating-point data files, calling `encoding_wrap` or `encoding_wrap_f` to compress, writing output files, and for reconstruction, calling `decoding_wrap` or `decoding_wrap_f` and writing reconstructed data, with disk I/O handled by the user when used as a library [S3]. The HDF5 library is required only for the FluSI interface; generic and MSSG interfaces have no external dependencies [S3]. The directory structure includes `waveletcdf97_3d/` and `rangecod/` for lower-level C functions, `core/` for C++ code implementing `void encoding_wrap` and `void decoding_wrap`, and interface-specific directories `generic/`, `flusi/`, `mssg/` with executables in `bin/generic/`, `bin/flusi/`, `bin/mssg/` and library files in `bin/lib/` [S3].

## Background
Wavelet decomposition for volume rendering was described by K. G. Nguyen and D. Saupe [S1]. It is used in the context of DICOM image visualization and lossless compression methods for medical images [S1]. The technique is derived from wavelet transformations which use a set of basic functions called wavelets to reconstruct the original signal [S1]. These wavelets are linked into a hierarchy which allows accessing the volume or part of it at different resolutions [S1]. The algorithm computes a tree from leaves to a common root, storing the volume at increasing resolutions [S1]. The benefit of using this decomposition is that it doesn't increase the capacity of the volume like pyramidal decomposition [S1]. Calculation time is strongly influenced by image size, quality, and the selected filter, which can be a perturbation factor [S1].

## Sources
[S1] Innovative Computing Systems in Volume Rendering for the Medical Images, https://doi.org/10.1145/3003733.3003752, fetched 2026-11-01
[S2] Efficient volumetric mapping of multi-scale environments using wavelet-based compression, https://zenodo.org/records/7993757, fetched 2026-10-27
[S3] WaveRange: wavelet-based data compression for three-dimensional numerical simulations on regular grids, https://doi.org/10.1007/s12650-021-00813-8, fetched 2026-10-29

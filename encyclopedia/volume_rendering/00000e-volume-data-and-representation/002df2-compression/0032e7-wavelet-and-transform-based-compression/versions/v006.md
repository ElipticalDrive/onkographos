# Wavelet and Transform-based Compression

Also called: Transform-based Volume Compression, Linear Transform Compression

## Overview
This family compresses volumetric data by applying linear transforms (such as wavelets, pyramids, or tensor decompositions) to decorrelate spatial or spatio-temporal redundancy, followed by quantization and entropy coding [G]. It solves the problem of large memory footprints and bandwidth bottlenecks in volume rendering by exploiting the frequency characteristics and global coherence of the data [G]. What sets it apart from its siblings is its reliance on global or block-wise linear transforms to decorrelate data, as opposed to [Predictive and Differential Coding](4393-predictive-and-differential-coding.md) which operates on spatial residuals, or [Structural and Geometric Compression](4959-structural-and-geometric-compression.md) which encodes explicit geometric primitives [G].

## Shared principles
All methods in this family share the mechanism of decomposing the input volume $V$ into a set of coefficients $C$ using a linear transform, followed by encoding and optional decoding for rendering [G].

1.  **Transform:** The volume is decomposed using a separable 1D filter bank applied along each axis [G]. For a 3D volume, this results in subbands representing different frequency components [G]. In wavelet transforms, these are typically approximation (low-pass) and detail (high-pass) coefficients [G]. In Laplacian pyramids, they are detail residuals between levels of a Gaussian pyramid [G].
2.  **Hierarchy:** The decomposition is recursive [G]. The approximation subband from level $j$ is further decomposed at level $j+1$, creating a tree-like structure of coefficients [G]. This allows for multi-resolution access, where coarse data is available at the root and fine details are deeper in the tree [G].
3.  **Quantization and Entropy Encoding:** Coefficients are quantized (lossy) or kept precise (lossless) [G]. Entropy coding (e.g., Huffman, Arithmetic, Run-Length) is applied to the quantized or raw coefficients to produce the compressed bitstream [G].
4.  **Reconstruction:** To render, the necessary coefficients are decoded and the inverse transform is applied [G]. This can be done globally (full reconstruction) or locally (block-wise or point-wise) to support adaptive resolution rendering [G].

## Subtopics

### [Value compression](6-value-compression.md)
Value compression refers to the family of techniques that compress volumetric data by transforming the scalar field into a set of coefficients (typically via wavelets, pyramids, or other linear transforms), quantizing these coefficients, and encoding them. It solves the problem of large memory footprints and bandwidth bottlenecks in volume rendering by exploiting the spatial coherence and frequency characteristics of the data. What sets it apart from its siblings is its reliance on global or block-wise linear transforms to decorrelate data, as opposed to [Predictive and Differential Coding](4393-predictive-and-differential-coding.md) which operates on spatial residuals, or [Structural and Geometric Compression](4959-structural-and-geometric-compression.md) which encodes explicit geometric primitives.

### [Wavelet and Pyramid Transforms](3856-wavelet-and-pyramid-transforms.md)
This family of methods compresses volumetric data by decomposing the input volume into a hierarchy of coefficients using linear transforms, enabling multi-resolution access and efficient storage [G]. Unlike blockwise methods that process disjoint regions independently, these techniques typically apply separable filter banks recursively across the entire volume or along specific axes to exploit global correlations [G]. They differ from [Tensor-Train Decomposition](14070-tensor-train-decomposition-for-4d-volumes.md) by using fixed orthogonal or biorthogonal bases rather than low-rank tensor factorizations, and from [Blockwise Wavelet Compression](6100-blockwise-wavelet-compression.md) by handling boundary conditions and global coherence without explicit block partitioning in the base case [G].

### [Blockwise Wavelet Compression](6100-blockwise-wavelet-compression.md)
Blockwise Wavelet Compression is a compression technique that splits 3D volumetric data into small blocks of equal size, which are compressed and uncompressed individually along the three axes. It sets itself apart from global wavelet methods by isolating frequency decomposition to independent spatial blocks, and differs from hierarchical variants by applying the transform directly to each block without recursively decomposing low-frequency subbands.

### [Tensor-Train Decomposition for 4D Volumes](14070-tensor-train-decomposition-for-4d-volumes.md)
TT4D is a memory- and time-efficient lossy compression technique for four-dimensional (4D) time-varying volume data based on the Tensor-Train (TT) decomposition. It solves the problem of interactive visualization of large-scale, time-varying volumetric data by enabling random-access decoding of individual time steps without reconstructing the entire 4D tensor into memory. It sets itself apart from its siblings, such as [Value compression](6-value-compression.md) and [Blockwise Wavelet Compression](6100-blockwise-wavelet-compression.md), by guaranteeing fixed-rate compression and random-access patterns through linear tensor cores, avoiding variable-bit length encoding or vector quantization. Unlike [Wavelet and Pyramid Transforms](3856-wavelet-and-pyramid-transforms.md) which rely on hierarchical subbands, TT4D factorizes the data into a chain of low-order cores, allowing for efficient subsampling during decomposition and on-the-fly GPU-based reconstruction.

### [Wavelet-based compression rendering](16171-wavelet-based-compression-rendering.md)
Wavelet-based compression rendering integrates volume rendering with wavelet compression to exploit the multiresolution hierarchy of the wavelet transform for data compression and rendering. It addresses the challenge of efficiently rendering large volumetric datasets by leveraging the wavelet domain's local frequency variance to identify and skip rendering in homogeneous areas. While early implementations did not focus on rendering acceleration, the method's potential lies in exploiting this variance to reduce computational load.

### PCA Compression for Voxel Maps
- **Step:** Produce PCA basis using dimensionality reduction tools from scikit-learn. Encode sub-volumes by projecting them onto the PCA basis to generate a descriptor of dimension $d$. Decode by reconstructing the sub-volume from the descriptor using the PCA basis [S1].
- **Parameter:** Number of components ($d$): 32, 64, or 128. Best reconstruction performance observed at 128 components [S1].
- **Pitfall:** PCA reconstruction may produce blocking artifacts (visible as tiles) and non-monotonic distance fields away from the surface, causing gradients to point in wrong directions [S1].
- **Number:** Reconstruction Error (MSE) for PCA 128: $26.88 \pm 2.57$. Mean ATE for PCA 128: $0.56 \pm 0.68$ m [S1].
- **Comparison:** PCA encoders produce better reconstruction results than ANN encoders in all experiments [S1].

## Background
The application of linear transforms for volume compression has evolved from global wavelet methods to block-wise and tensor-based approaches to handle scalability and time-varying data [G]. More recently, unsupervised learning techniques like PCA have been applied to voxel maps for robotics, demonstrating that linear projections can outperform neural auto-encoders in reconstruction fidelity for specific spatial data [S1].

## Sources
[S1] Compressed Voxel-Based Mapping Using Unsupervised Learning, https://doi.org/10.3390/robotics6030015, fetched 2026-10-26

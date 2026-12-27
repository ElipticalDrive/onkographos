# Wavelet and Pyramid Transforms

Also called: Transform-based Volume Compression, Multiresolution Wavelet Compression

## Overview
This family of methods compresses volumetric data by decomposing the input volume into a hierarchy of coefficients using linear transforms, enabling multi-resolution access and efficient storage [G]. Unlike blockwise methods that process disjoint regions independently, these techniques typically apply separable filter banks recursively across the entire volume or along specific axes to exploit global correlations [G]. They differ from [Tensor-Train Decomposition](14070-tensor-train-decomposition-for-4d-volumes.md) by using fixed orthogonal or biorthogonal bases rather than low-rank tensor factorizations, and from [Blockwise Wavelet Compression](6100-blockwise-wavelet-compression.md) by handling boundary conditions and global coherence without explicit block partitioning in the base case [G].

## Shared principles
All methods in this family share the mechanism of decomposing the input volume $V$ into a set of coefficients $C$ using a linear transform, followed by encoding and optional decoding for rendering [G].

1.  **Transform:** The volume is decomposed using a separable 1D filter bank applied along each axis [G]. For a 3D volume, this results in subbands representing different frequency components [G]. In wavelet transforms, these are typically approximation (low-pass) and detail (high-pass) coefficients [G]. In Laplacian pyramids, they are detail residuals between levels of a Gaussian pyramid [G].
2.  **Hierarchy:** The decomposition is recursive [G]. The approximation subband from level $j$ is further decomposed at level $j+1$, creating a tree-like structure of coefficients [G]. This allows for multi-resolution access, where coarse data is available at the root and fine details are deeper in the tree [G].
3.  **Quantization and Entropy Encoding:** Coefficients are quantized (lossy) or kept precise (lossless) [G]. Entropy coding (e.g., Huffman, Arithmetic, Run-Length) is applied to the quantized or raw coefficients to produce the compressed bitstream [G].
4.  **Reconstruction:** To render, the necessary coefficients are decoded and the inverse transform is applied [G]. This can be done globally (full reconstruction) or locally (block-wise or point-wise) to support adaptive resolution rendering [G].

## Subtopics

### [Laplacian Pyramid Volume Rendering](2261-laplacian-pyramid-volume-rendering.md)
A direct volume rendering technique that compresses 3D volume data using a Laplacian pyramid decomposition, allowing voxel values to be reconstructed on-the-fly during ray tracing. Unlike orthogonal wavelet subbands, this method constructs a pyramid of detail residuals between levels of a Gaussian pyramid, facilitating multiresolution access and efficient caching of reconstructed voxels. It is particularly suited for Direct Volume Rendering (DVR) applications where memory bandwidth is a bottleneck, as it reduces redundant reconstruction by maintaining a cache of recently accessed voxels.

### [L2 Norm Wavelet Compression](3542-l2-norm-wavelet-compression.md)
A lossy data compression method for volume data that selects a subset of wavelet coefficients to minimize the $L_2$ error norm of the reconstructed signal relative to the original. It solves the problem of reducing storage and bandwidth requirements for large volumetric datasets while providing a guaranteed upper bound on the reconstruction error. It differs from its siblings, such as [Laplacian Pyramid Volume Rendering](2261-laplacian-pyramid-volume-rendering.md) and [B-spline Wavelet Compression](5377-b-spline-wavelet-compression.md), by using a fixed orthonormal basis (typically Haar) and a magnitude-based thresholding strategy that directly optimizes the squared error sum, rather than using predictive coding or different basis functions.

### [B-spline Wavelet Compression](5377-b-spline-wavelet-compression.md)
A multiresolution data compression method that decomposes volumetric or scalar data into scaling (approximation) and wavelet (detail) coefficients using B-spline basis functions. It solves the problem of efficiently representing smooth volumetric data while maintaining linear computational complexity, which is not guaranteed for general bi- or semi-orthogonal wavelets. It sets itself apart from standard orthogonal wavelet transforms by utilizing a modified decomposition scheme that handles the non-compact support of B-spline dual functions, ensuring numerical stability and exact reconstruction.

### [Wavelet Slice Compression (Video Coding Approach)](5379-wavelet-slice-compression-video-coding-approach.md)
This method compresses 3D volumetric data by treating the volume as a sequence of correlated 2D slices, exploiting temporal and spatial coherence similar to video coding techniques.

### [Biorthogonal Wavelet Compression](5381-biorthogonal-wavelet-compression.md)
A lossy and lossless volume data compression method that partitions volumetric data into blocks and applies a multilevel biorthogonal wavelet transform to each block independently. It achieves variable compression ratios by discarding the least significant wavelet coefficients (thresholding) while preserving reconstruction quality.

### [Wavelet Compression (Haar Basis)](5779-wavelet-compression-haar-basis.md)
A compression method that expresses an original set of data using a smaller set of coefficients via the Haar wavelet basis, supporting both lossy and lossless modes. It solves the problem of storing and transmitting large volumetric datasets by exploiting sparsity: most wavelet coefficients are small and can be discarded with minimal visual impact. The method relies on the simplest orthogonal wavelet basis, offering fast retrieval and straightforward implementation. It builds on the shared principles of [Value compression](6-value-compression.md) and [Wavelet and Pyramid Transforms](3856-wavelet-and-pyramid-transforms.md) [G].

### [Discrete Wavelet Packet Transform](6049-discrete-wavelet-packet-transform.md)
The Discrete Wavelet Packet Transform (DWPT) is a wavelet-based compression method that provides a richer decomposition than the standard Discrete Wavelet Transform (DWT) by recursively decomposing both the detail and approximation coefficients at each level. It is primarily applied in volume segmentation rather than volume rendering.

### [3D Discrete Wavelet Transform](6083-3d-discrete-wavelet-transform.md)
The 3D Discrete Wavelet Transform (3D DWT) is a multiresolution decomposition technique that serves as a straightforward extension of the 2D algorithm to 3D data. It solves the problem of efficiently compressing and representing volumetric data by exploiting correlations across all three dimensions. Unlike its siblings, such as [Laplacian Pyramid Volume Rendering](2261-laplacian-pyramid-volume-rendering.md) which uses Gaussian smoothing, or [L2 Norm Wavelet Compression](3542-l2-norm-wavelet-compression.md) which focuses on specific norm optimizations, the standard 3D DWT provides a general-purpose, separable basis for multi-resolution analysis. It serves as the foundational transform for advanced coding schemes like [3-D SPIHT](8260-3-d-spiht.md) and [Optimized 3D Wavelet Transform](16208-optimized-3d-wavelet-transform.md).

### [Block-based intra-band prediction](7449-block-based-intra-band-prediction.md)
Block-based intra-band prediction is a lossless compression technique applied to wavelet coefficients to exploit remaining anatomical symmetry correlations that persist after multi-level decomposition. It sets itself apart from standard wavelet compression by introducing a spatial search for geometrically transformed copies of previously encoded blocks within the same sub-band, rather than relying solely on temporal or inter-band dependencies. While effective for CT images with strong edges, it is not a generic tool and fails to provide benefits for MRI or Ultrasound data.

### [Lifting-Based Temporal Wavelet Transform](8249-lifting-based-temporal-wavelet-transform.md)
The Lifting-Based Temporal Wavelet Transform is a method for compressing volumetric data by applying a 1-D wavelet transform along the temporal axis of a volume dataset. It solves the problem of boundary artifacts and severe quality degradation that occur when independent Groups of Pictures (GOPs) are encoded separately in lossy decoding modes. Unlike standard block-based temporal transforms that require buffering entire GOPs, this method uses a memory-constrained lifting scheme to process long sequences continuously, avoiding artificial GOP boundaries.

### [Independent vectors in every channel](8628-independent-vectors-in-every-channel.md)
A multiresolution compression scheme that extracts $k$-dimensional vectors independently within each channel of the wavelet decomposition hierarchy, without correlating data across different resolution levels. It solves the trade-off between compression ratio and reconstruction quality by treating each subband separately, yielding higher signal-to-noise ratio (SNR) at high compression ratios compared to cross-scale methods, though it suffers a significant drop in compression ratio when higher detail levels are included in reconstruction.

### [Mask Compression Pipeline](9683-mask-compression-pipeline.md)
The Mask Compression Pipeline is a multi-stage lossless compression method applied to binarized learnable masks to reduce storage size while preserving the sparsity pattern learned during training. It solves the problem of efficiently storing sparse binary masks in neural field representations like TensoRF and TriPlane. Unlike general volume data compression, it operates specifically on the binary mask structure, using 8-bit casting, Run-Length Encoding (RLE), and Huffman coding to achieve significant size reduction without impacting reconstruction quality.

### [Shearlet Transform](10813-shearlet-transform.md)
The Shearlet Transform is a GPU-accelerated implementation of the Alpha Shearlet transform that computes Fourier coefficients once at initialization and performs all subsequent operations on the GPU to allow parallel batch processing. It differs from the AlphaTransforms library by offloading all post-initialization operations to the GPU. Builds on the shared principles of [Value compression](6-value-compression.md).

### [Dual-Tree Complex Wavelet Transform](12543-dual-tree-complex-wavelet-transform.md)
The Dual-Tree Complex Wavelet Transform (DTCWT) is a wavelet transform that employs two real discrete wavelet transforms (DWTs) to compute the real and imaginary parts of the transform. In the context of volume rendering and compression, it serves as a direction-aware representation method that decomposes data into oriented subbands, allowing for efficient storage and reconstruction of spatial details.

### [Region of Interest Update Protocol](16206-region-of-interest-update-protocol.md)
The Region of Interest (ROI) Update Protocol enables interactive isosurface extraction from wavelet-compressed volume data by maintaining a low-resolution global view and a high-resolution local view. It avoids full-volume reconstruction by selectively processing only the high-resolution region and its boundary. A cushion region is used to handle transitions between resolution levels during isosurface extraction.

### [Piecewise-Linear Haar Transform](17593-piecewise-linear-haar-transform.md)
The Piecewise-Linear Haar (PLHaar) transform is an $n$-bit to $n$-bit reversible wavelet transform used for volume data compression that eliminates dynamic range expansion while preserving continuity. Unlike the standard Haar transform, which expands the dynamic range of coefficients, PLHaar maps input values directly to output values within the same bit-width, making it suitable for hardware-constrained environments. It is distinct from its siblings, such as the [S-Transform](5377-b-spline-wavelet-compression.md) and [CFH Transform](5381-biorthogonal-wavelet-compression.md), because it is continuous and an involution, allowing it to be used for both lossy and lossless compression without the discontinuities or aliasing artifacts that plague other integer-to-integer methods.

### [Foveated Volume Extraction in Wavelet Domain](20675-foveated-volume-extraction-in-wavelet-domain.md)
Foveated Volume Extraction in Wavelet Domain is a method to extract a subset of wavelet coefficients ($W_f$) required to reconstruct a Region of Interest (ROI) at various resolution layers, reducing data size for transmission. It solves the problem of transmitting and rendering high-resolution 3D volume data (such as CT or MRI scans) over networks by focusing computational and bandwidth resources on a user-specified area of interest. Unlike global compression methods that treat all coefficients equally, this method leverages the hierarchical structure of the wavelet transform to identify and prioritize coefficients based on their spatial proximity to a defined "fovea" center.

### Modified Dyadic Wavelet with Rice Coding
- [S1] A method using a modified 3-D dyadic wavelet transform tailored to volumetric medical images and an optimized Rice code of very low complexity for scalable lossless coding.

### 3D Orthogonal Wavelet Approximation
- [S2, unofficial] A three dimensional wavelet approximation for volume data sets presented by Shigeru Muraki [12].
- [S2, unofficial] Build a 3D orthogonal wavelet basis by using all possible tensor products of one dimensional basis function.
- [S2, unofficial] Apply wavelet transforms to volume data to compute wavelet coefficients.
- [S2, unofficial] Remove insignificant coefficients and only use the remaining coefficients.
- [S2, unofficial] Reconstruct an approximation of the original data from the remaining coefficients.

### Volumetric Decomposition Structure
- [S3] A labeling notation (x,y,z) representing the number of 1D-DWT decompositions along Horizontal (H), Vertical (V), and Axial (A) dimensions, using the Mallat decomposition structure.
- [S3] Recommended in-slice (XY) decomposition levels: Generally, four levels suffice to efficiently compress images in lossless scenarios.
- [S3] Recommended axial (Z) decomposition levels: Near-optimal efficiency for lossless 5x3 is reached at two levels; for some images, a single decomposition suffices. The bit-rate difference between two levels and the best case is below 0.01 bpp [S3].
- [S3] Performing more decomposition levels than necessary increases processor/memory load and reduces random-access efficiency due to larger support widths.
- [S3] Lossless bit-rate increase relative to (6,6,0) decomposition: Varies by image and number of in-slice decompositions using 5x3 kernel.
- [S3] Lossless bit-rate increase relative to (4,4,4) decomposition: Varies by image and number of axial decompositions using 5x3 kernel.

### Wavelet Transform on Polygon Meshes
- [S4] Compute the wavelet transform by repeated decomposition, starting with a fine resolution and terminating at the coarse resolution of a base polygon.
- [S4] For a regular, rectilinear mesh, apply the corresponding one-dimensional operation to the rows and columns.
- [S4] To optimize, change the order of computation in an s-lift operation so that every vertex is modified only once, rather than updating vertices v twice.
- [S4] Store the coordinates of the base vertices, the connectivity of the base mesh, and the wavelet coefficients. Quantize the wavelet coefficients and compress them using arithmetic coding [S4].
- [S4] Wavelet coefficients have two coordinates, representing points and vectors in the plane.
- [S4] For mesh boundaries, all boundary vertices must be transformed by the one-dimensional lifting operations (equations 3.2 and 3.3) to ensure correct transformation.
- [S4] The operations are well-defined for extraordinary vertices (vertices that do not have four incident edges) and for arbitrary polygons in a base mesh.

## Background
Wavelet-based compression for volume data emerged in the late 1990s and early 2000s as a response to the growing size of volumetric datasets in medical imaging and scientific visualization [G]. Early work by Guthe et al. [S2, unofficial] demonstrated hierarchical wavelet representations that allowed for high compression ratios (e.g., 30:1) without noticeable artifacts, enabling large datasets to fit in main memory. Shigeru Muraki [S2, unofficial] presented a 3D orthogonal wavelet approximation using tensor products of 1D basis functions. The application of wavelets to volume rendering specifically gained traction with methods like the Laplacian Pyramid approach [S1][S2, unofficial][S3], which facilitated on-the-fly reconstruction during ray tracing. Later developments included biorthogonal wavelets (e.g., 9/7) for lossless compression [S2, unofficial][S3], lifting schemes for temporal data [S1], and specialized transforms like Shearlets [S1] and Dual-Tree Complex Wavelets [S1] for improved directionality and shift-invariance.

## Sources
[S1] PDF A Survey of Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-7f10-48e5-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
[S2] Volumetric Medical Images Visualization on Mobile Devices, http://hdl.handle.net/2099.1/11308, fetched 2026-10-26 (unofficial)
[S3] Wavelet based volumetric medical image compression, https://doi.org/10.1016/j.image.2014.12.007, fetched 2026-10-26
[S4] Wavelet Representation of Contour Sets, https://digital.library.unt.edu/ark:/67531/metadc1405239/?q=volume data compression wavelet, fetched 2026-10-28

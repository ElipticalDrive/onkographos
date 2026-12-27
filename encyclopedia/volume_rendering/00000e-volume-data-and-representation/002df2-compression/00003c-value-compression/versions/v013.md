# Value compression


## Overview
Value compression refers to the family of techniques that compress volumetric data by transforming the scalar field into a set of coefficients (typically via wavelets, pyramids, or other linear transforms), quantizing these coefficients, and encoding them [S1][S5, unofficial]. It solves the problem of large memory footprints and bandwidth bottlenecks in volume rendering by exploiting the spatial coherence and frequency characteristics of the data [S1][S5, unofficial]. What sets it apart from its siblings is its reliance on global or block-wise linear transforms to decorrelate data, as opposed to [Predictive and Differential Coding](4393-predictive-and-differential-coding.md) which operates on spatial residuals, or [Structural and Geometric Compression](4959-structural-and-geometric-compression.md) which encodes explicit geometric primitives [S1][S5, unofficial].

## Shared principles
All methods in this family share the mechanism of decomposing the input volume $V$ into a set of coefficients $C$ using a linear transform, followed by encoding and optional decoding for rendering [G].

1. **Transform:** The volume is decomposed using a separable 1D filter bank applied along each axis [G]. For a 3D volume, this results in subbands representing different frequency components [G]. In wavelet transforms, these are typically approximation (low-pass) and detail (high-pass) coefficients [G]. In Laplacian pyramids, they are detail residuals between levels of a Gaussian pyramid [G].
2. **Hierarchy:** The decomposition is recursive [G]. The approximation subband from level $j$ is further decomposed at level $j+1$, creating a tree-like structure of coefficients [G]. This allows for multi-resolution access, where coarse data is available at the root and fine details are deeper in the tree [G].
3. **Quantization and Entropy Encoding:** Coefficients are quantized (lossy) or kept precise (lossless) [G]. Entropy coding (e.g., Huffman, Arithmetic, Run-Length) is applied to the quantized or raw coefficients to produce the compressed bitstream [G].
4. **Reconstruction:** To render, the necessary coefficients are decoded and the inverse transform is applied [G]. This can be done globally (full reconstruction) or locally (block-wise or point-wise) to support adaptive resolution rendering [G].

## Subtopics

### [Rational Bézier Deblocking Filter](832-rational-b-zier-deblocking-filter.md)
A post-processing technique applied during GPU volume rendering to reduce blocking artifacts at block boundaries in compressed volume data. It solves the problem of signal discontinuities introduced by block-based compression by projecting voxel scalar values onto rational Bézier curves. Unlike standard Bézier filtering, it uses adjustable weights based on local gradient magnitude to preserve features while smoothing artifacts. It balances artifact removal and feature preservation. It is distinct from its siblings because it is a general, data-dependent filter that requires no a-priori knowledge of the compression technique or modifications to the encoded data.

### [Differential Data Stream (DDS) File Format](1754-differential-data-stream-dds-file-format.md)
A lossless compression method for volume data that encodes differential values using run-length encoding and adaptive bit allocation per run. It supports two versions to handle different data sizes via an interleave parameter.

### [Zerobit Encoding Scheme](1918-zerobit-encoding-scheme.md)
A compression method for wavelet-transformed volume data that improves compression ratio and random access speed by exploiting spatial coherence in coefficient clusters. It modifies the cell tag table to indicate whether the coefficient vector $c_0$ is zero and uses a variable-length significance map based on "zerobits" to avoid storing positional information for nodes where all detail coefficients are zero. Unlike previous schemes that used fixed-size significance maps, this method reduces storage waste for zero-valued coefficients while maintaining fast, direct access to individual coefficients.

### [Random Access of Compressed Data (Westermann's Method)](2269-random-access-of-compressed-data-westermann-s-method.md)
This method provides a data layout technique to support random access to wavelet coefficients stored in compressed linear arrays, overcoming the variable-length decoding overhead inherent in Huffman or arithmetic coding. It achieves this by storing entries as linear arrays per level, each containing a leading mask and quantized coefficients, supplemented by offset arrays to indicate byte distances between streams. It sets itself apart from sibling methods by explicitly using masks and offsets for direct traversal, introducing memory overhead to minimize sequential search requirements.

### [Predictive and Differential Coding](4393-predictive-and-differential-coding.md)
Predictive and Differential Coding compresses volumetric data by exploiting statistical redundancy between adjacent samples, encoding the difference (residual) between the actual value and a predicted value rather than the absolute values [G]. Unlike transform-based siblings that decompose the volume into frequency subbands, this family operates directly on spatial or temporal neighborhoods to minimize the entropy of the resulting residuals [G]. It is distinguished from [Transform-based Block Coding](6882-transform-based-block-coding.md) by avoiding multi-stage linear transforms, relying instead on adaptive or fixed spatial/temporal prediction models [G].

### [Standard Image Compression Formats](4394-standard-image-compression-formats.md)
Standard Image Compression Formats refer to a family of lossy and lossless codecs designed to compress 2D image data (and by extension, volumetric texture atlases) into fixed-size blocks, enabling efficient random access and hardware-accelerated decompression [G]. This family solves the problem of high memory bandwidth and storage requirements for large texture datasets by reducing data size while maintaining acceptable visual fidelity [G]. It sets itself apart from sibling methods like [Predictive and Differential Coding](4393-predictive-and-differential-coding.md) by using fixed-rate block compression rather than variable-rate predictive coding, and from [Wavelet and Transform-based Compression](3856-wavelet-and-pyramid-transforms.md) by operating on spatial blocks with endpoint/weight interpolation rather than global frequency transforms [G].

### [Structural and Geometric Compression](4959-structural-and-geometric-compression.md)
Structural and Geometric Compression encompasses methods that encode volume-derived geometric primitives—such as isosurfaces, depth layers, and feature maps—by exploiting their spatial connectivity and structural properties rather than treating the volume as a uniform scalar grid. Unlike [Value compression](6-value-compression.md), which applies linear transforms to scalar fields, these techniques store explicit geometric relationships (e.g., mesh connectivity, surface links, or PCA-based feature descriptors) to enable efficient on-the-fly rendering or selective feature reconstruction.

### [Texture Format Compression](5623-texture-format-compression.md)
Texture Format Compression refers to the use of standardized, hardware-accelerated block compression formats (such as BC1–BC7, ASTC) to store volume data or derived textures (e.g., distance fields, light fields) in GPU memory [G]. It solves the problem of high memory bandwidth consumption and limited VRAM capacity during volume rendering by reducing the data footprint at the cost of some quantization error. It sets itself apart from general transform-based compression (like [Value compression](6-value-compression.md)) by operating on spatial blocks with endpoints and indices, enabling direct sampling by the GPU texture unit without software decoding overhead.

### [Time-Varying Volume Compression Strategies](5714-time-varying-volume-compression-strategies.md)
Time-Varying Volume Compression Strategies address the bandwidth bottleneck in real-time rendering of large-scale 4D volumetric datasets ($W \times H \times D \times T$), where transferring thousands of time steps exceeds available memory and bus bandwidth. These methods exploit temporal coherence to compress the fourth dimension, enabling interactive loading, decoding, and rendering. Unlike static compression methods that treat each time step independently, these strategies leverage correlations across frames to achieve higher compression ratios or faster decoding speeds.

### [Quantization](5935-quantization.md)
Quantization is the process of mapping continuous or high-precision values to a discrete set of representable levels, serving as the primary lossy compression mechanism in transform-based volume data compression. It reduces the bit-depth of coefficients, attributes, or neural network parameters to minimize storage and bandwidth requirements. Unlike sibling methods that focus on spatial redundancy (e.g., [Vector Quantization](907-vector-quantization.md)) or predictive coding (e.g., [Predictive and Differential Coding](4393-predictive-and-differential-coding.md)), this family focuses on the direct discretization of values, often integrated with entropy coding to form the core of the compression pipeline.

### [Transform-based Block Coding](6882-transform-based-block-coding.md)
Transform-based block coding partitions input data into fixed-size, non-overlapping blocks and applies a linear transform matrix to each block independently to produce transform coefficients. It addresses difficulties of rendering large datasets on a GPU by enabling efficient storage and transmission. It differs from its siblings by enforcing strict block independence for random access and using fixed mathematical transforms rather than learned ones [G].

### [Quantization and Entropy Encoding/Decoding Pipeline](11661-quantization-and-entropy-encoding-decoding-pipeline.md)
This method compresses volumetric or radiance field data by applying quantization to reduce precision, followed by entropy encoding to eliminate statistical redundancy, and reverses the process for decompression. It is distinguished from sibling methods by its explicit separation of precision reduction from statistical coding, often integrated into end-to-end rate-distortion optimization frameworks where the quantization parameter is tuned to balance reconstruction quality against storage size.

### [Closed-Loop DPCM Decompression](11737-closed-loop-dpcm-decompression.md)
Closed-loop DPCM decompression reconstructs trace data from compressed payloads by using the decoder's own output as the prediction for subsequent samples. It reads the bit depth explicitly from the payload and falls back to a legacy decoder if the payload is not marked as closed-loop.

### [Wavelet Transform and Decomposition](13030-wavelet-transform-and-decomposition.md)
Wavelet Transform and Decomposition is a family of compression and multi-resolution techniques that decompose a volume $V$ into a hierarchy of coefficients using wavelet basis functions, enabling access to data at varying resolutions. It solves the problem of large memory footprint and slow rendering of volumetric datasets by providing a sparse, hierarchical representation where coarse structures are stored at the root and fine details are deeper in the tree. Unlike pyramidal decomposition, which increases the total data capacity due to oversampling, wavelet decomposition maintains or reduces storage size while supporting efficient lossy compression via thresholding of high-frequency detail coefficients.

### [TT4D GPU Decoder and Renderer](14080-tt4d-gpu-decoder-and-renderer.md)
TT4D is a GPU-based, on-the-fly decoding and rendering scheme for 4D time-varying volume data that avoids reconstructing the entire volume to support interactive visualization. It distinguishes itself from standard Tensor-Train (TT) reconstruction by employing efficient partial preprocessing and adaptive multiresolution strategies, enabling random-access decompression and interactive filtering at rates prohibitively slow for standard implementations. Unlike non-tensor-based compressors, it leverages the linear nature of TT cores for quick spatio-temporal data selection in the compressed domain.

### [Entropy Coding and Context Modeling](23778-entropy-coding-and-context-modeling.md)
Entropy Coding and Context Modeling maps decorrelated and quantized coefficient symbols to a binary bitstream with minimal redundancy [G]. It solves the problem of representing discrete data symbols using the fewest possible bits, approaching the Shannon entropy limit [G]. It is distinguished from its siblings by focusing on the statistical distribution of symbols rather than their spatial or transform-domain relationships; while [Predictive and Differential Coding](4393-predictive-and-differential-coding.md) reduces redundancy by predicting values, and [Significance Maps and Bit-wise Encoding](5740-significance-maps-and-bit-wise-encoding.md) exploits hierarchical significance, this family relies on probability models (static or adaptive) to assign codewords [G].

### [ECRF Compression Pipeline](24467-ecrf-compression-pipeline.md)
ECRF is a compression method for explicit feature-grid based NeRF models (specifically TensoRF) that minimizes entropy in the frequency domain to reduce data size, using DCT, quantization, and entropy encoding without requiring fine-tuning or additional storage. It sets itself apart from siblings like [VQRF](832-rational-b-zier-deblocking-filter.md) by directly minimizing entropy via a loss function in the DCT domain during training, rather than using pruning and joint fine-tuning to eliminate weights before quantization.

#### Progressive Encoding of Volumetric Data
1. Apply the whole set of quantizers to the whole set of subband images before passing to the next subband [S2].
2. Scan subbands following decomposition level: all subbands at level $l$ are scanned before passing to level $l+1$ [S2].
3. During step $l$, the quantizer is applied to each image of each subband [S2].
4. This enables scalability on the whole volume: decoding can be stopped at any point into the bitstream [S2].
In G-PROG mode, the compression ratio is maximized, but 3-D encoding/2-D decoding functionalities are not enabled [S2].

#### Zarr-based Archive Encoding
Fitted splats are written to Zarr9 archives with semantic encoding (8 semantic types) [S3, unofficial]. Apply width-aware Blosc-zstd compression policy: byte shuffle for multi-byte integer codes; no shuffle for single-byte codes and floating-point arrays [S3, unofficial]. Server requirement: Static HTTP host allowing cross-origin reads and range requests for zipped form [S3, unofficial]. Archive format: Directory of chunk files, or a single uncompressed .luxar.zarr.zip file where each chunk is a member fetched by HTTP range request without unpacking [S3, unofficial].

#### Volumetric Coding Scheme
A coding scheme separating volumetric data into model $m$ (binary volume: 1=existing, 0=transparent) and texture $T$ (luminance Y, chrominance U,V) to allow lossless model coding and scalable bitstreams [S4]. Use luminance Y to identify the model structure [S4]. Input Y to depth-plane reduction; subsample chrominance U,V before depth-plane reduction [S4]. Losslessly and independently code the model $m$ [S4]. Code texture $T$ lossily [S4]. Reorganize Y and U,V into appropriate forms (via chroma subsampling and depth-plane reduction) before applying lossy coding [S4]. Organize the data stream in this order: 1) Half resolution volume data ($m_h, T_h$), 2) Additional data for full resolution ($m_f, T_f$), 3) Remaining data for double resolution ($m_d, T_d$) [S4]. Separately code camera parameters using Huffman coding as side information [S4]. Independently code the background (same geometry as volume) from the volumetric data [S4].

#### General Lossy Compression Flow
The decompression process is the reverse of the 3 stages mentioned above (Data Conversion, Quantization, Entropy Coding) [S5, unofficial].

#### µ-law Feature Encoding
A non-linear transformation applied to raw sensor values before computing pixel-wise MSE loss, compressing dynamic range to emphasize shadow detail [S6]. Raw 14-bit sensor values $x$ are transformed as $f(x) = \log(1 + \mu \cdot x/w) / \log(1 + \mu)$, with $\mu = 5000$ and $w = 2^{14} - 1 = 16,383$ (the white level of 14-bit data) [S6].

#### 3D-to-2D Mapping & Image Coding
Transforming unordered 3D Gaussian attributes into a smooth 2D image to enable redundancy reduction through intra-prediction and transform coding, followed by standard image coding [S7]. Use Parallel Linear Assignment Sorting (PLAS) to create a 2D grid with local homogeneity (as introduced by SOGS), then apply standard image coding (e.g., PNG for lossless coding in gsplat) [S7]. For dynamic GS, arrange dynamic attributes as 2D images similar to static ones and compress using image coding [S7].

## Background
Value compression has been a cornerstone of volume rendering research since the introduction of wavelet transforms to the domain [S1][S5, unofficial]. Muraki [21] was among the first to introduce wavelet transform methods for volume data compression, noting their ability to maintain data locality in both spatial and transform domains [S5, unofficial]. The most commonly applied transform in compact volume rendering applications is the wavelet representation, often combined with vector quantization and run-length encoding of coefficients [S1]. While Principal Component Analysis (PCA) and Tensor Approximation (TA) models have been introduced to capture non-axis-aligned features, wavelet approaches remain advantageous for reconstitution in many direct volume rendering contexts [S1]. Block truncation approaches, such as VTC and ASTC, are also common for fixed hardware implementations due to simple decompression and fast random access, though they exhibit lower signal-to-noise ratios compared to transform methods [S1].

## Sources
[S1] PDF State-of-the-art in Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-1fe0-1a53-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
[S2] Three-dimensional encoding/two-dimensional decoding of medical data, https://doi.org/10.1109/tmi.2003.809689, fetched 2026-10-26
[S3] Luxar: Gaussian splatting for microscopy and scalable interactive web visualisation of multidimensional scientific data, https://doi.org/10.64898/2026.09.22.753676, fetched 2026-10-26 (unofficial)
[S4] Colour volumetric compression for realistic view synthesis applications, https://doi.org/10.1007/s11042-010-0484-4, fetched 2026-10-26
[S5] 体数据压缩技术综述, https://www.jcad.cn/article/id/9d3ce9cd-c97c-4fab-9291-a72fbe7ba37e, fetched 2026-10-30 (unofficial)
[S6] Neural Harmonic Textures for High-Quality Primitive Based Neural Reconstruction, https://doi.org/10.1007/978-3-032-37032-7_18, fetched 2026-10-26
[S7] GSCodec Studio: A Modular Framework for Gaussian Splat Compression, https://doi.org/10.1109/tcsvt.2026.3654794, fetched 2026-10-29

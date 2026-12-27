# Compression


## Overview
Compression reduces the memory footprint and transmission bandwidth of volumetric datasets by exploiting spatial redundancy, statistical regularity, or structural sparsity [G]. It solves the bottleneck where large-scale simulations, medical scans, or neural representations exceed available GPU VRAM or disk capacity [G]. What sets this family apart from [Dense grids and memory layout](3-dense-grids-and-memory-layout.md) (which optimizes access patterns) and [Multiresolution and level of detail](7-multiresolution-and-level-of-detail.md) (which optimizes visual fidelity) is the explicit transformation of data values or structure to reduce bit-count, often requiring decompression or specialized decoding logic during rendering [G].

## Shared principles
All compression methods in this family share the mechanisms defined in [Compression](4-compression.md) [G].

1.  **Transformation/Encoding [G]:** The raw volume data $V$ is transformed into a representation $C$ with lower entropy or higher sparsity. This may involve linear transforms (wavelets), quantization, sparsification, or dictionary-based encoding [G].
2.  **Storage/Transmission [G]:** The compressed representation $C$ is stored in a file format or transmitted over a network, occupying fewer bytes than the original $V$ [G].
3.  **Decompression/Decoding [G]:** To render, $C$ is decoded back to a usable form $V'$ (lossless) or an approximation (lossy). This step may occur entirely on the CPU, entirely on the GPU, or in a hybrid pipeline [G].

The efficiency is measured by the compression ratio $R = \frac{|V|}{|C|}$ and the reconstruction error $\epsilon = \| V - V' \|$ [G].

## Subtopics

### [Sparse structures](5-sparse-structures.md)
Sparse structures compress voxel spaces by using hierarchical data structures (e.g., octrees, MDLs) to store data only in active regions, addressing the memory inefficiency of dense 3D arrays where large volumes are empty or homogeneous. Unlike 1D compression methods which only compress along a single axis, sparse structures recursively subdivide space or map coordinates to compact tables, storing data only in active regions. Choose this when the volume has large empty or homogeneous regions and random access to arbitrary voxels is required.

### [Deferred Filtering Architecture for Compressed Volumes](857-deferred-filtering-architecture-for-compressed-volumes.md)
Deferred Filtering Architecture for Compressed Volumes is a specialized rendering pipeline that performs high-quality shading of massive datasets by coordinating visibility- and resolution-aware adaptive data loading with GPU-accelerated per-frame decompression, deblocking, and rendering. It solves the problem of high storage, computation, and transmission overhead associated with massive volume datasets by keeping data in compressed format at all stages except during transient local reconstruction, thereby minimizing data transfer between main memory and GPU memory. It differs from prior single-resolution slice-based methods by generalizing deferred filtering to multi-resolution settings combining levels of detail with adaptive loading and visibility culling. It differs from in-loop deblocking by using a post-loop approach that does not require modification of the encoding method and supports multiple encoding methods.

### [8-bit segment ordinal storage](894-8-bit-segment-ordinal-storage.md)
8-bit segment ordinal storage maps each voxel in a volume to a single integer identifier (0–255) using a compact 8-bit texture, enabling distinct rendering styles per segment. It differs from explicit coordinate lists by offering random access and lower memory overhead for dense segmentations (≥33% coverage), while differing from sparse structures by storing data in a dense grid format. Choose this when rendering segmented volumes with distinct visual styles per segment.

### [S3Dc GPU Decompression and Rendering](1190-s3dc-gpu-decompression-and-rendering.md)
S3Dc (Scalar 3Dc) is a lossy volume compression algorithm for scalar data that enables direct GPU rendering by storing compressed data in two 3D textures: a MinMax Volume (MMV) and an Index Volume (IV). Unlike standard texture compression formats like DXT or VTC which are designed for RGB(A) color data and cause block artifacts on non-smooth scalar fields, S3Dc is tailored for scalar volumetric datasets, allowing the GPU to reconstruct voxel values on-the-fly during rendering without storing decompressed data in memory. Choose this for scalar data rendering where GPU decompression bandwidth is a bottleneck.

### [PlenOctree Compression](1341-plenoctree-compression.md)
PlenOctree Compression is a file-size reduction strategy designed to make PlenOctrees feasible for in-browser rendering by minimizing occupied voxels and applying direct compression to the tree structure. It distinguishes itself from general value compression methods by specifically targeting the spherical harmonic (SH) coefficients of PlenOctrees using median-cut quantization and DEFLATE encoding, and from sparse structure optimizations by compressing the entire tree hierarchy including pointers rather than isolating data values. Choose this for compressing neural radiance field representations (PlenOctrees) for web delivery.

### [VolumeLoader](2045-volumeloader.md)
VolumeLoader is a method for loading and preprocessing volumetric data from various medical imaging formats, handling loading, optional resampling, and coordinate system alignment. It serves as the bridge between heterogeneous storage formats and the rendering pipeline, ensuring consistent data types and value ranges. It differs from sibling methods by explicitly handling coordinate system transformations and adaptive normalization before GPU upload.

### [Arithmetic Encoding](2127-arithmetic-encoding.md)
Arithmetic Encoding is a lossless entropy coding method that compresses sequences of symbols into a binary bitstream by iteratively narrowing a probability interval based on context-adaptive models. In volume rendering and 3D Gaussian Splatting pipelines, it encodes transformed or quantized attributes (such as Gaussian colors, geometric features, and masks) into a compact representation. It operates as a core entropy coding stage within hybrid compression pipelines that combine transforms, quantization, and context modeling. Choose this as the final entropy coding step in advanced neural or transform-based compression pipelines.

### [Feature-Preserving Volume Data Reduction and Focus+Context Visualization](2983-feature-preserving-volume-data-reduction-and-focus-context-v.md)
This method reduces volumetric data size while preserving features of interest by deforming the 3D grid space to magnify important regions and compress unimportant ones, enabling focus+context visualization. Unlike uniform downsampling which discards information oblivious to data content, or multiresolution methods that require extra data packing or blending to handle cross-resolution boundaries, this method uses continuous deformation to intelligently allocate more samples to important features and sparsely sample unimportant regions, guaranteeing similar resolutions along neighboring grid boundaries and avoiding seams. Choose this for interactive exploration where specific features must be highlighted.

### [Out-of-Core Rendering with Virtual Page Tables](5359-out-of-core-rendering-with-virtual-page-tables.md)
Out-of-core rendering with virtual page tables is a technique for visualizing volume datasets that exceed the capacity of GPU and CPU memory by loading only the visible or active "bricks" (sub-volumes) on demand. It solves the memory bottleneck of large-scale simulations by maintaining a virtual address space that maps voxel requests to physical GPU memory pages via a dynamically updated page table texture. Unlike in-core methods that require the entire dataset to reside in memory, this approach minimizes CPU-GPU communication bottlenecks by managing the caching system entirely on the GPU, allowing interactive navigation of data far larger than the available VRAM. Choose this for datasets larger than GPU VRAM.

### [HAC++](5702-hac.md)
HAC++ is a compression framework for 3D Gaussian Splatting (3DGS) that achieves high compression ratios by modeling inter-anchor and intra-anchor redundancies using a Hash-grid Assisted Context (HAC) and adaptive quantization. It builds on [Scaffold-GS](18909-hac-training-process-sampling-strategy.md) by coupling unorganized anchors with a binarized structured hash grid to predict attribute distributions for arithmetic entropy coding. Unlike methods that replace anchor features with hash features, HAC++ uses hash features as context to preserve fidelity while enabling ~100x size reduction over vanilla 3DGS. Choose this for compressing 3D Gaussian Splatting scenes.

### [Reduced-MS / RDO-Gaussian](6141-reduced-ms-rdo-gaussian.md)
Reduced-MS / RDO-Gaussian is a compression method that applies rate–distortion optimization at compression time to select optimal quantization configurations for 3D Gaussian parameters. Choose this when balancing bitrate and visual quality for 3DGS is critical.

### [Voxel Chunk Compression](6778-voxel-chunk-compression.md)
Voxel Chunk Compression serializes a fixed-size block of volumetric data into a binary stream for storage or transmission. It applies a selected codec to raw voxel bytes, optionally handles planar data de-interleaving, and wraps the result in a structured header. It differs from sparse structures by operating on dense chunks regardless of occupancy, and from general lossless compression by providing a specific chunk-level serialization format with codec negotiation and header metadata. Choose this for block-based storage systems.

### [Two-stage compression approach](6805-two-stage-compression-approach.md)
The two-stage compression approach is a hybrid CPU/GPU scheme for lossless compression and streaming of time-varying volume data, designed to overcome I/O bottlenecks of mass storage and the PCI Express bus. It sets itself apart from pure CPU decompression by offloading simple, parallelizable computations and memory copies to the GPU, while reserving complex, serial decompression logic for the CPU, thereby leveraging the GPU's high memory bandwidth for data assembly. Choose this for streaming time-varying data with mixed CPU/GPU resources.

### [Wavelet and Transform-based Compression](6879-wavelet-and-transform-based-compression.md)
This family compresses volumetric data by applying linear transforms (such as wavelets, pyramids, or tensor decompositions) to decorrelate spatial or spatio-temporal redundancy, followed by quantization and entropy coding [G]. It solves the problem of large memory footprints and bandwidth bottlenecks in volume rendering by exploiting the frequency characteristics and global coherence of the data [G]. What sets it apart from its siblings is its reliance on global or block-wise linear transforms to decorrelate data, as opposed to [Predictive and Differential Coding](4393-predictive-and-differential-coding.md) which operates on spatial residuals, or [Structural and Geometric Compression](4959-structural-and-geometric-compression.md) which encodes explicit geometric primitives [G]. Choose this for smooth, continuous scalar fields.

### [Data Preprocessing and Normalization](6880-data-preprocessing-and-normalization.md)
Data Preprocessing and Normalization prepares raw volumetric data for rendering or compression by standardizing intensity scales, geometric dimensions, and data formats [G]. It solves the problem of incompatible raw formats, excessive dynamic ranges, and inconsistent voxel spacing that hinder efficient compression and rendering [G]. Unlike [Intensity/Value Range Transformation](17795-intensity-value-range-transformation.md) which performs generic range mapping, this family includes specific normalizations for medical imaging standards (Hounsfield Units), geometric centering, and multi-channel fusion [G]. It sets itself apart from [Preprocessing Pipeline](6733-preprocessing-pipeline.md) by focusing on atomic utility functions and specific dataset adaptations rather than orchestrating high-level workflows [G].

### [Delimiter-Escaped Block Compression](7006-delimiter-escaped-block-compression.md)
Delimiter-Escaped Block Compression is a serialization and compression method for volumetric tree structures that ensures robust parsing by escaping control characters within compressed data. It structures nodes using human-readable delimiters (`|`, `$`) while wrapping the payload in a standard compressor (Snappy or Miniz) and escaping carriage returns and newlines to prevent delimiter corruption. Choose this for text-based serialization of sparse tree structures.

### [Hardware and Format Specific Compression](8129-hardware-and-format-specific-compression.md)
Hardware and Format Specific Compression leverages specific data formats, hardware texture units, or proprietary file structures to achieve compression [G]. It is distinct from general entropy coding or sparse structures by relying on the semantic meaning of the data layout (e.g., RGB packing, specific escape markers) rather than statistical redundancy alone [G]. Choose this when targeting specific GPU hardware capabilities.

### [3D Seismic Data Compression Pipeline](11727-3d-seismic-data-compression-pipeline.md)
The 3D Seismic Data Compression Pipeline is a lossy compression method for 3D seismic volumes that processes data in 3D blocks (cubes), applying normalization, delta encoding (DPCM), quantization, and Deflate compression to reduce file size while preserving trace integrity. It operates on volumetric chunks across inline, crossline, and time dimensions. Choose this for seismic data storage.

### [Non-uniform Compression](11899-non-uniform-compression.md)
Non-uniform Compression is a compression strategy that applies different downsampling scales to density and color features to balance storage cost and rendering quality. It sets itself apart from uniform compression methods by recognizing that density contributes more to preserving visual quality while color features occupy significantly more storage, justifying asymmetric treatment. It builds on [Sparse structures](5-sparse-structures.md) by integrating sparsification with non-uniform scaling [G]. Choose this for neural rendering where color and density have different visual impacts.

### [Image-Based and Splat Compression](12178-image-based-and-splat-compression.md)
Image-Based and Splat Compression transforms unstructured volumetric or Gaussian splat data into structured 2D grids or texture maps to leverage highly optimized image codecs (PNG, JPEG, EXR) for storage and transmission [G]. It differs from sibling methods like [Sparse structures](5-sparse-structures.md) or [Wavelet and Transform-based Compression](6879-wavelet-and-transform-based-compression.md) by explicitly mapping 3D spatial attributes onto 2D planes to exploit spatial locality and standard image compression pipelines, rather than compressing raw 1D arrays or sparse voxel grids directly [G]. Choose this for 2D-compatible storage of 3D data.

### [LZ-based Dictionary Compression](12179-lz-based-dictionary-compression.md)
LZ-based dictionary compression is a family of lossless algorithms that encode input data by replacing repeated occurrences of strings with references to a dictionary entry. It reduces volumetric data size by exploiting spatial coherence, though it cannot directly leverage temporal coherence between time steps without an applied prediction model. Unlike sibling methods such as [Sparse structures](5-sparse-structures.md) or [Wavelet and Transform-based Compression](6879-wavelet-and-transform-based-compression.md), LZ methods rely exclusively on dynamic pattern matching within a sliding window or fixed-capacity dictionary [G]. Choose this for general-purpose lossless compression of coherent volumes.

### [Neural Network and Deep Learning Compression](13849-neural-network-and-deep-learning-compression.md)
Neural Network and Deep Learning Compression applies data-driven neural architectures to learn compact latent representations of volumetric data. It addresses the limitations of fixed-basis linear transforms in capturing complex, non-linear spatial correlations [G]. It sets itself apart from sibling methods like [Sparse Coding (K-SVD)](1018-sparse-coding-k-svd.md) and [Wavelet and Transform-based Compression](6879-wavelet-and-transform-based-compression.md) by replacing hand-crafted bases with learned non-linear mappings, enabling higher reconstruction fidelity for intricate structures or more efficient sparsification of feature grids [G]. Choose this for complex, non-linear volumetric data.

### [Run-Length and Delta Encoding](19664-run-length-and-delta-encoding.md)
Run-Length and Delta Encoding (ΔRLE) is a lossless compression algorithm for volumetric data that processes input as a stream of bits divided into blocks, selecting the most efficient representation from four types: Raw, RLE, Delta-Transformed RLE, or Repeating, to minimize total output size while bounding maximum inflation. It differs from standard [Run-Length Encoding for Voxel Data](5051-run-length-encoding-for-voxel-data.md) by operating on bit blocks with delta encoding (XOR with the previous block) and optimized, dissociated variable-length encoding words. Choose this for bit-stream compression of binary or low-bit-depth volumes.

### [General Lossless Compression](21967-general-lossless-compression.md)
General lossless compression applies standard algorithms like GZip to volumetric data for disk storage, storing only what is needed. It treats data as a flat byte stream, distinguishing it from specialized methods that exploit spatial coherence or sparse structures [G]. Choose this for simple archival storage.

### BT Volume Space Optimization
- **Definition:** A memory reduction technique for BT Volumes that discards voxels containing only isosurfaces within a small delta of zero, and optionally uses 16-bit precision floats [S1].
- **Steps:** Identify voxels that contain only isosurfaces within a small delta of zero. Discard the identified voxels to save space [S1]. Store remaining data using 16-bit precision floats for larger volumes [S1].
- **Parameters:** Delta threshold: maximum distance from zero for an isosurface to be considered negligible; voxels below this are culled. Typical value: $7.8 \times 10^{-3}$ [S1].
- **Pitfalls:** Space savings depend entirely on the volume content and the chosen delta size [S1].
- **Numbers:** Space savings up to 50% for models with large empty spaces. Naive BT Volume storage requires at least 100 times the space of a floating-point volume of the same size (20 weights per tetrahedron × 5 tetrahedra per voxel) [S1].

### Compressed Segmentation Volume (CSV) Decoding
- **Steps:** Decode neighbor values based on the least significant bits of the code (`code_lsb`): if `code_lsb == NEIGHBORX`, call `_valueOfNeighbor(_enumBrickPos(i), local_lod_i, lod_width, 1, decoded_brick_start_idx)`; if `code_lsb == NEIGHBORZ`, call `_valueOfNeighbor(_enumBrickPos(i), local_lod_i, lod_width, 2, decoded_brick_start_idx)` [S2, unofficial]. Decode palette advance: if `code_lsb == PALETTE_ADV`, read the value from the encoding array at the current palette pointer `paletteE` and decrement the pointer: `CSVOL_DECODING_ARRAY[out_i] = CSVOL_ENCODING_ARRAY[paletteE--]` [S2, unofficial]. Decode palette last: if `code_lsb == PALETTE_LAST`, reuse the last palette entry by reading from `paletteE + 1`: `CSVOL_DECODING_ARRAY[out_i] = CSVOL_ENCODING_ARRAY[paletteE+1]` [S2, unofficial]. Decode palette delta: if `code_lsb == PALETTE_DELTA`, read the next LOD operation from encoding using `_readNextLodOperationFromEncoding(beginE, readState)`, add 2 to get `palette_delta`, and read from `paletteE + palette_delta` [S2, unofficial]. Advance to the next LOD block: divide `index_step` by 8 and divide `lod_width` by 2 [S2, unofficial].

### NPZ Parameter Compression
- **Definition:** Compresses parameters using NumPy's built-in NPZ format with zlib compression, preserving full precision [S3, unofficial].
- **Steps:** Detach tensor, convert to CPU numpy array, save to .npz file with key 'arr', and store shape and dtype in metadata [S3, unofficial].
- **Code:** Not given in the sources. [Comment: The provided evidence describes a training loop saving a GIF, not parameter serialization.]

### Device-to-Host Copy Optimization
- **Definition:** An optimization that reduces the data size of the volume copied from device to host by changing the data type from float to uint8_t [S4].
- **Steps:** Change the data type of the volume from float to uint8_t before copying from device to host. Ensure quality is not reduced because the volume codification when saving results is 8 bits [S4].
- **Numbers:** Processing time of 75.53 ms (more than 13 volumes per second). Achieves an 8.16× speedup over the naive CUDA version [S4].

### GoDe
- **Definition:** A method that organizes progressive levels of detail for scalable compression and transmission [S5].

### Sweep Data Inflation
- **Steps:** Not given in the sources. [Comment: The provided evidence references `sweep.value.none` and checks `pointValue != pointNoValue`, but does not describe iterating over rows or applying a compression mask.]
- **Parameters:** `sweep.value.compression_mask` (threshold for compression) and `sweep.value.none` (value representing empty/no-data gates) are referenced in the source [S6, unofficial].

### RGBA Data Storage
- **Definition:** Storing the heat index as a scalar value in VIRVO, which uses regular Cartesian grids to improve efficiency and simplify programming. Encoding MICOM data directly into RGBA attributes where Red = dp (layer thickness), Green = u (eastward velocity), Blue = v (southward velocity), and Alpha = temp (temperature) [S7, unofficial].
- **Steps:** Map MICOM's mixed layer to one slice to use VIRVO as a 2D visualization tool when full 3D RGBA is too large [S7, unofficial].
- **Parameters:** Storage size for a single day's scalar image: 3.6 megabytes. Voxel size: 8 bytes. Compressed layer size: 660 Kbytes. Single day RGBA size (64 slices): Over 40 megabytes [S7, unofficial].
- **Pitfalls:** Animations of 5 gigabytes are not practical for desktop systems using full RGBA resolution [S7, unofficial].
- **Comparison:** Scalar storage produces a visually identical image to previous 2D Matlab images, whereas RGBA storage allows direct encoding of multiple attributes but results in much larger file sizes. 2D visualizations in RGBA run well on workstations and produce simple and spectacular animations, whereas scalar datasets are too large for most desktop systems to load entire-year animations at full resolution [S7, unofficial].

## Background
Compression in volume rendering has evolved from simple run-length encoding for sparse medical data to complex, hardware-aware, and neural-based methods for large-scale scientific and neural rendering datasets [G]. Early methods focused on memory reduction for Barycentric Tetrahedral (BT) volumes by culling voxels with negligible isosurfaces [S1]. With the advent of GPU rendering, specialized pipelines like [S3Dc GPU Decompression and Rendering](1190-s3dc-gpu-decompression-and-rendering.md) and [Deferred Filtering Architecture for Compressed Volumes](857-deferred-filtering-architecture-for-compressed-volumes.md) moved decompression to the GPU to hide latency [G]. More recently, compression methods for neural representations have adopted vector quantization to significantly reduce model sizes while retaining reconstruction fidelity [S5].

## Sources
[S1] Interactive volume isosurface rendering using BT volumes, https://doi.org/10.1145/1342250.1342257, fetched 2026-10-30
[S2] max-pio/compressed-segmentation-volumes, https://github.com/max-pio/compressed-segmentation-volumes, fetched 2026-10-26 (unofficial)
[S3] SNU-ARC/GS-Scale, https://github.com/SNU-ARC/GS-Scale, fetched 2026-10-27 (unofficial)
[S4] VolRec: 4D real-time volumetric reconstruction of OCT data, https://doi.org/10.1007/s11227-025-06969-6, fetched 2026-10-26
[S5] Gaussian Splatting for real-time scene reconstruction: Methods, systems, and trade-offs, https://doi.org/10.1016/j.patcog.2026.115120, fetched 2026-10-26
[S6] amitukind/webgl-radar-rendering, https://github.com/amitukind/webgl-radar-rendering, fetched 2026-10-27 (unofficial)
[S7] "Volume Rendering with Animation of Gulf Stream Currents", http://web.eng.ucsd.edu/~jschulze/publications/Ehrens2005.pdf, fetched 2026-10-29 (unofficial)

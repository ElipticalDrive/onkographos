# Transform-based Block Coding
## Overview
Transform-based block coding partitions input data into fixed-size, non-overlapping blocks and applies a linear transform matrix to each block independently to produce transform coefficients [S1]. It addresses difficulties of rendering large datasets on a GPU by enabling efficient storage and transmission [S1]. It differs from its siblings by enforcing strict block independence for random access and using fixed mathematical transforms rather than learned ones [G].

## Shared principles
Builds on [Value compression](6-value-compression.md). All methods in this family share the mechanism of decomposing the input volume $V$ into a set of coefficients $C$ using a linear transform, followed by encoding and optional decoding for rendering [G].

## Subtopics

### [ZFP Block-Based Compression](1504-zfp-block-based-compression.md)
A floating-point compression algorithm encoding $4 \times 4 \times 4$ blocks with an "Expert Mode" for fixed-rate, fixed-precision, and fixed-accuracy constraints, chosen when random access at block granularity is required in HPC environments.

### [TSDF Block Transform Coding](2548-tsdf-block-transform-coding.md)
A lossy compression method for Truncated Signed Distance Function volumes using a fixed 3D DCT on $8 \times 8 \times 8$ blocks, chosen for real-time streaming of sparse, dynamic implicit surface geometry.

### [JPEG2000](2883-jpeg2000.md)
A wavelet-based compression standard for still images, chosen as a baseline for 2-D compression systems and layered volumetric data via individual layer coding, though it lacks inter-layer model information.

### [Block Truncation Coding](6187-block-truncation-coding.md)
A block-based method encoding two representative values and a bitmap per block, chosen for hardware-accelerated random access in volume rendering and texture compression.

### [Learned Transform Coding](7046-learned-transform-coding.md)
A compression approach replacing fixed transforms with differentiable neural networks trained end-to-end, chosen when direct rate-distortion optimization is intractable for high-dimensional data.

### [Block Transforms](22884-block-transforms.md)
A method decomposing a signal into fixed-size, non-overlapping blocks processed independently with a block-diagonal transform matrix, chosen when strict block independence is required without boundary continuity handling.

### Block Transformation Coding
**definition**
- A technique based on block transformation coding to address difficulties of rendering large datasets on a GPU [S1].

### 4×4×4 Block Reconstruction
**definition**
- A block-wise decoding optimization for wavelet-compressed volumes that processes voxels in 4×4×4 blocks to reuse R-slice values across adjacent blocks, reducing decoding overhead for spatially coherent access patterns [S2].

**step**
- Partition the volume into 4×4×4 blocks, each structurally containing 3 I-slices followed by 1 R-slice [S2].
- Begin decoding a block by computing the 4×4 voxels of its R-slice [S2].
- Compute the 4×4 voxels for each of the 3 I-slices in the current block by reusing the retained R-slice values from the block above [S2].

**parameter**
- Block dimensions: 4 × 4 × 4 voxels [S2].
- Block slice composition: 3 I-slices followed by 1 R-slice [S2].

**pitfall**
- Purely random access patterns negate the block reuse optimization; the method assumes regular or spatially coherent access [S2].

**number**
- Random voxel access slowdown: compressed data is 3 to 5 times slower than uncompressed data on average [S2].
- Whole-volume reconstruction overhead: compressed volumes take roughly 30-40 seconds longer than original volumes [S2].

**comparison**
- Random access is 3-5x slower for compressed data, but this is acceptable compared to disk/network latency and typical non-random access patterns [S2].

## Background
The technique was proposed by Fout and Ma to address the difficulties of rendering large datasets on GPUs, providing real-time compression and decompression capabilities [S1].

## Sources
[S1] Volume Visualization: A Technical Overview with a Focus on ..., https://pmc.ncbi.nlm.nih.gov/articles/PMC3138940/, fetched 2026-10-27
[S2] Wavelet Based 3D Compression for Very Large Volume Data Supporting Fast Random Access, https://www.brics.dk/RS/99/34/index.html, fetched 2026-11-04

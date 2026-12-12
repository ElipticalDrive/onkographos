# Voxel Indexing and Bit Compression

Also called: Binary Voxel Bit Packing, Bit-packed Voxel Array

## Overview
Voxel Indexing and Bit Compression maps 3D voxel coordinates to a 1D linear index and stores occupancy data as a compact bit-packed binary stream [S1, unofficial]. It differs from its parent [Binary Voxel RLE Encoding](1071-binary-voxel-rle-encoding.md) by storing explicit bit positions rather than run-length pairs, and from siblings like [Run-length encoded voxel runs](1209-run-length-encoded-voxel-runs.md) by prioritizing direct random access via indexing over sequential run traversal [S1, unofficial].

## How it works
**Inputs:**
- 3D voxel grid dimensions: $size_x, size_y, size_z$ [S1, unofficial].
- A set of voxel coordinates $(x, y, z)$ to be marked as occupied [S1, unofficial].
- Optional: Bit-depth for value decomposition (e.g., $B$ bits per voxel) [S4, unofficial].

**Outputs:**
- A compressed data structure: an array of 64-bit unsigned integers representing the binary stream [S1, unofficial].
- Packed attribute tensors (e.g., `uint8` for flags, `GL_SHORT` for coordinates) [S2][S3, unofficial].

**Data Structures:**
1. **Linear Index Array:** A conceptual binary string where the bit at position `index` corresponds to voxel $(x, y, z)$ [S1, unofficial].
2. **Coordinate Packing (Variant):** For coordinate storage, 32 bits per voxel are distributed as 12 bits for X, 10 bits for Y, and 10 bits for Z, supporting grids up to $4096 \times 1024 \times 1024$ [S2].
3. **Attribute Packing (Variant):** Attributes like `dual_vertices` (clamped to $[0,1]$ and scaled to `uint8`) and `intersected` flags (3 boolean channels packed into 1 `uint8`) [S3, unofficial].

**Steps:**
1. **Calculate Linear Index:** For a voxel at $(x, y, z)$, compute the 1D index using row-major ordering:
   $$ index = x \cdot size_y \cdot size_z + y \cdot size_z + z $$
   where $size_{x,y,z}$ are the grid dimensions [S1, unofficial].
2. **Map to Bit Position:** Determine the bit position within the compressed array. The array index is `index // 64` and the bit offset is `index % 64` [S1, unofficial].
3. **Set Bit (Occupancy):** Use atomic operations on the integer array to set the specific bit to 1 (occupied) or 0 (empty) for parallel writes [S1, unofficial].
4. **Pack Attributes (Variant):** For coordinate packing, pack $x, y, z$ into a single 32-bit integer using bit shifts or emulation via multiplication and floor functions if hardware lacks bitwise operators [S2]. For attribute packing, clamp values to $[0, 1]$, scale to $[0, 255]$, and cast to `uint8`. Pack multiple boolean flags into a single `uint8` using bit masks (e.g., $val_0 + 2 \cdot val_1 + 4 \cdot val_2$) [S3, unofficial].
5. **Bit-Plane Decomposition (Variant):** Decompose each voxel's multi-bit value into $B$ binary bit-planes [S4, unofficial]. Treat each bit-plane as a separate binary classification problem, predicting bits independently to enable lossless reconstruction [S4, unofficial].

**Parameters:**
- Bit distribution (Variant): 12+10+10 for coordinates [S2].
- Bit-depth (Variant): $B$ bits per voxel, determining the number of bit-planes [S4, unofficial].

**Edge Cases and Pitfalls:**
- **Atomic Contention:** Parallel writes to the same word can cause lock contention; randomly permuting the order of triangles or voxels before processing reduces this [S1, unofficial].
- **Hardware Limitations:** GPUs lacking bit-shift/logical operators require emulation using multiplication by fractions and floor functions, adding computational overhead [S2].
- **Index Overflow:** Ensure $index < size_x \cdot size_y \cdot size_z$ to avoid out-of-bounds access [S1, unofficial].
- **Precision Loss:** In bit-plane decomposition, incorrect prediction of any bit leads to reconstruction error; zero bit-error rate is required for lossless results [S4, unofficial].

## Subtopics

### [RLE Index Computation](4339-rle-index-computation.md)
Computes an index mapping 3D voxel coordinates to RLE run data, storing byte offsets to the beginning of the run containing each voxel and a count indicating the voxel's position within that run. It differs from raw RLE storage by providing direct coordinate-to-offset mapping, enabling faster lookup than sequential RLE decoding.

### Detail Coefficient Representation
Reduces memory usage to 4 bytes per voxel by packing two `GL_SHORT` values (32 bits total) into X, Y, Z coordinates with a 12+10+10 bit distribution [S2]. This supports volumes up to $4096 \times 1024 \times 1024$ [S2]. Unpacking is performed in a vertex program, emulating bit shifts with multiplication and floor functions if necessary [S2]. The added computation is outweighed by memory savings and improved memory bandwidth-to-voxel count ratio [S2].

### O-Voxel Packing and Serialization
Packs dual vertices (clamped to $[0,1]$, scaled to `uint8`) and intersected flags (3 boolean channels packed into a single `uint8` using bit masks: $bit_0 + 2 \cdot bit_1 + 4 \cdot bit_2$) into a compressed `.vxz` format [S3, unofficial]. This method optimizes storage for O-Voxel data structures by combining geometric and topological attributes into compact tensors [S3, unofficial].

### Bit-Plane Decomposition
Decomposes volume data into binary bit-planes, transforming voxel-value regression into binary classification for lossless representation [S4, unofficial]. Each bit-plane is predicted independently, and exact recovery is achieved when all bits are correct [S4, unofficial]. This method, introduced by Han et al. and Punnappurath and Brown, enables lossless INR for 3D volumes by reducing the theoretical parameter bound and allowing adaptive octree partitioning [S4, unofficial].

## Operating characteristics
- **Time Complexity:** $O(n)$ for voxelization, where $n$ is the number of voxels in the bounding box [S1, unofficial]. Atomic operations add overhead but allow parallelism [S1, unofficial].
- **Memory Complexity:** Significantly reduced compared to raw voxel grids. Bit-packing reduces occupancy storage to 1 bit per voxel [S1, unofficial]. Coordinate packing reduces storage to 4 bytes per voxel [S2].
- **Performance:** Major speedup for large volumes due to reduced memory footprint and improved memory bandwidth efficiency [S2]. Atomic writes can bottleneck if contention is high; randomization helps [S1, unofficial].
- **Strengths:** Compact storage, parallel write support, direct indexing for occupancy [S1, unofficial].
- **Limitations:** Requires bitwise operations or emulation [S2]. Bit-plane decomposition requires high model capacity for zero error [S4, unofficial].

## Background
The method originates from optimizations in voxelization and volume rendering, where efficient storage of voxel data is critical [S1, unofficial]. Early work by Punnappurath and Brown demonstrated the utility of bit-plane decomposition for recovering lost bit-depth information [S4, unofficial]. Han et al. introduced ABCD and bit-plane decomposition for lossless INR in 2D and audio [S4, unofficial]. In voxelization, techniques like bit-packing and atomic operations were developed to handle large meshes in parallel [S1, unofficial]. Coordinate packing methods were introduced to accelerate MIP rendering on graphics hardware by reducing memory bandwidth requirements [S2].

## Sources
[S1] topskychen/voxelizer, https://github.com/topskychen/voxelizer, fetched 2026-10-27 (unofficial)
[S2] Multiresolution MIP Rendering of Large Volumetric Data Accelerated on Graphics Hardware, https://doi.org/10.2312/vissym/eurovis07/243-250, fetched 2026-10-26
[S3] quantaji/o-voxel-gpu, https://github.com/quantaji/o-voxel-gpu, fetched 2026-10-29 (unofficial)
[S4] Lossless-INR: Lossless Volumetric Implicit Neural Representations, https://arxiv.org/abs/2607.18150v1, fetched 2026-10-26 (unofficial)

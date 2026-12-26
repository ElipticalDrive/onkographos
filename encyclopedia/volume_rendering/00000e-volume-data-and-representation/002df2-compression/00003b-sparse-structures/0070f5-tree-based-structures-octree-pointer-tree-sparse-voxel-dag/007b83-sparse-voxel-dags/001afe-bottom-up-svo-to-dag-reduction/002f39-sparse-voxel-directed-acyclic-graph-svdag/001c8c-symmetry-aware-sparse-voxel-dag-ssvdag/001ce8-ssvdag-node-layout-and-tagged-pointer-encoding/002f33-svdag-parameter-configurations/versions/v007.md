# SVDAG Parameter Configurations

Also called: SVDAG Configurations, SVDAG1-6

## Overview
SVDAG Parameter Configurations define the binary layout of nodes in a Sparse Voxel Directed Acyclic Graph (SVDAG) by specifying the bit-lengths of the Child Node Mask (CHNM), child node pointers (PT), and the addressing word size [S1]. These configurations determine the trade-off between memory footprint and addressable space, allowing the data structure to be tailored to the specific density and resolution of the voxelized scene [S1]. Unlike fixed-size node layouts, these variants enable variable-length pointer encoding to minimize binary overhead, with SVDAG2 through SVDAG6 offering compressed representations compared to the baseline SVO and SVDAG1 [S1].

## How it works
Inputs and outputs: The method takes voxelized scene geometry and target resolution as input, and outputs a binary node layout configuration (SVO or SVDAG1–SVDAG6) with defined bit-lengths for the CHNM, child pointers, and addressing word [S1].

Data structures: Each node configuration is defined by three fields [S1]:
1. Child Node Mask (CHNM): A bitmask indicating which of the 8 suboctants are active [S1]. SVO and SVDAG1 use an 8-bit CHNM aligned to 32 bits using 24 reserved bits [S1]. SVDAG2 through SVDAG6 use a 16-bit CHNM [S1].
2. Child Pointers (PT): Variable-length pointers to child nodes [S1]. SVO and SVDAG1 use a single 32-bit pointer type [S1]. SVDAG2 uses two types: PT1 (8 bits) and PT2 (8 bits) [S1]. SVDAG3 uses three types: PT1 (8 bits), PT2 (16 bits), and PT3 (32 bits) [S1]. SVDAG4, SVDAG5, and SVDAG6 use three types: PT1 (16 bits), PT2 (16 bits), and PT3 (32 bits) [S1].
3. Addressing Word: The unit size used for pointer arithmetic and alignment [S1]. SVO and SVDAG1 use 32 bits [S1]. SVDAG2 through SVDAG4 use 8 bits [S1]. SVDAG5 uses 16 bits [S1]. SVDAG6 uses 32 bits [S1].

Numbered steps: 1. Select the CHNM length based on the required header tag flexibility (8 bits for baseline, 16 bits for multi-type pointer support) [S1]. 2. Choose the number and bit-lengths of child pointer types to match the scene's spatial distribution [S1]. 3. Set the addressing word length to align with the chosen pointer granularity [S1]. 4. Pad the CHNM with reserved bits to achieve the target alignment if using an 8-bit mask [S1].

Formulas: The maximum addressable space $A$ in bytes is determined by the addressing word length $L_{addr}$ and the pointer length $L_{PT}$ [S1]. The relationship is defined by the following table [S1]:

| Pointer Length ($L_{PT}$) | Addressing Word ($L_{addr}$) | Addressable Space ($A$) |
| :--- | :--- | :--- |
| 8 bits | 8 bits | 256 Bytes |
| 8 bits | 16 bits | 64 KB |
| 8 bits | 32 bits | 4 GB |
| 16 bits | 8 bits | 512 Bytes |
| 16 bits | 16 bits | 128 KB |
| 16 bits | 32 bits | 8 GB |
| 32 bits | 8 bits | 1024 Bytes |
| 32 bits | 16 bits | 256 KB |
| 32 bits | 32 bits | 16 GB |

Parameters: The six tested configurations use the following exact parameters [S1]: SVO: $L_{CHNM}=8$ (aligned to 32), $L_{PT1}=32$, $L_{addr}=32$ [S1]. SVDAG1: Identical to SVO [S1]. SVDAG2: $L_{CHNM}=16$, $L_{PT1}=8$, $L_{PT2}=8$, $L_{addr}=8$ [S1]. SVDAG3: $L_{CHNM}=16$, $L_{PT1}=8$, $L_{PT2}=16$, $L_{PT3}=32$, $L_{addr}=8$ [S1]. SVDAG4: $L_{CHNM}=16$, $L_{PT1}=16$, $L_{PT2}=16$, $L_{PT3}=32$, $L_{addr}=8$ [S1]. SVDAG5: $L_{CHNM}=16$, $L_{PT1}=16$, $L_{PT2}=16$, $L_{PT3}=32$, $L_{addr}=16$ [S1]. SVDAG6: $L_{CHNM}=16$, $L_{PT1}=16$, $L_{PT2}=16$, $L_{PT3}=32$, $L_{addr}=32$ [S1].

Edge cases and pitfalls: An 8-bit pointer length is impractical for very small 3D scenes due to limited addressable space (256B to 1024B depending on addressing word) [S1]. Using variable-length pointers with mixed addressing word sizes increases traversal complexity due to non-uniform alignment [S1].

## Subtopics

### [Variable-Length Child Node Pointers](5948-variable-length-child-node-pointers.md)
Uses varying bit lengths (8b, 16b, 32b) for child pointers to optimize compression ratios based on scene size, at the cost of increased traversal complexity due to mixed alignment. Choose when scene detail varies significantly across spatial regions.

### [SVDAG with 2b Header Tags](5971-svdag-with-2b-header-tags.md)
Replaces the 1-bit Child Node Mask with 2-bit Header Tags to distinguish between passive suboctants and three active pointer types, enabling variable-length encoding. Choose when maximizing pointer shortening is prioritized over mask compactness.

### [Extra Child Pointer Encoding](15412-extra-child-pointer-encoding.md)
A steganographic technique that hides data in unused slots of the child pointer array (where the mask count $N < 8$) without affecting traversal logic. Choose when embedding auxiliary data is required without altering visual representation.

## Operating characteristics
Performance was measured on an AMD Ryzen 7 7435HS (3.1 GHz), nVidia GeForce RTX3060, 12 GB RAM, Win 11 Home [S1]. Three datasets were used: Angel Lucy (489k triangles), Porsche (22k triangles), and Skull (80k triangles), voxelized at resolutions $128^3$ to $4096^3$ [S1].

### Memory Footprint
For the Angel Lucy model at $4096^3$ resolution, the binary sizes (in KB) are [S1]: SVO: 59,581.0 KB [S1]. SVDAG1: 14,928.3 KB [S1]. SVDAG2: 8,731.5 KB [S1]. SVDAG3: 7,637.6 KB [S1]. SVDAG4: 8,934.0 KB [S1]. SVDAG5: 8,864.9 KB [S1]. SVDAG6: 9,138.0 KB [S1].

### Compression Ratio
Compression ratio is defined relative to a 1-bit-per-voxel grid [S1]. For Angel Lucy at $4096^3$: SVO: 140.8 [S1]. SVDAG1 through SVDAG6: 16.1 [S1].

### Compression Success Rate
This metric compares the compression success rate of each variant against SVDAG1 [S1]. For Angel Lucy at $4096^3$: SVDAG2: 1.71 [S1]. SVDAG3: 1.95 [S1]. SVDAG4: 1.67 [S1]. SVDAG5: 1.68 [S1]. SVDAG6: 1.63 [S1].

### Pointer Type Proportions
For Angel Lucy at $4096^3$ using SVDAG2, the proportion of pointers by type is [S1]: PT1 (8b): 51.13% [S1].

### Strengths and Limitations
SVDAG2 through SVDAG6 significantly reduce memory footprint compared to SVO and SVDAG1 [S1]. SVDAG3 achieves the smallest size (7,637.6 KB) for Angel Lucy $4096^3$ [S1]. Smaller addressing words (8b) limit the addressable space, which may be insufficient for very large scenes or deep hierarchies [S1]. Memory footprint grows with voxel resolution, but compression ratios stabilize at higher resolutions (e.g., $4096^3$) [S1].

## Background
The SVDAG parameter configurations were introduced to optimize the memory representation of voxelized 3D scenes using Sparse Voxel Directed Acyclic Graphs [S1]. The baseline SVO and SVDAG1 configurations follow the layout defined in reference [17] [S1]. The subsequent variants (SVDAG2–SVDAG6) were developed to explore the trade-offs between pointer length, addressing word size, and compression efficiency [S1].

## Sources
[S1] Parameter Optimization in Sparse Voxel DAGs for Efficient Geometry Representation of Voxelized 3D Scenes, https://doi.org/10.12700/aph.22.7.2025.7.11, fetched 2026-10-27

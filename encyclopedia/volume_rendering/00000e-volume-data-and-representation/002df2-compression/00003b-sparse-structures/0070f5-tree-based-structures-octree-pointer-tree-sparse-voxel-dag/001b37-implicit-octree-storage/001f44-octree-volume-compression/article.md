# Octree Volume Compression

Also called: Iso-Range Clamping, Iso-range clamping compression, Lossless Octree Compression via Variance Consolidation

## Overview
Octree Volume Compression is a lossless (and optionally lossy) technique for compressing volumetric data by converting a structured grid into an octree structure [S2][S3][S4, unofficial]. It reduces memory consumption by consolidating voxels with zero variance into single nodes, yielding a typical compression factor of 3 to 5 [S2][S3][S4, unofficial]. It distinguishes itself from sibling methods by explicitly integrating iso-range clamping to further reduce isovalue spread before tree construction [S2][S4, unofficial].

## How it works
**Inputs:** A structured 3D volume grid (scalar field) [G].
**Outputs:** An octree volume structure with an embedded min/max tree [S2][S3][S4, unofficial].

**Data Structures:**
The output is an octree hierarchy [G]. Internal nodes store embedded min/max bounds for their subtrees [S2][S3][S4, unofficial]. Leaf nodes store the actual voxel values; when variance is zero, the node stores a single consolidated value [S2][S3][S4, unofficial].

**Steps:**
1. **Variance Consolidation (Lossless):** Traverse the volume grid and identify regions where all voxels share the same value (zero variance) [S1]. Consolidate these uniform regions into single octree nodes to achieve lossless compression [S2].
2. **Iso-Range Clamping:** Define an iso-range of interest $[min_{iso}, max_{iso}]$ [S2][S3][S4, unofficial]. Clamp all scalar values $v$ outside this range to the nearest boundary:
   $$ v' = \begin{cases} min_{iso} & \text{if } v < min_{iso} \\ v & \text{if } min_{iso} \le v \le max_{iso} \\ max_{iso} & \text{if } v > max_{iso} \end{cases} $$
   This reduces the spread of isovalues, increasing the likelihood of zero-variance regions and enhancing consolidation [S2][S3][S4, unofficial].
3. **Octree Construction:** Build the octree hierarchy from the processed data [S2][S3]. The conversion process occupies approximately four times the memory footprint of the input volume [S2][S3].
4. **Lossy Option (Optional):** If lossy compression is acceptable, aggressively consolidate inter-voxel variance to further quantize isovalues and deliver extra compression [S2][S3][S4, unofficial].

**Parameters:**
*   **Iso-Range $[min_{iso}, max_{iso}]$:** Defines the clamping boundaries. Typical values depend on the data domain (e.g., 64–127 for 8-bit LLNL data) [S2][S3][S4, unofficial].
*   **Variance Consolidation:** For lossless compression, only voxels with exactly zero variance are consolidated [S2][S3][S4, unofficial]. For lossy compression, a nonzero variance threshold can be used to aggressively consolidate inter-voxel variance [S2][S3][S4, unofficial].

**Pitfalls:**
*   **Memory Intensity:** Conversion to octree requires ~4× the input memory footprint, necessitating large RAM or virtual memory [S2][S3].
*   **High Variance Data:** Volumes with uniformly high variance (e.g., UNC CTHead with inherent measuring noise) yield little consolidation and may occupy greater space than the original 3D array due to octree overhead [S2][S3][S4, unofficial].
*   **Clamping Artifacts:** Clamping scalars outside the range of interest alters rendering quality for isovalues outside that range, though it preserves lossless compression for values within it [S2][S3][S4, unofficial].

## Subtopics

### Out-of-Core Compression
A variant for sparse volumes where inactive voxels (set to a fixed background value) are eliminated from storage to reduce memory footprint [S5, unofficial]. For closed manifold level sets, proper signs for inactive voxels are derived efficiently via a hierarchical flood-fill algorithm [S5, unofficial]. For non-closed level sets, an optional bit mask `mInsideMask` compactly encodes the inside/outside topology [S5, unofficial]. For arbitrary numbers of inactive voxel values, generic compression techniques like lossless RLE, Zip, or lossy bit quantization are applied directly to `mLeafDAT` [S5, unofficial]. This technique is used only for disk I/O, not runtime, because runtime decompression slows nonsequential access and causes memory fragmentation from changing `mLeafDAT` sizes [S5, unofficial].

## Operating characteristics
**Time Complexity:** Conversion is demanding [S2][S3]. On a single 2.16 GHz Opteron, conversion takes 8 seconds for one timestep of heptane data, and 45 minutes for an 8 GB LLNL timestep [S2][S3].
**Memory Complexity:** The conversion process requires approximately four times the memory footprint of the input volume [S2][S3]. The final compressed size varies by data sparsity and iso-range [S2][S3][S4, unofficial].
**Measured Performance:**
*   **Heptane (27.5M voxels, 8-bit):** Compresses to 3.96M (14%) at isovalue step 70, and 9.5M (33%) at step 152 [S1][S2][S3][S4, unofficial].
*   **LLNL Richtmyer Meshkov (8.0G):** Compresses to 687M (8.5%) at step 50, 1.89G (25%) at step 150, and 2.48G (30%) at step 270 [S1][S2][S3][S4, unofficial]. With iso-range clamping (64–127) at step 270, it compresses to 1.81G (22%) [S1][S2][S3][S4, unofficial].
*   **Femur (162M):** Compresses to 163M (101%) in full range, but to 9.0M (5.5%) when clamped to 100–163 [S4, unofficial].
*   **UNC CTHead (14.8M):** Compresses to 12.4M (84%), showing little benefit due to inherent measuring noise [S2][S3][S4, unofficial].
**Strengths:** Significantly smaller memory requirement than existing techniques [S2][S3][S4, unofficial]. Octree compression overhead is lower than acceleration structures for other methods (e.g., Parker et al. macrocells add 4.5%, Wald et al. kd-tree requires up to 3× footprint) [S2][S3][S4, unofficial].
**Limitations:** High memory usage during conversion [S2][S3]. Poor performance on high-variance, noisy data [S2][S3][S4, unofficial].

## Background
Introduced alongside interactive isosurface ray tracing of large octree volumes [S1][S2][S3][S4, unofficial]. The method leverages the spatial coherence of simulation data (fluid or mechanical) to achieve high compression ratios [S2][S3][S4, unofficial].

## Sources
[S1] Interactive Isosurface Ray Tracing of Large Octree Volumes, https://www.sci.utah.edu/~wald/Publications/2006/OctIso/octiso.pdf, fetched 2026-10-27
[S2] PDF Interactive Isosurface Ray Tracing of Large Octree Volumes, https://www.sci.utah.edu/~knolla/octiso-rt06.pdf, fetched 2026-10-28
[S3] PDF Interactive Isosurface Ray Tracing of Large Octree Volumes, https://collections.lib.utah.edu/dl_files/1d/58/1d589a03a725c9d894a3866ad32f1386f0613f9d.pdf, fetched 2026-10-28
[S4] RAY TRACING IMPLICIT SURFACES FOR INTERACTIVE ..., https://www.sci.utah.edu/~knolla/thesis.pdf, fetched 2026-10-29 (unofficial)
[S5] VDB: High-Resolution Sparse Volumes with Dynamic Topology (Academy Award Winner) [pdf], http://www.museth.org/Ken/Publications_files/Museth_TOG13.pdf, fetched 2026-10-26 (unofficial)

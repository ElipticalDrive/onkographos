# Haar Wavelet Compression

Also called: 3D Haar Wavelet Compression, 3D Haar Wavelet Compression with Random Access, Ihm and Park method, New Coder, Wavelet-Based 3D Volume Compression with Fast Random Access

## Overview

Haar Wavelet Compression is a lossy compression scheme for 3D volumetric data designed to achieve both high compression ratios and fast random access for interactive visualization [S1, unofficial][S2]. It solves the trade-off between storage efficiency and the latency of reconstructing individual voxels, which is critical for real-time volume rendering [S2]. Unlike traditional wavelet coders that use variable-length codes (e.g., zero-tree, Huffman) unsuitable for random access, this method uses a block-based data structure with fixed-length encoding to allow direct retrieval of specific regions [S1, unofficial][S2]. It partitions the volume into blocks and uses an octree-like subdivision to store sparse coefficients [S1, unofficial].

## How it works

### Inputs and Outputs
*   **Input:** A 3D volume dataset $V$ of size $W \times H \times D$, typically with 12-bit voxel values [S1, unofficial][S2].
*   **Output:** A compressed bitstream consisting of two coefficient arrays (`one-byte`, `two-byte`), a cell information chunk (flags and offsets), and metadata [S1, unofficial][S2].

### Data Structures
1.  **Unit Block:** The volume is partitioned into $16 \times 16 \times 16$ blocks [S1, unofficial].
2.  **Cell:** Each unit block is subdivided into $4 \times 4 \times 4 = 64$ subblocks called "cells" [S1, unofficial].
3.  **Cell Information Chunk:** A metadata structure for each unit block containing a $4 \times 4 \times 4$ one-bit flag block (64 bits) and offset information [S1, unofficial]. If the $i$-th bit is 1, the $i$-th cell contains non-zero coefficients; if 0, all coefficients in that cell are zero [S1, unofficial]. Offsets point to the start of the cell's coefficients in the `one-byte` or `two-byte` streams [S1, unofficial].
4.  **Coefficient Streams:** `one-byte` stores coefficients requiring 1 byte, and `two-byte` stores those requiring 2 bytes [S1, unofficial]. Cells are enumerated with positive integers in increasing order if they contain non-zero coefficients [S1, unofficial].

### Steps
1.  Partition the volume into $16 \times 16 \times 16$ blocks [S1, unofficial].
2.  Apply two passes of a 3D Haar wavelet transform to each block [S1, unofficial].
3.  Within each block, select $2 \times 2 \times 2$ subregions containing 8 coefficients $c_1, \dots, c_8$ [S1, unofficial].
4.  Compute the 8-band filter bank coefficients ($clll, cllh, \dots, chhh$) from the input coefficients [S1, unofficial].
5.  Threshold coefficients: Set coefficients below a threshold to zero to create a sparse representation [S1, unofficial][S2].
6.  Quantize non-zero coefficients: Group coefficients into blocks $G$ of at most 64 coefficients and map them to $[0, 255]$ using a uniform scalar quantizer [S2]. Alternatively, divide coefficients into `one-byte` and `two-byte` groups based on magnitude [S1, unofficial].
7.  Encode: For each $4 \times 4 \times 4$ cell, tag it with 0 in the flag block if all coefficients are zero, or enumerate it with a positive integer and store coefficients in the appropriate stream [S1, unofficial]. Store offsets in the cell information chunk [S1, unofficial].

### Formulas
*   **Forward Haar Basis Transformation:** Compute the 8-band filter bank coefficients from the 8 input coefficients in a $2 \times 2 \times 2$ subregion [S1, unofficial]:
    $$
    \begin{aligned}
    clll &= \frac{c_1 + c_2 + c_3 + c_4 + c_5 + c_6 + c_7 + c_8}{8} \\
    cllh &= \frac{c_1 + c_2 + c_3 + c_4 - c_5 - c_6 - c_7 - c_8}{8} \\
    clhl &= \frac{c_1 + c_2 - c_3 - c_4 + c_5 + c_6 - c_7 - c_8}{8} \\
    clhh &= \frac{c_1 + c_2 - c_3 - c_4 - c_5 - c_6 + c_7 + c_8}{8} \\
    chll &= \frac{c_1 - c_2 + c_3 - c_4 + c_5 - c_6 + c_7 - c_8}{8} \\
    chlh &= \frac{c_1 - c_2 + c_3 - c_4 - c_5 + c_6 - c_7 + c_8}{8} \\
    chhl &= \frac{c_1 - c_2 - c_3 + c_4 + c_5 - c_6 - c_7 + c_8}{8} \\
    chhh &= \frac{c_1 - c_2 - c_3 + c_4 - c_5 + c_6 + c_7 - c_8}{8}
    \end{aligned}
    $$
    Here, $c_1 \dots c_8$ are the coefficients in the subregion, and $clll$ represents their average [S1, unofficial].
*   **Inverse Haar Basis Transformation:** Reconstruct the 8 original coefficients from the filter bank coefficients [S1, unofficial]:
    $$
    \begin{aligned}
    c_1 &= clll + cllh + clhl + clhh + chll + chlh + chhl + chhh \\
    c_2 &= clll + cllh + clhl + clhh - chll - chlh - chhl - chhh \\
    c_3 &= clll + cllh - clhl - clhh + chll + chlh - chhl - chhh \\
    c_4 &= clll + cllh - clhl - clhh - chll - chlh + chhl + chhh \\
    c_5 &= clll - cllh + clhl - clhh + chll - chlh + chhl - chhh \\
    c_6 &= clll - cllh + clhl - clhh - chll + chlh - chhl + chhh \\
    c_7 &= clll - cllh - clhl + clhh + chll - chlh - chhl + chhh \\
    c_8 &= clll - cllh - clhl + clhh - chll + chlh + chhl - chhh
    \end{aligned}
    $$
*   **Quantization:** Map non-zero coefficients to $[0, 255]$ using block parameters [S2]:
    $$
    \tilde{C} = \left\lfloor \frac{A - B}{255} \times x + 0.5 \right\rfloor + B
    $$
    where $A = \max_{c \in G}(c)$, $B = \min_{c \in G}(c)$, $x$ is the quantization value, and $\tilde{C}$ is the reconstructed value [S2]. The inverse quantization reverses this mapping using the stored $A$ and $B$ parameters [S2].
*   **PSNR:** Calculated as $10 \log_{10}(\max(x_i^2) / \text{MSE})$, where $x_i$ is the original image value [S2].

### Parameters
*   **Block Size:** $16 \times 16 \times 16$ [S1, unofficial].
*   **Cell Size:** $4 \times 4 \times 4$ [S1, unofficial].
*   **Subregion Size:** $2 \times 2 \times 2$ [S1, unofficial].
*   **Decomposition Levels:** 2 passes of 3D Haar wavelet [S1, unofficial].
*   **Voxel Bit Depth:** Typically 12 bits (values 0–4095) [S1, unofficial][S2].
*   **Thresholding:** Per-slice or global threshold based on PSNR [S2].

### Edge Cases and Pitfalls
*   **Global Sorting:** Sorting all coefficients globally for thresholding is impractical for large volumes [S2]. The solution is to use per-slice thresholds [S2].
*   **Precision:** Rounding during quantization is negligible with respect to MSE if few coefficients remain [S2].
*   **Reconstruction Time:** Data reconstruction time is imperceptible compared to rendering tasks [S1, unofficial].

## Subtopics

### [Wavelet Compressed Volumetric Data Using Hashing](23850-wavelet-compressed-volumetric-data-using-hashing.md)
This method compresses volumetric data by storing sparse wavelet coefficients in hash tables to enable fast random access. It trades a small increase in Mean Squared Error (MSE) for significantly better compression ratios and lookup efficiency compared to storing exact top-n coefficients. It builds on [Haar Wavelet Compression](5378-haar-wavelet-compression.md) by introducing a specific hashing scheme for the resulting sparse coefficients. Choose this variant when hash-based lookup latency must be minimized at the cost of slightly higher distortion.

### 3D Wavelet Volume Partitioning
The volume is divided into smaller partitions of size $2^n$ voxels per side [S4]. Each partition is low-pass filtered by wavelets, resulting in a smooth subvolume stored in $\tilde{u}^3$ voxels [S4]. The original partition is high-pass filtered to produce $(2\tilde{u})^3 - \tilde{u}^3$ wavelet coefficients, which store the detail for each voxel in the low-pass filtered sub-volume [S4]. Eight neighbours' low-pass filtered $\tilde{u}^3$ voxel sub-volumes are grouped into a $(2\tilde{u})^3$ partition, and the process is repeated until there remains a single $\tilde{u}^3$ sub-volume [S4]. Choose this variant when hierarchical spatial coherence across multiple scales is required for adaptive rendering.

## Operating characteristics

*   **Compression Ratio:** Up to 28:1 with good fidelity [S2]. Other methods (Laplacian Pyramid, 2D subband) achieve 10:1 and 20:1 respectively, but often lack fast random access [S2].
*   **Performance:** Data reconstruction time is imperceptible compared to rendering tasks [S1, unofficial].
*   **Random Access:** Supports fast random access to individual voxels or regions via the block-based data structure, unlike zero-tree or Huffman coding [S1, unofficial][S2].
*   **Quality:** Good fidelity at compression ratios up to 28 [S2]. Blocking and contouring artifacts may appear at lower compression factors (e.g., 5:1) in some variants [S2].
*   **Hardware:** Efficient on standard CPUs due to simple Haar operations and fixed-length encoding [S1, unofficial][S2].
*   **Scaling:** Scales well with volume size due to block-based independent processing and per-slice thresholding [S2].
*   **Strengths/Limitations:** Strengths include fast random access and high compression; limitations include potential blocking artifacts and the need for block parameters during decoding [S2].

## Background

*   **Origin:** Presented by Insung Ihm and Sanghun Park [S1, unofficial][S2].
*   **Paper:** "Wavelet Based 3D Compression for Very Large Volume Data Supporting Fast Random Access" [S2].
*   **History:** Developed to address the limitations of previous wavelet compression schemes that either supported high compression ratios or fast random access, but not both [S2]. It borrows ideas from video compression (temporal prediction) but applies 3D wavelet transforms for spatial coherence [S2].
*   **Usage:** Used for interactive visualization of very large volume data, such as medical imaging (e.g., Visible Human dataset) [S1, unofficial][S2].

## Sources

[S1] Volumetric Medical Images Visualization on Mobile Devices, http://hdl.handle.net/2099.1/11308, fetched 2026-10-26 (unofficial)
[S2] Wavelet Based 3D Compression for Very Large Volume Data Supporting Fast Random Access, https://www.brics.dk/RS/99/34/index.html, fetched 2026-11-04
[S3] PDF A Survey of Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-7f10-48e5-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
[S4] Innovative Computing Systems in Volume Rendering for the Medical Images, https://doi.org/10.1145/3003733.3003752, fetched 2026-11-01

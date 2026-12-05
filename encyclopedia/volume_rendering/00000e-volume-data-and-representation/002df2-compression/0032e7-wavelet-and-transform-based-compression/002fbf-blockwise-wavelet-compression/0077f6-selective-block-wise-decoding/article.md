# Selective Block-wise Decoding

Also called: Block-wise Decoding for Wavelet-compressed Volumes

## Overview
Selective Block-wise Decoding is a decoding optimization for wavelet-compressed volumetric data that improves efficiency when data is accessed locally (block-wise) rather than completely randomly [S1]. It reuses wavelet coefficients and computations in the reconstruction formulas for voxels within an 8×8×8 block [S1]. This method builds on [Blockwise Wavelet Compression](6100-blockwise-wavelet-compression.md) by exploiting spatial locality in access patterns to reduce redundant calculations during the inverse wavelet transform [S1].

## How it works
**Inputs:** A wavelet-compressed volume data structure and a set of 8×8×8 voxel blocks to decode [S1].
**Outputs:** The uncompressed voxel values for the requested blocks [S1].

**Data Structures:**
The volume is partitioned into non-overlapping 8×8×8 blocks [S1]. The wavelet coefficients are stored in a structure that allows random access to the coefficients required for a specific block [S1]. The exact layout of the compressed coefficients is defined by the parent method [Blockwise Wavelet Compression](6100-blockwise-wavelet-compression.md) [S1].

**Steps:**
1. **Identify Target Blocks:** Determine the set of 8×8×8 blocks required by the application [S1].
2. **Iterate Blocks:** For each target block:
   a. **Retrieve Coefficients:** Access the wavelet coefficients corresponding to the spatial location of the current 8×8×8 block [S1].
   b. **Reuse Computations:** Perform the inverse wavelet transform for the 8×8×8 block [S1]. The reconstruction formulas for voxels within the same block share common intermediate calculations and coefficients [S1]. Instead of decoding each voxel independently, the algorithm computes shared terms once and applies them to all 512 voxels in the 8×8×8 block [S1].
   c. **Store Results:** Write the decoded voxel values to the output buffer [G].
3. **Repeat:** Continue until all requested blocks are decoded [S1].

**Formulas:**
The reconstruction for a voxel $v$ at local coordinates $(i,j,k)$ within a block uses shared coefficients $C$ and intermediate terms $T$: $v_{i,j,k} = \mathcal{F}(C, T_{i,j,k})$, where $\mathcal{F}$ is the inverse wavelet synthesis filter [S1]. Common sub-expressions for adjacent voxels are computed once and reused [S1]. Exact filter taps and mathematical expressions are Not given in the sources [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def decode_block(coefficients):
    # Initialize 8x8x8 output array for the block
    voxels = [[[0.0 for _ in range(8)] for _ in range(8)] for _ in range(8)]
    
    # Compute shared intermediate terms once for the entire 8x8x8 block [S1]
    # Exact wavelet synthesis filter taps and mathematical expressions are Not given in the sources [S1]
    shared_terms = [0.0] * len(coefficients)
    
    # Apply reconstruction formulas for each voxel, reusing shared terms [S1]
    for x in range(8):
        for y in range(8):
            for z in range(8):
                # Reuse shared computations to avoid redundant inverse wavelet transforms [S1]
                # Exact inverse wavelet synthesis filter application is Not given in the sources [S1]
                voxels[x][y][z] = sum(c * w for c, w in zip(coefficients, shared_terms))
    return voxels
```

**Edge Cases and Pitfalls:**
*   **Boundary Conditions:** If the volume dimensions are not multiples of 8, the last blocks may be partial [G].
*   **Decoding Overhead:** Decoding the whole volume block-wise is significantly slower than accessing uncompressed data, but the overhead is considered acceptable given memory requirements for large uncompressed volumes and the fact that volume renderers require orders of magnitude longer processing time [S1].

## Operating characteristics
**Time Complexity:** The decoding time is significantly slower than accessing uncompressed data directly, but the overhead is considered acceptable given the memory requirements for large uncompressed volumes and the fact that volume renderers require orders of magnitude longer processing time [S1]. The decoding time increases as the compression ratio decreases, because the significance map is less effective at low ratios [S1].

**Measured Performance:**
*   **Visible Man Volume (109:1 compression):**
    *   PC: 6.24 seconds [S1].
    *   SGI Octane: 14.22 seconds [S1].
    *   Simulated uncompressed access (PC): 1.48-2.20 seconds [S1].
*   **Engine Block Volume (20.6:1 compression):**
    *   PC: 0.59 seconds [S1].
    *   SGI Octane: 1.46 seconds [S1].
    *   Simulated uncompressed access (PC): 0.08 seconds [S1].

**Scaling:** The method scales with the number of blocks requested [S1]. Performance is affected by the compression ratio, with lower ratios (higher compression) leading to longer decoding times due to the reduced effectiveness of the significance map [S1].

**Strengths and Limitations:**
*   **Strengths:** Efficient for local access patterns; reduces memory footprint compared to uncompressed storage; performs best among compared methods for PSNR levels below 50 [S1].
*   **Limitations:** Slower than direct uncompressed access; may be slower than other methods at high PSNR levels if significance map improvements are applied to competing methods [S1].

## Background
Selective Block-wise Decoding was introduced in the paper "Fast Random Access to Wavelet Compressed Volumetric Data Using Hashing" [S1]. It was developed to address the inefficiency of decoding entire volumes when only local regions are needed, a common scenario in volume rendering and interactive visualization [S1]. The method builds on the blockwise wavelet compression framework to provide a practical solution for random access to compressed volumetric data [S1].

## Sources
[S1] Fast Random Access to Wavelet Compressed Volumetric Data Using Hashing, https://doi.org/10.7146/brics.v8i34.21694, fetched 2026-10-26

# Wavelet Compressed Volumetric Data Using Hashing

Also called: Hash-based Wavelet Compression, Sparse Table Hashing for Wavelets

## Overview
This method compresses volumetric data by storing sparse wavelet coefficients in hash tables to enable fast random access [S1]. It trades a small increase in Mean Squared Error (MSE) for significantly better compression ratios and lookup efficiency compared to storing exact top-n coefficients [S1]. It builds on [Haar Wavelet Compression](5378-haar-wavelet-compression.md) by introducing a specific hashing scheme for the resulting sparse coefficients [S1].

## How it works
**Inputs:** A 3D volume of scalar values [S1].
**Outputs:** A compressed representation consisting of hash tables for wavelet coefficients and significance maps for average coefficients [S1].

**Data Structures:**
1. **Hash Tables:** Two tables ($T_1, T_2$) per wavelet level [S1]. Each entry stores:
    * Quotient: $\phi_i(x, y, z) \div r$ [S1].
    * Quantized Value: Uniformly quantized coefficient value [S1].
    * Subband Number: Packed with the quotient to distinguish subbands within the merged table [S1].
    * Empty Cell Marker: A specific quotient value $((a(p-1) + b) \mod p) \div r$ that does not match any valid spatial index quotient [S1].
2. **Significance Map:** Stored with each average coefficient [S1]. Uses 10 bits per average coefficient:
    * 8 bits for Level 1: One bit per $2 \times 2 \times 2$ block (8 blocks correspond to one average coefficient) [S1].
    * 1 bit for Level 2: Indicates if all 7 coefficients at that level for the corresponding block are zero [S1].
    * 1 bit for Level 3: Indicates if all 7 coefficients at that level are zero [S1].

**Parameters:**
* **Decomposition Levels:** 3 levels (1 average, 3 detail levels) [S1].
* **Hash Table Size ($r$):** Determined by the number of non-zero coefficients remaining after global thresholding at each level [S1].
* **Quantization Bits:**
    * Level 1: 4.0 to 7.5 bits, depending on compression ratio [S1].
    * Levels 2 and 3: Increase desired bits by 1.5 bits per level to account for $\sqrt{2}/2$ scaling of wavelet coefficients [S1].
    * Total bits per entry (Quotient + Quantized Value) must be an integer [S1].

**Algorithm Steps:**

1. **Wavelet Transform:** Apply a 3D Haar wavelet transform to the volume for 3 levels [S1]. This produces one level of average coefficients and three levels of wavelet coefficients [S1]. Each level consists of 7 subbands [S1].
2. **Thresholding:** Perform global thresholding on the wavelet coefficients [S1]. Count the non-zero coefficients at each subband level to determine the size $r$ of the hash tables for that level [S1].
3. **Quantization:** Uniformly quantize the non-zero wavelet coefficients [S1]. Choose the number of quantization levels such that the quantization index and the quotient fit into an integer number of bits [S1].
4. **Hash Function Definition:** Define two pseudo-random permutations $\phi_1(x, y, z)$ and $\phi_2(x, y, z)$ [S1]. For a subband $s$ (numbered 0 to 6) and spatial index $(x, y, z)$, the hash functions are:
   $$ h_{0i}(x, y, z, s) = (\phi_i(x, y, z) + s) \mod r \quad \text{for } i=1, 2 $$
   This ensures coefficients for the same spatial position in different subbands have consecutive hash values [S1].
5. **Storage (Hashing):**
    * For each non-zero coefficient at spatial index $(x, y, z)$ in subband $s$ and level $L$:
    * Calculate $h_{01}$ and $h_{02}$ [S1].
    * Store the coefficient's quantized value and the quotient $\phi_1(x, y, z) \div r$ in entry $h_{01}$ of table $T_1$ [S1].
    * Store the coefficient's quantized value and the quotient $\phi_2(x, y, z) \div r$ in entry $h_{02}$ of table $T_2$ [S1].
    * Pack the subband number $s$ with the quotient in the table entry to allow distinction between subbands [S1].
    * Mark empty cells in the hash tables with the empty cell marker quotient [S1].
6. **Significance Map Generation:**
    * For each average coefficient:
    * Level 1: Divide the subband into $2 \times 2 \times 2$ blocks [S1]. Set 8 bits in the map, one for each block, if all 7 coefficients in that block are zero [S1].
    * Level 2: Set 1 bit if all 7 coefficients for the corresponding block are zero [S1].
    * Level 3: Set 1 bit if all 7 coefficients are zero [S1].

**Reconstruction:**
1. Look up the average coefficient and its 10-bit significance map [S1].
2. For each subband level $L$ (1, 2, 3):
    * Check the significance map [S1]. If the map indicates all coefficients are zero for the current spatial location, skip this level [S1].
    * Otherwise, look up the 7 coefficients in the sparse table for level $L$ [S1].
    * Evaluate $\phi_1(x, y, z)$ and $\phi_2(x, y, z)$ [S1].
    * Start at positions $p_1 = \phi_1(x, y, z) \mod r$ in $T_1$ and $p_2 = \phi_2(x, y, z) \mod r$ in $T_2$ [S1].
    * Extract two sequences of 7 consecutive entries (quotients and subband numbers) starting from $p_1$ and $p_2$ respectively [S1].
    * For each subband $s \in \{0, \dots, 6\}$:
        * Check if the quotient in sequence $i$ (where $i=1$ for $T_1$, $i=2$ for $T_2$) equals $\phi_i(x, y, z) \div r$ AND the subband number equals the sequence index (0 to 6) [S1].
        * If both conditions are met, the coefficient is non-zero [S1]. Calculate its value from the quantized value [S1].
        * Otherwise, the coefficient is zero [S1].
3. **Selective Block-wise Decoding (Optimization):**
    * To reconstruct an $8 \times 8$ block of voxels, retrieve all 512 wavelet coefficients (1 average and all associated details) [S1].
    * Reuse computations to reduce additions/subtractions from 56 to 24 operations [S1].

**Pitfalls:**
* **Empty Cells:** Must be distinguished from valid entries using the specific empty quotient marker [S1].
* **Precision:** Quantization bits must be chosen to balance distortion and integer bit packing [S1].
* **Boundaries:** The hash function modification for subbands assumes subbands are numbered 0-6 and accessed consecutively [S1].

## Operating characteristics
* **Time Complexity:** Lookup is $O(1)$ on average due to hashing, but requires checking two sequences of 7 entries per level during reconstruction [S1]. Block-wise decoding reduces arithmetic operations [S1].
* **Memory Complexity:** Depends on the sparsity of the wavelet coefficients [S1]. Hash table size is determined by the number of non-zero coefficients after thresholding [S1].
* **Performance:** Achieves lower compression ratios on less sparse data (e.g., Engine Block dataset) compared to more sparse data (e.g., Visible Man dataset) [S1].
* **Strengths:** Fast random access, good compression ratios for sparse volumes, cache-friendly merging of subbands [S1].
* **Limitations:** Slightly higher MSE compared to storing exact top-n coefficients due to thresholding and hashing approximations [S1].

## Background
This method was developed to address the challenge of efficiently storing and accessing sparse wavelet coefficients in volumetric data [S1]. It builds on the Haar Wavelet Transform on Omnitrees and Haar Wavelet Compression methods [S1]. The approach was presented in a paper focusing on fast random access to wavelet compressed volumetric data using hashing [S1].

## Sources
[S1] Fast Random Access to Wavelet Compressed Volumetric Data Using Hashing, https://doi.org/10.7146/brics.v8i34.21694, fetched 2026-10-26

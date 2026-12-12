# L2 Norm Wavelet Compression

Also called: L2 compression, Wavelet image compression using the L2 norm [S1, unofficial]

## Overview
L2 Norm Wavelet Compression is a lossy data compression method for volume data that selects a subset of wavelet coefficients to minimize the $L_2$ error norm of the reconstructed signal relative to the original [S1, unofficial]. It solves the problem of reducing storage and bandwidth requirements for large volumetric datasets while providing a guaranteed upper bound on the reconstruction error [S1, unofficial]. It differs from its siblings, such as [Laplacian Pyramid Volume Rendering](2261-laplacian-pyramid-volume-rendering.md) and [B-spline Wavelet Compression](5377-b-spline-wavelet-compression.md), by using a fixed orthonormal basis (typically Haar) and a magnitude-based thresholding strategy that directly optimizes the squared error sum, rather than using predictive coding or different basis functions [S1, unofficial].

## How it works
**Inputs:** A volume dataset $V$ of size $N \times N \times N$ (or 2D image $N \times N$) [S1, unofficial].
**Outputs:** A compressed bitstream containing the indices and values of the retained coefficients, and the error tolerance $\epsilon$ used [S1, unofficial].

**Data Structures:**
1. **Coefficient Array:** A 1D array of size $M = N^3$ (or $N^2$) storing the wavelet coefficients [S1, unofficial].
2. **Sorted Indices:** An array of integers mapping the sorted order back to the original coefficient positions [S1, unofficial].
3. **Error Tolerance:** A scalar $\epsilon \ge 0$ [S1, unofficial].

**Steps:**
1. **Transform:** Compute the wavelet coefficients of the input data using the normalized two-dimensional (or three-dimensional) Haar wavelet basis [S1, unofficial]. Let the resulting coefficients be $c_0, c_1, \dots, c_{M-1}$ [S1, unofficial]. The basis is orthonormal, meaning $\langle u_i, u_j \rangle = \delta_{ij}$ [S1, unofficial].
2. **Sort:** Sort the coefficients in order of decreasing magnitude to produce a permutation $\sigma$ such that:
   $$ |c_{\sigma(0)}| \ge |c_{\sigma(1)}| \ge \dots \ge |c_{\sigma(M-1)}| $$
   [S1, unofficial].
3. **Thresholding:** Determine the number of retained coefficients $M'$ and the set of discarded coefficients [S1, unofficial]. There are two equivalent approaches described in the sources:
   *Approach A: Direct Error Calculation*
   Find the least integer $M' < M$ such that the sum of squared discarded coefficients is less than the error tolerance $\epsilon^2$:
   $$ \sum_{i=M'}^{M-1} (c_{\sigma(i)})^2 < \epsilon^2 $$
   [S1, unofficial]. The approximation $f_{M'}(x)$ is constructed using only the first $M'$ coefficients in the sorted sequence [S1, unofficial]. The $L_2$ error norm is:
   $$ \|f(x) - f_{M'}(x)\|_2^2 = \sum_{i=M'}^{M-1} (c_{\sigma(i)})^2 < \epsilon^2 $$
   [S1, unofficial]. This follows from the orthonormality of the basis [S1, unofficial].
   *Approach B: Iterative Thresholding*
   Repeatedly discard all coefficients smaller in magnitude than a threshold, doubling the threshold in each iteration, until the allowable error level is achieved [S1, unofficial]. This is an efficient implementation of the same magnitude-based selection [S1, unofficial].
4. **Encode:** Store the indices $\sigma(i)$ for $i < M'$ and their corresponding values [S1, unofficial]. The parameter $M'$ is the number of retained coefficients [S1, unofficial].

**Parameters:**
* $\epsilon$: User-specified error tolerance. For lossless compression, $\epsilon = 0$ [S1, unofficial].
* $M'$: Number of retained coefficients after sorting and thresholding [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def l2_norm_wavelet_compress(volume_data, epsilon):
    # Step 1: Transform
    # Standard separable orthonormal Haar transform applied along each axis [G].
    coefficients = orthonormal_haar_transform(volume_data)
    
    # Flatten to 1D array of (magnitude, original_index, value)
    indexed_coeffs = []
    for i, c in enumerate(coefficients.flatten()):
        indexed_coeffs.append((abs(c), i, c))
        
    # Step 2: Sort
    # Sort by magnitude descending to produce permutation sigma [S1, unofficial].
    indexed_coeffs.sort(key=lambda x: x[0], reverse=True)
    M = len(indexed_coeffs)
    
    # Step 3: Thresholding (Approach A)
    # Find least M' < M such that sum of squared discarded coefficients < epsilon^2 [S1, unofficial].
    if epsilon == 0:
        M_prime = M
    else:
        M_prime = 0
        tail_sum = 0.0
        # Accumulate from smallest coefficients (end of sorted list)
        for i in range(M - 1, -1, -1):
            tail_sum += indexed_coeffs[i][0] ** 2
            if tail_sum < epsilon ** 2:
                M_prime = i
                break
                
    # Step 4: Encode
    compressed_indices = []
    compressed_values = []
    for i in range(M_prime):
        mag, idx, val = indexed_coeffs[i]
        compressed_indices.append(idx)
        compressed_values.append(val)
        
    return compressed_indices, compressed_values, epsilon

def orthonormal_haar_transform(data):
    # Standard separable orthonormal Haar wavelet transform applied along each axis [G].
    # Returns flattened array of coefficients.
    pass
```

**Edge Cases and Pitfalls:**
* **Precision:** The calculation of the error sum must use sufficient precision to avoid rounding errors affecting the threshold decision, especially when $\epsilon$ is small [G].
* **Boundaries:** The Haar wavelet transform requires handling boundaries. Implementation must define padding or boundary conditions (e.g., zero-padding, symmetric extension) consistently for both transform and inverse transform [G].
* **Degenerate Input:** If the input data is constant, all detail coefficients are zero [G]. The algorithm will retain only the approximation coefficient (DC component) if $\epsilon > 0$, achieving high compression [G].

## Subtopics

### [Reconstructed Data Storage with Greedy Optimization](6626-reconstructed-data-storage-with-greedy-optimization.md)
This method selects which nodes in a wavelet tree should have their data pre-reconstructed and stored on disk to trade storage space for run-time efficiency. It solves the problem of limited storage by maximizing the reduction in reconstruction time subject to a per-processor storage constraint. It differs from its parent, [L2 Norm Wavelet Compression](3542-l2-norm-wavelet-compression.md), by formulating node selection as a benefit-cost optimization solved via a greedy heuristic.

### RGB Vector Wavelet Compression
A compression method for RGB color images by treating them as volume data with vector-valued voxels (r,g,b), reusing the CT wavelet transform and compression scheme [S2, unofficial]. It is chosen when compressing color volume data or stacked RGB images [S2, unofficial].
* **Definition:** Treat RGB images as volume data where voxels are vector-valued (r,g,b) [S2, unofficial].
* **Step:** Quantize the 3-byte vector coefficients to 1-byte indices of a color table to improve compression ratio [S2, unofficial].
* **Parameter:** Input bit depth is 24-bit per voxel (r,g,b). Coefficients are stored in a 3-byte stream [S2, unofficial].

## Operating characteristics
**Measured Performance:** The method demonstrates high compression ratios [S1, unofficial]. For example, compression ratios of 1.22 bits/voxel (bpv), 0.4 bpv, and 0.10 bpv were demonstrated [S1, unofficial].
**Strengths:** Provides a guaranteed bound on the $L_2$ error [S1, unofficial].
**Limitations:** The artifacts introduced can be visible at high compression ratios (e.g., 0.10 bpv) [S1, unofficial].

## Background
**Origin:** The method was proposed in the context of volume data compression and multiresolution decomposition [S1, S2, unofficial].
**History:** It is based on the properties of orthonormal wavelet bases, specifically the Haar basis [S1, unofficial]. The approach was applied to CT data and RGB images [S1, S2, unofficial].
**Usage:** Used in medical imaging (CT data) and computer graphics for volume rendering and compression [S1, S2, unofficial].

## Sources
[S1] Direct rendering of multiresolution decomposed volume data., https://doi.org/10.82465/4870, fetched 2026-10-26 (unofficial)
[S2] Wavelet-based 3D Compression, https://www.nlm.nih.gov/research/visible/vhpconf98/AUTHORS/PARK/SECTION2.HTM, fetched 2026-10-26 (unofficial)

# L2 Norm Wavelet Compression

Also called: L2 compression, Wavelet image compression using the L2 norm

## Overview
L2 Norm Wavelet Compression is a lossy compression method for volume data that selects a subset of wavelet coefficients to minimize the $L_2$ error norm between the original and reconstructed data [S1, unofficial]. It solves the problem of achieving high compression ratios while providing a strict, user-controllable bound on the reconstruction error [S1, unofficial]. It builds on [Wavelet and Pyramid Transforms](3856-wavelet-and-pyramid-transforms.md) and differs from [B-spline Wavelet Compression](5377-b-spline-wavelet-compression.md), [Biorthogonal Wavelet Compression](5381-biorthogonal-wavelet-compression.md), [Wavelet Slice Compression (Video Coding Approach)](5379-wavelet-slice-compression-video-coding-approach.md), [Wavelet Compression (Haar Basis)](5779-wavelet-compression-haar-basis.md), [Discrete Wavelet Packet Transform](6049-discrete-wavelet-packet-transform.md), [3D Discrete Wavelet Transform](6083-3d-discrete-wavelet-transform.md), [Block-based intra-band prediction](7449-block-based-intra-band-prediction.md), [Lifting-Based Temporal Wavelet Transform](8249-lifting-based-temporal-wavelet-transform.md), [Independent vectors in every channel](8628-independent-vectors-in-every-channel.md), [Mask Compression Pipeline](9683-mask-compression-pipeline.md), [Shearlet Transform](10813-shearlet-transform.md), [Dual-Tree Complex Wavelet Transform](12543-dual-tree-complex-wavelet-transform.md), [Region of Interest Update Protocol](16206-region-of-interest-update-protocol.md), [Piecewise-Linear Haar Transform](17593-piecewise-linear-haar-transform.md), and [Foveated Volume Extraction in Wavelet Domain](20675-foveated-volume-extraction-in-wavelet-domain.md) by using a specific thresholding strategy based on coefficient magnitude sorting to guarantee the $L_2$ error bound, rather than relying on perceptual models or fixed bit-depth quantization [S1, unofficial].

## How it works
**Inputs:** A volume dataset $V$ decomposed into a set of wavelet coefficients $C = \{c_0, c_1, \dots, c_{M-1}\}$ using an orthonormal basis (typically the normalized two-dimensional Haar wavelet basis) [S1, unofficial].
**Outputs:** The indices and values of the retained coefficients, along with metadata defining the error tolerance $\epsilon$ and the number of retained coefficients $M'$ [S1, unofficial].

**Data Structures:**
The coefficients are stored in an array. For RGB data, coefficients are 3-byte vectors $(r,g,b)$ [S2, unofficial].

**Steps:**
1.  **Transform:** Compute the wavelet coefficients $C$ for the input volume [S1, unofficial].
2.  **Sort:** Sort the coefficients in order of decreasing magnitude to produce a sequence $c_{\sigma(0)}, c_{\sigma(1)}, \dots, c_{\sigma(M-1)}$ such that $|c_{\sigma(0)}| \ge |c_{\sigma(1)}| \ge \dots \ge |c_{\sigma(M-1)}|$ [S1, unofficial].
3.  **Threshold/Select:** Find the least integer $M' < M$ such that the sum of the squared discarded coefficients is less than the squared error tolerance $\epsilon^2$:
    $$ \sum_{i=M'}^{M-1} (c_{\sigma(i)})^2 < \epsilon^2 $$
    Alternatively, repeatedly discard all coefficients smaller in magnitude than a threshold $T$, doubling $T$ in each iteration until the allowable error level is achieved [S1, unofficial].
4.  **Encode:** Store the indices and values of the retained coefficients $c_{\sigma(0)}, \dots, c_{\sigma(M'-1)}$ [S1, unofficial].

**Formulas:**
The $L_2$ error norm for the approximation $f_{M'}(x)$ using the first $M'$ coefficients is:
$$ \|f(x) - f_{M'}(x)\|_2^2 = \sum_{i=M'}^{M-1} (c_{\sigma(i)})^2 < \epsilon^2 $$
This follows from the orthonormality of the basis [S1, unofficial].

**Parameters:**
*   $\epsilon$: User-specified error tolerance. For lossless compression, $\epsilon = 0$ [S1, unofficial].
*   $M'$: Number of retained coefficients after sorting and thresholding [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def l2_norm_wavelet_compress(coefficients, epsilon):
    """
    Compress wavelet coefficients using L2 norm thresholding.
    
    Args:
        coefficients (list of float): The wavelet coefficients c_0 ... c_{M-1}.
        epsilon (float): The maximum allowed L2 error norm.
        
    Returns:
        list of tuple: List of (original_index, value) for retained coefficients.
        int: The number of retained coefficients M'.
    """
    M = len(coefficients)
    
    # Step 1: Sort coefficients by magnitude (descending), preserving original indices
    indexed_coeffs = [(i, coefficients[i]) for i in range(M)]
    indexed_coeffs.sort(key=lambda x: abs(x[1]), reverse=True)
    
    # Step 2: Compute squared magnitudes and suffix sums of discarded energy
    sq_mags = [c**2 for _, c in indexed_coeffs]
    suffix_sum = [0] * (M + 1)
    for i in range(M - 1, -1, -1):
        suffix_sum[i] = suffix_sum[i+1] + sq_mags[i]
        
    # Step 3: Find the least M' such that the tail energy (discarded coefficients) < epsilon^2
    M_prime = M
    for k in range(M + 1):
        if suffix_sum[k] < epsilon**2:
            M_prime = k
            break
            
    # Step 4: Collect retained coefficients
    retained = []
    for i in range(M_prime):
        original_index, value = indexed_coeffs[i]
        retained.append((original_index, value))
        
    return retained, M_prime
```

**Edge Cases:**
*   If $\epsilon = 0$, all coefficients must be retained for lossless compression [S1, unofficial].
*   If the total energy of the volume is less than $\epsilon^2$, zero coefficients may be retained, resulting in a zero-volume reconstruction [G].
*   Boundary effects in the wavelet transform (e.g., padding) can introduce artifacts at the volume edges [G].

## Subtopics

### [Reconstructed Data Storage with Greedy Optimization](6626-reconstructed-data-storage-with-greedy-optimization.md)
This method selects which nodes in a wavelet tree should have their data pre-reconstructed and stored on disk to trade storage space for run-time efficiency. It solves the problem of limited storage by maximizing the reduction in reconstruction time subject to a per-processor storage constraint. It differs from its parent, [L2 Norm Wavelet Compression](3542-l2-norm-wavelet-compression.md), by formulating node selection as a benefit-cost optimization solved via a greedy heuristic.

### RGB Vector Wavelet Compression
A compression method for RGB color images by treating them as volume data with vector-valued voxels $(r,g,b)$, reusing the CT wavelet transform and compression scheme [S2, unofficial]. It differs from scalar compression by quantizing the 3-byte vector coefficients to 1-byte indices of a color table to improve compression ratio [S2, unofficial]. It is chosen when compressing color volume data where color palette reduction is effective [S2, unofficial].

## Operating characteristics
*   **Performance:** Demonstrated compression ratios of 1.22 bits/voxel (bpv), 0.4 bpv, and 0.10 bpv [S1, unofficial].
*   **Strengths:** Provides a strict, predictable error bound ($L_2$ norm) [S1, unofficial].
*   **Limitations:** May introduce visible artifacts at high compression ratios (e.g., 0.10 bpv) [S1, unofficial].

## Background
Originated in the context of wavelet image and volume compression, specifically utilizing the orthonormality of the Haar wavelet basis to simplify the selection of coefficients for minimal $L_2$ error [S1, unofficial]. It is used in medical imaging and scientific visualization where error bounds are critical [S1, S2, unofficial].

## Sources
[S1] Direct rendering of multiresolution decomposed volume data., https://doi.org/10.82465/4870, fetched 2026-10-26 (unofficial)
[S2] Wavelet-based 3D Compression, https://www.nlm.nih.gov/research/visible/vhpconf98/AUTHORS/PARK/SECTION2.HTM, fetched 2026-10-26 (unofficial)

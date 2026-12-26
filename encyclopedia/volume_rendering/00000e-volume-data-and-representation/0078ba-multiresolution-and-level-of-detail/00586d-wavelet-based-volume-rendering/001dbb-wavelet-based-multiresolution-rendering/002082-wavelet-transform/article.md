# Wavelet Transform

Also called: Discrete Wavelet Transform, Fast Orthogonal Wavelet Transform, Fast Wavelet Transform, Mallat's Fast Wavelet Transform

## Overview
The Wavelet Transform is a multiresolution analysis algorithm that decomposes a signal into a hierarchy of approximation and detail coefficients using filter banks [S1, unofficial][S4]. It avoids the fixed spatial-frequency resolution limit of windowed Fourier transforms by decomposing the signal into translations and dilations of a unique function, providing a sparse hierarchical representation that maintains spatial locality [S1, unofficial][S4]. Unlike the Laplacian pyramid scheme, it is orientation-sensitive and avoids image fragmentation by using basis functions with local support in both spatial and frequency domains [S1, unofficial][S2, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A discrete signal or volume data array $f$ sampled at $N$ points [S5].
*   **Output:** A set of approximation coefficients $c^L$ at the coarsest level $L$, and a set of detail coefficients $d^1, \dots, d^L$ for each level [S1, unofficial].

**Data Structures**
The transform produces a hierarchical tree of coefficients [S1, unofficial]. For each level $j$, the data splits into approximation coefficients $c^j$ (low-frequency content) and detail coefficients $d^j$ (high-frequency content) [S1, unofficial]. In 2D, a single level produces four subbands: one approximation (LL) and three details (HL, LH, HH) [S1, unofficial]. In 3D, the described approach generates one subband per level for data of any dimension, unlike image processing methods that yield three subbands per level in 2D and seven in 3D [S6].

**Parameters**
*   **Filters:** The choice of wavelet determines the filters. Linear B-spline wavelets are commonly used [S6]:
    *   Low-pass (scaling) filter $h$: $h[n] = \frac{1}{8}[-1, 2, 6, 2, -1]$ for decomposition, $h[n] = \frac{1}{2}[1, 2, 1]$ for reconstruction [S6].
    *   High-pass (wavelet) filter $g$: $g[n] = \frac{1}{2}[1, -2, 1]$ for decomposition, $g[n] = \frac{1}{8}[1, 2, -6, 2, 1]$ for reconstruction [S6].
*   **Levels ($L$):** The number of decomposition steps. Iterations stop when only 1 scaling coefficient remains or a desired level is reached [S5].

**Formulas**
The decomposition is defined by convolution with filters followed by downsampling [S1, unofficial][S3]:
$$ c^1_k = \sum_n h(n - 2k) c^0_n $$
$$ d^1_k = \sum_n g(n - 2k) c^0_n $$
where $h(n) = 2^{-1/2} \int \phi(2x)\phi(x-n)dx$ and $g(n) = 2^{-1/2} \int \phi(-2x)\phi(x-n)dx$ [S1, unofficial].
The discrete wavelet coefficient for a function $f$ is:
$$ d_{jk} = \sum_{x=-\infty}^{\infty} f(x) \frac{1}{2^j} \psi\left(\frac{x - 2^j k}{2^j}\right) $$
[S5].

**Steps**
1.  **Initialization:** Project the input signal $f$ onto the scaling functions at the finest scale to obtain initial coefficients $a_{0k}$ [S5].
    $$ a_{0k} = \int_{-\infty}^{\infty} f(x) \phi(x - k) dx $$
    [S5].
2.  **Decomposition (Analysis):**
    a.  Apply the low-pass filter $h$ to the current coefficients to produce approximation coefficients, and the high-pass filter $g$ to produce detail coefficients [S4].
    b.  Downsample the results by a factor of 2 (keep every second sample) [S3, S6].
    c.  Recursively apply steps 2a–2b to the new approximation coefficients until the desired level $L$ is reached [S4, S6].
3.  **2D/3D Extension:**
    a.  **2D:** Apply the 1D transform alternately to rows and columns [S1, unofficial]. First, apply to each row, creating coarse ($f_A$) and detailed ($f_H$) images [S1, unofficial]. Then, apply to the columns of the intermediate image, resulting in four subbands: LL (coarse), HL, LH, HH (details) [S1, unofficial][S6].
    b.  **3D:** Cycle through dimensions x, y, and z [S6]. This approach generates one subband per level for data of any dimension, requiring fewer computations than methods that process high-pass coefficients twice [S6].
4.  **Reconstruction (Synthesis):**
    a.  Upsample the approximation and detail coefficients by inserting zeros between samples [S6].
    b.  Apply the reconstruction low-pass filter $h$ and high-pass filter $g$ [S6].
    c.  Combine the filtered upsampled streams to reconstruct the signal at the next finer scale [S6].
    d.  Repeat until the original resolution is restored [S6].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dwt_1d(signal, h, g):
    """One level of 1D discrete wavelet transform with zero-padding boundary handling [G]."""
    M = len(h)
    N = len(signal)
    approx = []
    details = []
    for k in range((N + M - 1) // 2):
        a_val = 0.0
        d_val = 0.0
        for n in range(M):
            idx = 2 * k + n
            val = signal[idx] if idx < N else 0.0
            a_val += h[n] * val
            d_val += g[n] * val
        approx.append(a_val)
        details.append(d_val)
    return approx, details

def dwt_2d(matrix, h, g, levels=1):
    """2D separable wavelet transform returning LL, HL, LH, HH subbands."""
    current = [row[:] for row in matrix]
    subbands = []
    for _ in range(levels):
        row_approx = []
        row_detail = []
        for row in current:
            a, d = dwt_1d(row, h, g)
            row_approx.append(a)
            row_detail.append(d)
        # Column processing for LL (low, low)
        ll = []
        for c in range(len(row_approx[0])):
            col = [row_approx[r][c] for r in range(len(row_approx))]
            a, _ = dwt_1d(col, h, g)
            ll.append(a)
        # Column processing for LH (low, high)
        lh = []
        for c in range(len(row_detail[0])):
            col = [row_detail[r][c] for r in range(len(row_detail))]
            a, _ = dwt_1d(col, h, g)
            lh.append(a)
        # Column processing for HL (high, low)
        hl = []
        for c in range(len(row_approx[0])):
            col = [row_approx[r][c] for r in range(len(row_approx))]
            _, d = dwt_1d(col, h, g)
            hl.append(d)
        # Column processing for HH (high, high)
        hh = []
        for c in range(len(row_detail[0])):
            col = [row_detail[r][c] for r in range(len(row_detail))]
            _, d = dwt_1d(col, h, g)
            hh.append(d)
        subbands.append((ll, hl, lh, hh))
        current = ll
    return subbands
```
*Note: The pseudocode stores $d^1, \dots, d^L$ and $c^L$ implicitly in the `subbands` list and final `current` array. The 3D extension cycles dimensions x, y, z [S6].*

**Edge Cases and Pitfalls**
*   **Quantization Error:** Lossy compression introduces quantization error, but it is smoothly distributed across the domain by the inverse transform, making it often unrecognizable to the human eye [S2, unofficial].
*   **Data Loss:** Loss of data depends on the choice of wavelet function and thresholding of coefficients close to zero [S4].
*   **Support Size:** Extending the FWT to regions-of-interest or single cells is efficient only if the spatial support of the chosen wavelet is small (e.g., Haar wavelet) [S5].

## Subtopics

### [Haar Wavelet Transform](11152-haar-wavelet-transform.md)
The simplest orthogonal wavelet-based algorithm used to generate multi-resolution (MR) data models by applying low-pass and high-pass filters to discrete data, yielding summary and detail information. It decomposes a signal into a coarse-level approximation and detail coefficients, chosen for its simplicity and direct correspondence with octree/quadtree structures, which enables easy data searching and reconstruction in volume rendering. Unlike windowed Fourier transforms, it avoids fixed resolution limits by providing a hierarchical representation of the volume.

## Operating characteristics
*   **Time Complexity:** Linear time $O(N)$ for wavelets with finite spatial support and functions $f$ sampled at $N$ points [S2, unofficial][S5].
*   **Memory Complexity:** Requires storage for all detail coefficients and the final approximation coefficients [S1, unofficial].
*   **Performance:** Lossy compression achieves high compression rates in the order of 64:1 with almost invisible artifacts [S2, unofficial].
*   **Strengths:**
    *   Sparse representation for highly detailed functions [S2, unofficial].
    *   Local support in both spatial and frequency domains, eliminating the need for image fragmentation required by DCT [S2, unofficial].
    *   Orientation sensitivity, unlike the 2D Laplacian pyramid scheme [S1, unofficial].
    *   Suitable for block-based and multiresolution volume rendering [S4].
*   **Limitations:**
    *   Loss of data depends on the choice of wavelet function and thresholding of coefficients close to zero [S4].
    *   The decomposition is near lossless in general, but irreversible wavelet functions result in lossy approximation [S4].
*   **When to use:** Ideal for compressed volume rendering, progressive transmission, and multiresolution visualization where spatial locality and hierarchical detail are required [S4].

## Background
The wavelet transform was introduced for compressed volume rendering by Muraki [S4]. The transform was defined by Jean Morlet to avoid the fixed resolution limit of windowed Fourier transforms, decomposing the signal into a family of functions that are translations and dilations of a unique function [S1, unofficial]. Stephan Mallat exploited multiresolution analysis to construct an efficient decomposition and reconstruction algorithm for 2-D images, which is more efficient and orientation-selective than the Laplacian pyramid scheme [S1, unofficial]. The method is widely used in block-wise hierarchical decomposition (octree) with entropy encoding, block caching, and projective classification [S4].

## Sources
[S1] Direct rendering of multiresolution decomposed volume data., https://doi.org/10.82465/4870, fetched 2026-10-26 (unofficial)
[S2] Multiresolution modeling for scientific visualization, https://escholarship.org/uc/item/5317385v, fetched 2026-10-26 (unofficial)
[S3] Wavelet Based 3D Compression for Very Large Volume Data Supporting Fast Random Access, https://www.brics.dk/RS/99/34/index.html, fetched 2026-11-04
[S4] PDF State-of-the-art in Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-1fe0-1a53-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
[S5] Efficient volumetric mapping of multi-scale environments using wavelet-based compression, https://zenodo.org/records/7993757, fetched 2026-10-27
[S6] Multiresolution Distance Volumes for Progressive Surface Compression, https://digital.library.unt.edu/ark:/67531/metadc1409942/?q=volume data compression rendering, fetched 2026-10-28

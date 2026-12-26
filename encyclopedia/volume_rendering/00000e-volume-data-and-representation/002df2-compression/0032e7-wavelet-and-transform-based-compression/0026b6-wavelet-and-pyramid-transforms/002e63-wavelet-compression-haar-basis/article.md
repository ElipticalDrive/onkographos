# Wavelet Compression (Haar Basis)

Also called: Global Oracle (Orthogonal), Haar Wavelet Linear Algebra Approach, Haar wavelet decomposition, Matrix-based Haar Transform, Multiresolution Image Compression, Wavelet Coefficient Thresholding, Wavelet Thresholding

## Overview
Wavelet Compression (Haar Basis) is a compression method that expresses an original set of data using a smaller set of coefficients via the Haar wavelet basis, supporting both lossy and lossless modes [S1, unofficial]. It solves the problem of storing and transmitting large volumetric datasets by exploiting sparsity: most wavelet coefficients are small and can be discarded with minimal visual impact [S3, unofficial]. The method relies on the simplest orthogonal wavelet basis, offering fast retrieval and straightforward implementation [S4]. It builds on the shared principles of [Value compression](6-value-compression.md) and [Wavelet and Pyramid Transforms](3856-wavelet-and-pyramid-transforms.md) [G].

## How it works
**Inputs and Outputs:**
- Input: A discrete volumetric signal $V$ of dimensions $N_x \times N_y \times N_z$, where $N_x, N_y, N_z$ are powers of 2 [G].
- Output: A set of wavelet coefficients (approximation and detail subbands) and a thresholding mask or entropy-coded bitstream [G].

**Data Structures:**
The data is decomposed into subbands. For a 3D decomposition with $L$ levels:
- One approximation subband at level $L$ (size $N_x/2^L \times N_y/2^L \times N_z/2^L$) [G].
- Seven detail subbands per level $l \in \{1, \dots, L\}$, corresponding to the combinations of high-pass filtering along x, y, and z axes (e.g., HLL, LHL, LLH, etc.) [G]. Each detail subband has size $N_x/2^l \times N_y/2^l \times N_z/2^l$ [G].

**Algorithm Steps:**

1. **Decomposition:**
   Apply the 3D Haar wavelet transform recursively [S4]. The transform is separable, applied first along the x-axis, then y, then z [S4].
   
   For a 1D signal $A^0$ of length $N$, the decomposition into averages $A^1$ and differences $D^1$ of length $N/2$ is:
   $$ a^1[i] = \frac{a^0[2i] + a^0[2i+1]}{\sqrt{2}} $$
   $$ d^1[i] = \frac{a^0[2i] - a^0[2i+1]}{\sqrt{2}} $$
   This is repeated for $L$ levels. In 3D, a voxel block of $2^L \times 2^L \times 2^L$ is processed [G]. The 7 detail coefficients correspond to the 7 combinations of high-pass (H) and low-pass (L) filters excluding LLL [G].

2. **Matrix Formulation (Alternative View):**
   The transform can be viewed as matrix multiplication [S2, unofficial]. For a vector $\tilde{x}_0$, the transformed vector $\tilde{X}_1$ is:
   $$ \tilde{X}_1 = A_1 * \tilde{x}_0 $$
   where $A_1$ is the Haar Matrix. For multi-level compression, a combined matrix $W = A_1 * A_2 * \dots * A_n$ can be used [S2, unofficial]. The inverse transform recovers the original data:
   $$ \tilde{x}_0 = W^{-1} * \tilde{X}_1 = A_n^{-1} * \dots * A_1^{-1} * \tilde{X}_1 $$
   The columns of the $A_i$ matrices are orthogonal to each other, making each matrix invertible [S2, unofficial].

3. **Thresholding (Global Oracle):**
   To achieve lossy compression, the "Global Oracle" strategy is used [S3, unofficial]. This minimizes the approximation error for a given number of retained coefficients [S3, unofficial].
   - Sort all wavelet coefficients by their absolute magnitude (magnitude $|c_i|$) [S3, unofficial].
   - Reject the $K$ smallest coefficients (set them to zero) to achieve the best approximation for a given compression ratio or error bound [S3, unofficial].
   - The error energy of the rejected coefficients is:
     $$ ||f - f'||^2 = \sum_{i=K+1}^{N} |c_i|^2 $$
     where $N$ is the total number of coefficients [S3, unofficial].

4. **Entropy Coding:**
   The remaining non-zero coefficients and their positions are entropy-coded (e.g., Huffman, Arithmetic, or Run-Length) to produce the compressed bitstream [G].

**Parameters:**
- **Number of decomposition levels ($L$):** Typically 3 levels are chosen to balance sparsity and retrieval complexity [S4]. This results in one level of average coefficients and three levels of wavelet coefficients [S4].
- **Error tolerance ($\epsilon$):** User-specified error tolerance. For lossless compression, $\epsilon = 0$ [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Boundary Conditions:** Standard Haar wavelets assume periodic or zero-padded boundaries [S3, unofficial]. Zero padding introduces discontinuities at endpoints that wavelets detect as singularities, causing severe errors [S3, unofficial]. Periodization or specific boundary elements should be used for bounded intervals [S3, unofficial].
- **Reconstruction Cost:** Reconstructing a single voxel requires retrieving coefficients from all levels [S4]. With 3 levels, this requires 22 coefficients: 1 average coefficient and 7 wavelet coefficients from each of the three detail levels [S4].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def haar_1d_forward(signal):
    """
    Performs one level of 1D Haar wavelet transform.
    Returns (averages, differences).
    """
    n = len(signal)
    if n % 2 != 0:
        raise ValueError("Signal length must be even")
    averages = []
    differences = []
    for i in range(0, n, 2):
        avg = (signal[i] + signal[i+1]) / math.sqrt(2)
        diff = (signal[i] - signal[i+1]) / math.sqrt(2)
        averages.append(avg)
        differences.append(diff)
    return averages, differences

def haar_1d_inverse(averages, differences):
    """
    Performs one level of inverse 1D Haar wavelet transform.
    Returns reconstructed signal.
    """
    n = len(averages)
    if len(differences) != n:
        raise ValueError("Averages and differences must have same length")
    signal = [0.0] * (2 * n)
    for i in range(n):
        signal[2*i] = (averages[i] + differences[i]) / math.sqrt(2)
        signal[2*i+1] = (averages[i] - differences[i]) / math.sqrt(2)
    return signal

def apply_haar_along_axis(data, axis):
    # data is a 3D list [x][y][z]
    # axis: 0=x, 1=y, 2=z
    if axis == 0:
        for y in range(len(data[0])):
            for z in range(len(data[0][0])):
                col = [data[x][y][z] for x in range(len(data))]
                avg, diff = haar_1d_forward(col)
                for i, x in enumerate(range(0, len(data), 2)):
                    data[x][y][z] = avg[i]
                    data[x+1][y][z] = diff[i]
    elif axis == 1:
        for x in range(len(data)):
            for z in range(len(data[0][0])):
                col = [data[x][y][z] for y in range(len(data[0]))]
                avg, diff = haar_1d_forward(col)
                for i, y in enumerate(range(0, len(data[0]), 2)):
                    data[x][y][z] = avg[i]
                    data[x][y+1][z] = diff[i]
    elif axis == 2:
        for x in range(len(data)):
            for y in range(len(data[0])):
                col = [data[x][y][z] for z in range(len(data[0][0]))]
                avg, diff = haar_1d_forward(col)
                for i, z in enumerate(range(0, len(data[0][0]), 2)):
                    data[x][y][z] = avg[i]
                    data[x][y][z+1] = diff[i]
    return data

def haar_3d_decompose(volume, levels):
    """
    Performs 3D Haar wavelet decomposition.
    volume: 3D list/array of shape (Nx, Ny, Nz)
    levels: number of decomposition levels
    Returns: approx subband and list of detail subbands per level
    """
    current_vol = [row[:] for row in volume]
    details = []
    for _ in range(levels):
        current_vol = apply_haar_along_axis(current_vol, 0)
        current_vol = apply_haar_along_axis(current_vol, 1)
        current_vol = apply_haar_along_axis(current_vol, 2)
        details.append(current_vol)
        # Extract approximation subband for next level (halved dimensions)
        current_vol = [[[current_vol[x][y][z] for z in range(0, len(current_vol[0][0]), 2)] 
                        for y in range(0, len(current_vol[0]), 2)] 
                       for x in range(0, len(current_vol), 2)]
    return current_vol, details

def global_oracle_threshold(coefficients, max_rejected_count):
    """
    Rejects the smallest coefficients to achieve a target sparsity.
    coefficients: list of (index, value) tuples
    max_rejected_count: number of smallest coefficients to set to 0
    Returns: list of (index, value) with rejected coefficients set to 0
    """
    coeffs_copy = list(coefficients)
    sorted_indices = sorted(range(len(coeffs_copy)), key=lambda i: abs(coeffs_copy[i][1]))
    for i in range(max_rejected_count):
        if i < len(sorted_indices):
            idx = sorted_indices[i]
            coeffs_copy[idx] = (coeffs_copy[idx][0], 0.0)
    return coeffs_copy
```

## Subtopics

### [3D Non-standard Haar Wavelet Decomposition with Integer Packing](6693-3d-non-standard-haar-wavelet-decomposition-with-integer-pack.md)
Performs 3D Haar decomposition using unsigned 32-bit integers to store coefficients, replacing floating-point arithmetic to leverage faster integer operations without loss of precision. It differs from standard float-based wavelet compression by utilizing the unused bits of a 32-bit integer word to handle intermediate overflows and underflows, allowing for a fixed-point hierarchy that occupies the same memory footprint as the original volume.

### [Local Oracle](11776-local-oracle.md)
Controls approximation error locally in specific regions of interest (ROI) using a spatial weighting function. It operates by projecting a spatial weighting function into wavelet space to accentuate or suppress individual coefficients based on their spatial support. Unlike global thresholding which applies a uniform cutoff, the Local Oracle allows for variable precision across the dataset, prioritizing fidelity in defined areas. It builds on [Wavelet Compression (Haar Basis)](5779-wavelet-compression-haar-basis.md) by adding a spatially adaptive filtering stage.

## Operating characteristics
- **Time Complexity:** The forward and inverse transforms operate in linear time relative to the number of voxels due to the separable, fast structure of the Haar basis [G]. Sorting coefficients for the global oracle takes $O(N \log N)$ [S3, unofficial].
- **Memory Complexity:** The compressed size depends on the sparsity [S4]. In the worst case (no thresholding), it requires the same memory as the original data [G]. With thresholding, it stores only non-zero coefficients and their indices [S4].
- **Measured Performance:** Using 3 decomposition levels provides a good trade-off between sparsity and retrieval complexity [S4]. Reconstruction of a single voxel requires accessing 22 coefficients (1 average + 7 from each of 3 detail levels) [S4].
- **Strengths:** Simplicity, fast retrieval, and good compression results for smooth volumetric data [S4]. The orthogonal nature allows for a simple global oracle that minimizes $L^2$ error [S3, unofficial].
- **Limitations:** The Haar basis has poor frequency localization compared to smoother wavelets, leading to blocky artifacts in reconstructed data [S3, unofficial].
- **When to use:** When fast random access and simple implementation are prioritized [S4]. Suitable for real-time rendering of multiresolution data [S1, unofficial].

## Background
Wavelet compression using the Haar basis was discussed as an application of multiresolution decomposition to computer graphics based on work by Stollnitz [S1, unofficial]. The Haar wavelet is the simplest orthogonal wavelet, chosen for its simplicity and fast retrieval properties [S4]. It has been used for volumetric medical images visualization on mobile devices [S2, unofficial]. It is also employed for fast random access to wavelet compressed volumetric data using hashing [S4]. The method is a specific instance of the "Global Oracle" for orthogonal wavelet bases, which minimizes approximation error by rejecting the smallest coefficients [S3, unofficial].

## Sources
[S1] Direct rendering of multiresolution decomposed volume data., https://doi.org/10.82465/4870, fetched 2026-10-26 (unofficial)
[S2] Volumetric Medical Images Visualization on Mobile Devices, http://hdl.handle.net/2099.1/11308, fetched 2026-10-26 (unofficial)
[S3] Multiresolution representation and compression of surfaces and volumes, https://doi.org/10.3929/ethz-a-004086690, fetched 2026-10-26 (unofficial)
[S4] Fast Random Access to Wavelet Compressed Volumetric Data Using Hashing, https://doi.org/10.7146/brics.v8i34.21694, fetched 2026-10-26

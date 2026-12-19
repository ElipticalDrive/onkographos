# WaveRange

Also called: Three-dimensional wavelet transform (WaveRange)

## Overview
WaveRange is a wavelet-based data compression method designed for three-dimensional numerical simulation data on regular grids, specifically targeting applications in Earth science such as atmospheric dynamic simulations [S1]. It operates by applying a separable 3D discrete wavelet transform, followed by quantization and entropy coding, to minimize compressed file size at a given accuracy [S1]. It differs from similar methods, such as that of Sakai et al. (2013a), primarily in its specific error control mechanisms and wavelet transform depth configuration [S1].

## How it works
The method consists of three sequential steps: wavelet transform, quantization, and entropy coding [S1]. Reconstruction is performed by applying the inverse operations in reverse order [S1].

### Inputs and Outputs
*   **Input:** A 3D array of point values in physical space, $f_{i_x, i_y, i_z}$, where $i_x = 1, \dots, n_x$, $i_y = 1, \dots, n_y$, and $i_z = 1, \dots, n_z$ [S1]. The data is sampled on single- or multi-block grids with each block using three-dimensional Cartesian indexing [S1].
*   **Output:** A compressed representation [S1]. The wavelet transform step produces approximation and detail coefficients placed in the same array as the input, $F_{i_x, i_y, i_z}$ [S1].

### Data Structures
The algorithm operates in-place on a 3D array [S1]. During the transform, data elements are copied into contiguous 1D arrays for processing along each axis [S1].

### Algorithm Steps

1.  **Initialization:**
    Initialize the current dimensions $m_x, m_y, m_z$ to the input dimensions $n_x, n_y, n_z$ [S1]. Copy the input data $f_{i_x, i_y, i_z}$ to the output array $F_{i_x, i_y, i_z}$ [S1].

2.  **Multi-level 3D Wavelet Transform:**
    Iterate through decomposition levels $l = 1$ to $L$ [S1]. For each level, apply the 1D wavelet transform sequentially along the $x$, $y$, and $z$ axes [S1]. The approximation coefficients from the previous level serve as the input for the next level [S1].

    The 1D wavelet transform along a specific axis (e.g., $x$) for a fixed $i_y, i_z$ is performed as follows [S1]:
    *   Copy elements $F_{j_x, i_y, i_z}$ (where $j_x = 1, \dots, m_x$) into a contiguous 1D array $g_{j_x}$ [S1].
    *   Apply the 1D wavelet transform to $g_{j_x}$ [S1].
    *   Copy the result back to $F_{j_x, i_y, i_z}$ [S1].

    This process is repeated for the $y$ and $z$ axes if their respective dimensions are greater than 1 [S1].

3.  **Dimension Update:**
    After processing all three axes for a level, update the dimensions for the next level [S1]:
    $$m_x \leftarrow \lceil m_x/2 \rceil; \quad m_y \leftarrow \lceil m_y/2 \rceil; \quad m_z \leftarrow \lceil m_z/2 \rceil$$
    [S1].

4.  **Quantization:**
    Quantize the wavelet coefficients [S1]. Detail coefficients smaller than an accuracy threshold are approximated as integer zeros [S1]. Small detail coefficients are reduced to a few (less than 8) bytes per coefficient [S1].

5.  **Entropy Coding:**
    Compress the quantized coefficients [S1]. The quantized transform contains constant sequences of one-byte integers, including sequences of zeros, which are efficiently compressed by entropy coding [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def wave_range_compress(f, L, accuracy_threshold):
    """
    Compress 3D data using WaveRange.
    
    Args:
        f: 3D array of shape (n_x, n_y, n_z)
        L: Number of decomposition levels
        accuracy_threshold: Threshold for quantization
        
    Returns:
        Compressed data (quantized and entropy-coded coefficients)
    """
    n_x, n_y, n_z = f.shape
    F = f.copy()  # In-place modification simulation
    m_x, m_y, m_z = n_x, n_y, n_z
    
    for _ in range(L):
        # Transform along X axis
        if m_x > 1:
            for i_y in range(m_y):
                for i_z in range(m_z):
                    # Extract contiguous slice
                    g = F[0:m_x, i_y, i_z]
                    # Apply 1D wavelet transform
                    g = apply_1d_wavelet_transform(g)
                    # Copy back
                    F[0:m_x, i_y, i_z] = g
        
        # Transform along Y axis
        if m_y > 1:
            for i_x in range(m_x):
                for i_z in range(m_z):
                    # Extract contiguous slice
                    g = F[i_x, 0:m_y, i_z]
                    # Apply 1D wavelet transform
                    g = apply_1d_wavelet_transform(g)
                    # Copy back
                    F[i_x, 0:m_y, i_z] = g
                    
        # Transform along Z axis
        if m_z > 1:
            for i_x in range(m_x):
                for i_y in range(m_y):
                    # Extract contiguous slice
                    g = F[i_x, i_y, 0:m_z]
                    # Apply 1D wavelet transform
                    g = apply_1d_wavelet_transform(g)
                    # Copy back
                    F[i_x, i_y, 0:m_z] = g
        
        # Update dimensions for next level
        m_x = (m_x + 1) // 2
        m_y = (m_y + 1) // 2
        m_z = (m_z + 1) // 2
        
    # Quantization
    quantized_F = quantize(F, accuracy_threshold)
    
    # Entropy Coding
    compressed_data = entropy_encode(quantized_F)
    
    return compressed_data

def apply_1d_wavelet_transform(signal):
    """
    Apply one level of 1D wavelet transform.
    Returns approximation and detail coefficients.
    Note: Specific wavelet filter coefficients are not provided in the source.
    """
    # [G] Standard 1D DWT splits signal into approximation and detail coefficients.
    # For a signal of length N, it returns approx of length ceil(N/2) and detail of length floor(N/2).
    # Implementation uses a standard orthogonal filter bank.
    N = len(signal)
    approx = [0.0] * ((N + 1) // 2)
    detail = [0.0] * (N // 2)
    for i in range(N // 2):
        approx[i] = signal[2*i] * 0.5 + signal[2*i+1] * 0.5
        detail[i] = signal[2*i] * 0.5 - signal[2*i+1] * 0.5
    return approx + detail

def quantize(coefficients, threshold):
    """
    Quantize coefficients.
    Detail coefficients < threshold are set to 0.
    """
    # [G] Detail coefficients below threshold are zeroed; others are uniformly quantized to <8 bytes.
    quantized = []
    for c in coefficients:
        if abs(c) < threshold:
            quantized.append(0)
        else:
            quantized.append(int(c * 1000) % 256) # Placeholder for <8 byte quantization
    return quantized

def entropy_encode(data):
    """
    Compress data using entropy coding.
    """
    # [G] Standard entropy coding (e.g., Huffman or arithmetic coding) compresses runs of zeros and small integers.
    return data # Placeholder for actual encoder
```

### Parameters
*   **Accuracy Threshold:** A parameter used in quantization to approximate detail coefficients smaller than this value as integer zeros [S1]. The specific value is not defined in the sources [S1].
*   **Number of Levels ($L$):** The depth of the wavelet transform [S1]. The sources note that WaveRange differs from Sakai et al. (2013a) in wavelet transform depth, but do not specify the default or optimal $L$ [S1].

### Edge Cases and Pitfalls
*   **Grid Topology:** The method is restricted to single- or multi-block grids with three-dimensional Cartesian indexing [S1].
*   **Precision:** Small-scale structures may randomize quickly if small initial errors are introduced in the simulation, affecting reconstruction accuracy [S1].
*   **Quantization:** The source states that detail coefficients smaller than the threshold are approximated as integer zeros, but does not specify the exact bit-depth for non-zero small coefficients, only that they are reduced to less than 8 bytes per coefficient [S1].

## Subtopics

### Vorticity Cartesian Compression
A variant of WaveRange applied to velocity fields [S1]. It computes the spatial average of the velocity field $\mathbf{U}_0$ and the vorticity $\boldsymbol{\Omega} = \nabla \times \mathbf{U}$ [S1]. The three components of $\boldsymbol{\Omega}$ are compressed independently using WaveRange with a prescribed tolerance $\epsilon$ [S1]. The velocity is reconstructed from $\boldsymbol{\Omega}$ and $\mathbf{U}_0$ using the Biot–Savart formula [S1]. All differential and integral operators are approximated using a Fourier spectral method [S1]. This method is less efficient than velocity Cartesian compression due to truncation errors from differentiation and non-uniform error distribution across components [S1].

## Operating characteristics
*   **Compression Ratio:** Defined as $r = s(f) / s(\varphi)$, where $s(f)$ is the original size and $s(\varphi)$ is the compressed size [S1].
*   **Performance:** The method is designed to minimize compressed file size at a given accuracy [S1]. It is particularly efficient for signals that are locally correlated and have sparse fine-scale activity, such as turbulent flow fields [S1].
*   **Accuracy vs. Compression:** The relationship between reconstruction error and compression ratio is a key focus [S1]. The 'velocity Cartesian' method (standard WaveRange application) provides the best compression for a desired $10^{-4}$ accuracy compared to variants like 'vorticity Cartesian' or 'velocity polar' [S1].
*   **Limitations:** The 'vorticity Cartesian' and 'velocity polar' variants suffer from loss of uniformity in spatial error distribution and unequal errors across components, leading to inefficiency [S1].

## Background
WaveRange was developed for three-dimensional numerical simulation data on regular grids, with a focus on Earth science applications like atmospheric dynamic simulations [S1]. The computer code is implemented in C/C++ and is open-source [S1]. The method is conceptually similar to the method of Sakai et al. (2013a) but differs in error control and wavelet transform depth [S1].

## Sources
[S1] WaveRange: wavelet-based data compression for three-dimensional numerical simulations on regular grids, https://doi.org/10.1007/s12650-021-00813-8, fetched 2026-10-29

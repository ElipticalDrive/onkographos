# 3D FFT Shift

Also called: Zero-Frequency Centering

## Overview
The 3D FFT Shift method repositions the zero-frequency component of a 3D Fourier volume or spatial spectrum to the geometric center of the data array by swapping spatial octants [S1, S2, unofficial]. This operation aligns the spectrum with standard Cartesian conventions where low frequencies are central and high frequencies are at the periphery [S1, unofficial]. It is implemented as a permutation of existing data elements, requiring no arithmetic operations, and serves as a post-processing step for 3D Fast Fourier Transforms (FFTs) [S2, unofficial].

## How it works
### Inputs and Outputs
*   **Input**: A 3D array of size $N \times N \times N$ (cubic) or $N_X \times N_Y \times N_Z$ (rectangular) [S1, S2, unofficial]. The data type is either `float` (for real-valued spectra) or `cufftComplex` (interleaved real/imaginary pairs for complex volumes) [S1, S2, unofficial].
*   **Output**: The same array, modified in-place on the GPU or via a temporary buffer on the CPU, such that the element at index $(0,0,0)$ is moved to $(N/2, N/2, N/2)$ [S2, unofficial].

### Data Structures
The data is stored in a 1D linear array representing a 3D volume in row-major order [S2, unofficial].
*   **Indexing Formula**: For a coordinate $(x, y, z)$, the linear index is:
    $$ \text{index} = z \cdot sSlice + y \cdot sLine + x $$
    where:
    *   $sLine = N$ (stride in y)
    *   $sSlice = N^2$ (stride in z)
    *   For cubic volumes $N \times N \times N$: $sLine = N$, $sSlice = N^2$ [S2, unofficial].

### Algorithm Steps
The shift is performed by swapping data between corresponding octants [S2, unofficial]. The 3D space is divided into 8 octants by the planes $x=N/2$, $y=N/2$, and $z=N/2$ [S2, unofficial]. The algorithm swaps the octant containing the origin $(0,0,0)$ with the opposite octant, and similarly for the other pairs [S2, unofficial].

**Stride Constants and Offsets**:
Define the following constants for a cubic volume of size $N$:
$$ sVolume = N^3 $$
$$ sSlice = N^2 $$
$$ sLine = N $$

The offsets to jump between corresponding elements in opposite octants are calculated as [S2, unofficial]:
$$ sEq1 = \frac{sVolume + sSlice + sLine}{2} $$
$$ sEq2 = \frac{sVolume + sSlice - sLine}{2} $$
$$ sEq3 = \frac{sVolume - sSlice + sLine}{2} $$
$$ sEq4 = \frac{sVolume - sSlice - sLine}{2} $$

**Octant Pairing Logic**:
The algorithm iterates through the first octant (indices where $x < N/2, y < N/2, z < N/2$) and swaps elements with their counterparts in the opposite octants [S2, unofficial].
1.  **Pair 1 (Origin <-> Opposite Corner)**:
    *   Iterate $i$ from $0$ to $N/2 - 1$, $j$ from $0$ to $N/2 - 1$, $k$ from $0$ to $N/2 - 1$ [S2, unofficial].
    *   Index in Octant 1 (Origin): $idx_1 = i + N \cdot (j + N \cdot k)$ [S2, unofficial].
    *   Index in Octant 8 (Opposite): $idx_2 = (N/2 + i) + N \cdot ((N/2 + j) + N \cdot (N/2 + k))$ [S2, unofficial].
    *   Swap `data[idx1]` and `data[idx2]` [S2, unofficial].
2.  **Pair 2 (X-flip <-> Y-flip)**:
    *   Index in Octant 2 (X high): $idx_1 = (N/2 + i) + N \cdot (j + N \cdot k)$ [S2, unofficial].
    *   Index in Octant 7 (Y high): $idx_2 = i + N \cdot ((N/2 + j) + N \cdot k)$ [S2, unofficial].
    *   Swap `data[idx1]` and `data[idx2]` [S2, unofficial].
3.  **Pair 3 (Y-flip <-> X-flip Z-high)**:
    *   Index in Octant 3 (Y high): $idx_1 = i + N \cdot ((N/2 + j) + N \cdot k)$ [S2, unofficial].
    *   Index in Octant 6 (Z high): $idx_2 = (N/2 + i) + N \cdot (j + N \cdot (N/2 + k))$ [S2, unofficial].
    *   Swap `data[idx1]` and `data[idx2]` [S2, unofficial].
4.  **Pair 4 (Z-high <-> X-high Y-high)**:
    *   Index in Octant 4 (Z high): $idx_1 = i + N \cdot (j + N \cdot (N/2 + k))$ [S2, unofficial].
    *   Index in Octant 5 (X high Y high): $idx_2 = (N/2 + i) + N \cdot ((N/2 + j) + N \cdot k)$ [S2, unofficial].
    *   Swap `data[idx1]` and `data[idx2]` [S2, unofficial].

### GPU Implementation Details
The GPU implementation processes one $z$-slice at a time to optimize memory coalescing and thread mapping [S2, unofficial].

**Kernel Launch Configuration**:
*   **Block Size**: If $N > 32$, use `dim3(32, 32, 1)` [S2, unofficial]. Otherwise, use `dim3(N, N, 1)` [S2, unofficial].
*   **Grid Size**: `dim3(N / blockSize.x, N / blockSize.y, 1)` [S2, unofficial].
*   **Loop**: Launch the kernel for each $zIndex$ from $0$ to $N-1$ [S2, unofficial].

**Kernel Logic**:
For a thread at $(xIndex, yIndex, zIndex)$ within a specific slice kernel launch:
1.  Calculate linear index: `index = (zIndex * sSlice) + (yIndex * sLine) + xIndex` [S2, unofficial].
2.  If $zIndex < N/2$:
    *   If $xIndex < N/2$ and $yIndex < N/2$: Swap `data[index]` with `data[index + sEq1]` [S2, unofficial].
    *   If $xIndex \ge N/2$ and $yIndex < N/2$: Swap `data[index]` with `data[index + sEq2]` [S2, unofficial].
    *   If $xIndex < N/2$ and $yIndex \ge N/2$: Swap `data[index]` with `data[index + sEq3]` [S2, unofficial].
    *   If $xIndex \ge N/2$ and $yIndex \ge N/2$: Swap `data[index]` with `data[index + sEq4]` [S2, unofficial].
3.  If $zIndex \ge N/2$, the thread does nothing (the swap was handled when processing the corresponding $zIndex < N/2$ slice) [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def fft_shift_3d(data, N):
    """
    Performs an in-place 3D FFT shift on a 1D array representing an N x N x N volume.
    data: list or array of size N^3
    N: integer dimension size (assumed even)
    """
    half_N = N // 2
    sLine = N
    sSlice = N * N
    
    # Iterate over the first octant (Low-Low-Low)
    for k in range(half_N):
        for j in range(half_N):
            for i in range(half_N):
                # Pair 1: Low-Low-Low <-> High-High-High
                idx1 = i + N * (j + N * k)
                idx2 = (half_N + i) + N * ((half_N + j) + N * (half_N + k))
                data[idx1], data[idx2] = data[idx2], data[idx1]
                
                # Pair 2: High-Low-Low <-> Low-High-Low
                idx1 = (half_N + i) + N * (j + N * k)
                idx2 = i + N * ((half_N + j) + N * k)
                data[idx1], data[idx2] = data[idx2], data[idx1]
                
                # Pair 3: Low-High-Low <-> High-Low-High
                idx1 = i + N * ((half_N + j) + N * k)
                idx2 = (half_N + i) + N * (j + N * (half_N + k))
                data[idx1], data[idx2] = data[idx2], data[idx1]
                
                # Pair 4: Low-Low-High <-> High-High-Low
                idx1 = i + N * (j + N * (half_N + k))
                idx2 = (half_N + i) + N * ((half_N + j) + N * k)
                data[idx1], data[idx2] = data[idx2], data[idx1]
```

### Parameters
*   **N**: The dimension size of the cubic volume. Must be even for perfect centering. If odd, the center is at $(N-1)/2$ and the shift logic requires adjustment [G].
*   **mUniDim**: A uniform dimension size parameter used in the `Repack_3D` helper function to manage memory layout transitions between 3D and 1D structures [S1, unofficial].

### Edge Cases and Pitfalls
*   **Odd Dimensions**: The sources assume cubic volumes with even dimensions $N$ [S1, unofficial]. If $N$ is odd, the "center" is ambiguous, and the offsets $sEq1-4$ will not perfectly align octants [S1, unofficial]. [G] For odd $N$, the shift is typically defined such that the zero frequency is at $\lfloor N/2 \rfloor$, and the swap logic must account for the extra element in the "low" or "high" side.
*   **In-Place Safety**: The algorithm must ensure that each pair is swapped exactly once [G]. The GPU implementation achieves this by only processing $zIndex < N/2$ [S2, unofficial]. The CPU implementation must use a similar guard (e.g., `if idx < idx_swap`) or iterate only the first octant to prevent double-swapping which restores the original order [G].
*   **Memory Layout**: The algorithm assumes row-major ordering ($x$ fastest, $z$ slowest) [S2, unofficial]. Column-major or other layouts will require recalculating the stride constants and offsets [G].

## Subtopics

### [2D FFT Shift](20584-2d-fft-shift.md)
The 2D analog of this method, swapping quadrants instead of octants. Choose this for 2D spectral data.

### [Centered DFT](6328-centered-dft.md)
The broader category of methods that center the zero frequency. 3D FFT Shift is the specific permutation step used after computing the DFT.

## Operating characteristics
*   **Time Complexity**: $O(N^3)$, as every element in the volume is visited and potentially swapped [G]. The constant factor is small (simple memory access and swap) [G].
*   **Memory Complexity**: $O(1)$ auxiliary space if implemented in-place [G]. The shift itself requires no extra memory beyond the input array, though host and device arrays of size $N^3$ are allocated for data transfer [S2, unofficial].
*   **Performance**: The GPU implementation processes one $z$-slice per kernel launch, resulting in $N$ kernel launches for an $N \times N \times N$ volume [S2, unofficial]. This can introduce kernel launch overhead for small $N$ [G]. Block size $32 \times 32$ is used for $N > 32$ [S2, unofficial].
*   **Strengths**: Simple, deterministic, no arithmetic operations, preserves data precision exactly [G].
*   **Limitations**: Requires the volume to be cubic or requires different offsets for rectangular volumes [G]. Not suitable for streaming data as it requires the entire volume to be present [G].

## Background
The 3D FFT Shift is a standard post-processing step in Fourier Volume Rendering (FVR) and 3D signal processing [S2, unofficial]. It was implemented in the `cuFVR` project by Marwan Abdellah to prepare 3D Fourier volumes for visualization and further frequency-domain filtering [S1, unofficial]. The specific GPU kernel implementation (`cufftShift_3D_slice_kernel`) was detailed in benchmarking studies for CUDA-based FVR, optimizing memory access patterns by processing slices independently [S2, unofficial].

## Sources
[S1] marwan-abdellah/cuFVR, https://github.com/marwan-abdellah/cuFVR, fetched 2026-10-26 (unofficial)
[S2] marwan-abdellah/FVR_Benchmarks, https://github.com/marwan-abdellah/FVR_Benchmarks, fetched 2026-10-26 (unofficial)

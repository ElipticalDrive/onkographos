# 2D Resampling Filter (Complex)

Also called: ResampleSlice

## Overview
A GPU kernel performing 2D convolution of a complex-valued image with a real-valued filter kernel [S1, unofficial]. It serves as a specific implementation of spatial resampling for complex data, distinct from general grid resampling by explicitly handling real and imaginary components separately through identical weighting [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: `cufftComplex* input` representing an $N \times N$ complex image [S1, unofficial].
- Output: `cufftComplex* output` representing an $N \times N$ complex image [S1, unofficial].
- Filter: `float* kernel` representing a real-valued $N_{filter} \times N_{filter}$ kernel [S1, unofficial].

**Data Structures:**
- `cufftComplex`: A structure containing two floats, typically `x` (real) and `y` (imaginary) [S1, unofficial].
- Indexing: Linear indices are calculated from 2D coordinates $(x, y)$ as $index = (y \times N) + x$ [S1, unofficial]. Neighbor indices for the input image are $i_{Neighbour} + N \times j_{Neighbour}$ [S1, unofficial]. Kernel indices are $i_{Fil} + N_{filter} \times j_{Fil}$ [S1, unofficial].

**Parameters:**
- Filter size: $N_{Xfilter} = 5$, $N_{Yfilter} = 5$ [S1, unofficial].
- Filter initialization: All elements initialized to `1.0f` [S1, unofficial].

**Algorithm Steps:**
1. Initialize `finalPixelValue.x = 0` and `finalPixelValue.y = 0` [S1, unofficial].
2. Loop `iFil` from $0$ to $N_{filter}-1$ [S1, unofficial].
3. Loop `jFil` from $0$ to $N_{filter}-1$ [S1, unofficial].
4. Calculate neighbor indices:
   $$i_{Neighbour} = xIndex - \frac{N_{filter} - 1}{2} + i_{Fil}$$
   $$j_{Neighbour} = yIndex - \frac{N_{filter} - 1}{2} + j_{Fil}$$
   [S1, unofficial]
5. Calculate linear indices:
   $$imgIdx = i_{Neighbour} + N \times j_{Neighbour}$$
   $$filIdx = i_{Fil} + N_{filter} \times j_{Fil}$$
   [S1, unofficial]
6. Check boundary conditions: If $0 \le i_{Neighbour} < N$ and $0 \le j_{Neighbour} < N$ [S1, unofficial]:
   - Accumulate real part: `finalPixelValue.x += input[imgIdx].x * kernel[filIdx]` [S1, unofficial].
   - Accumulate imaginary part: `finalPixelValue.y += input[imgIdx].y * kernel[filIdx]` [S1, unofficial].
7. After inner loops, write `output[index] = finalPixelValue` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def resample_slice_complex(input_image, output_image, kernel, N, N_filter):
    # input_image: list of (real, imag) tuples, size N*N
    # output_image: list of (real, imag) tuples, size N*N
    # kernel: list of floats, size N_filter*N_filter
    # N: image dimension
    # N_filter: filter dimension (assumed square)
    
    center = (N_filter - 1) / 2
    
    for yIndex in range(N):
        for xIndex in range(N):
            final_real = 0.0
            final_imag = 0.0
            
            for i_fil in range(N_filter):
                for j_fil in range(N_filter):
                    i_neighbour = xIndex - center + i_fil
                    j_neighbour = yIndex - center + j_fil
                    
                    # Boundary check
                    if 0 <= i_neighbour < N and 0 <= j_neighbour < N:
                        img_idx = i_neighbour + N * j_neighbour
                        fil_idx = i_fil + N_filter * j_fil
                        
                        final_real += input_image[img_idx][0] * kernel[fil_idx]
                        final_imag += input_image[img_idx][1] * kernel[fil_idx]
            
            output_image[yIndex * N + xIndex] = (final_real, final_imag)
```

**Edge Cases and Pitfalls:**
- Boundary conditions are handled by checking neighbor indices against $[0, N)$ [S1, unofficial].
- Pixels outside bounds are ignored, effectively applying zero-padding [S1, unofficial].

## Subtopics

### 2D Convolution Filter (CPU)
Applies a 5x5 kernel to a 2D complex input image on CPU using direct spatial convolution [S1, unofficial]. It differs from the GPU variant by running on the host processor and using `fftwf_complex` structures [S1, unofficial]. It is chosen when GPU resources are unavailable or for debugging [G]. The algorithm iterates over each pixel, initializes a final value to 0, iterates over kernel indices, computes neighbor indices, checks boundaries, and accumulates weighted sums for real and imaginary parts separately [S1, unofficial]. Boundary conditions skip out-of-bounds pixels, applying zero-padding [S1, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
- Time Complexity: $O(N^2 \times N_{filter}^2)$ for an $N \times N$ image with an $N_{filter} \times N_{filter}$ kernel [S1, unofficial].
- Memory Complexity: $O(N^2)$ for input and output images, plus $O(N_{filter}^2)$ for the kernel [S1, unofficial].

**Measured Performance:**
- Not given in the sources.

**Strengths and Limitations:**
- Strengths: Explicit handling of complex data types; simple zero-padding boundary handling [S1, unofficial].
- Limitations: Implicit zero-padding may introduce artifacts at boundaries; fixed filter size in source example [S1, unofficial].

**When to Use:**
- Use when processing complex-valued 2D data (e.g., frequency domain representations) on a GPU [S1, unofficial].

## Background
Originated in the FVR_Benchmarks repository by Marwan Abdellah [S1, unofficial]. It is part of a suite of benchmarks for volume rendering and related graphics computations [S1, unofficial].

## Sources
[S1] marwan-abdellah/FVR_Benchmarks, https://github.com/marwan-abdellah/FVR_Benchmarks, fetched 2026-10-26 (unofficial)

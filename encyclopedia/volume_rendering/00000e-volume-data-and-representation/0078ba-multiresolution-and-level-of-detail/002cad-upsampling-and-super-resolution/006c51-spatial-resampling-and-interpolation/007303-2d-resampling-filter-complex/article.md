# 2D Resampling Filter (Complex)

Also called: ResampleSlice

## Overview
A GPU kernel that performs 2D convolution of a complex-valued image using a real-valued filter kernel [S1, unofficial]. It handles spatial resampling by accumulating real and imaginary components separately, preventing cross-mixing that would occur with a complex filter [S1, unofficial]. It builds on [Spatial Resampling and Interpolation](21073-spatial-resampling-and-interpolation.md) and differs from [Cubic Upsampling via Tiling](2342-cubic-upsampling-via-tiling.md), [3D Image Resize and Crop](2703-3d-image-resize-and-crop.md), and [General Grid Resample](22209-general-grid-resample.md) by operating directly on complex-valued 2D grids with a real-valued convolution kernel [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   Input: `input` array of `cufftComplex` structures, size $N \times N$ [S1, unofficial].
*   Output: `output` array of `cufftComplex` structures, size $N \times N$ [S1, unofficial].
*   Filter: `kernel` array of `float`, size $N_{filter} \times N_{filter}$ [S1, unofficial].

**Data Structures:**
*   `cufftComplex`: A structure containing two `float` fields: `.x` (real part) and `.y` (imaginary part) [S1, unofficial].
*   Indexing: Linear index for a 2D coordinate $(xIndex, yIndex)$ in an $N \times N$ grid is `index = (yIndex * N) + xIndex` [S1, unofficial].

**Parameters:**
*   Filter size: $N_{filter} = 5$ for both dimensions ($N_{Xfilter} = 5$, $N_{Yfilter} = 5$) [S1, unofficial].
*   Filter initialization: All kernel elements initialized to `1.0f` [S1, unofficial].

**Steps:**
1. For each output pixel at coordinates $(xIndex, yIndex)$:
2. Initialize `finalPixelValue.x = 0.0f` and `finalPixelValue.y = 0.0f` [S1, unofficial].
3. Loop `iFil` from $0$ to $N_{filter}-1$:
4.   Loop `jFil` from $0$ to $N_{filter}-1$:
5.     Calculate neighbor indices:
        $$i_{Neighbour} = xIndex - \frac{N_{filter} - 1}{2} + iFil$$
        $$j_{Neighbour} = yIndex - \frac{N_{filter} - 1}{2} + jFil$$ [S1, unofficial]
6.     Calculate linear indices:
        $$imgIdx = i_{Neighbour} + N \times j_{Neighbour}$$
        $$filIdx = iFil + N_{filter} \times jFil$$ [S1, unofficial]
7.     If $0 \le i_{Neighbour} < N$ and $0 \le j_{Neighbour} < N$:
        $$finalPixelValue.x \ += input[imgIdx].x \times kernel[filIdx]$$
        $$finalPixelValue.y \ += input[imgIdx].y \times kernel[filIdx]$$ [S1, unofficial]
8.   End inner loops.
9. Write `output[index] = finalPixelValue` [S1, unofficial].

**Pitfalls:**
*   Boundary conditions are handled by checking neighbor indices against $[0, N)$ [S1, unofficial]. Pixels outside bounds are ignored, implicitly applying zero-padding [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def resample_slice_complex(input_data, output_data, kernel, N, N_filter):
    """
    Performs 2D convolution of a complex image with a real-valued filter.
    
    Args:
        input_data: List of tuples (real, imag) representing cufftComplex array of size N*N.
        output_data: List of tuples (real, imag) to store results, size N*N.
        kernel: List of floats representing the real-valued filter kernel of size N_filter*N_filter.
        N: Width and height of the input/output image.
        N_filter: Width and height of the filter kernel.
    """
    center = (N_filter - 1) // 2
    
    for yIndex in range(N):
        for xIndex in range(N):
            finalPixelValue_x = 0.0
            finalPixelValue_y = 0.0
            
            for iFil in range(N_filter):
                for jFil in range(N_filter):
                    iNeighbour = xIndex - center + iFil
                    jNeighbour = yIndex - center + jFil
                    
                    if 0 <= iNeighbour < N and 0 <= jNeighbour < N:
                        imgIdx = iNeighbour + N * jNeighbour
                        filIdx = iFil + N_filter * jFil
                        
                        finalPixelValue_x += input_data[imgIdx][0] * kernel[filIdx]
                        finalPixelValue_y += input_data[imgIdx][1] * kernel[filIdx]
            
            index = yIndex * N + xIndex
            output_data[index] = (finalPixelValue_x, finalPixelValue_y)
```

## Subtopics

### 2D Convolution Filter (CPU)
Applies a 5x5 kernel to a 2D complex input image on CPU using direct spatial convolution [S1, unofficial]. It uses `fftwf_complex` (a struct with two floats) for input/output and a `float` array for the kernel [S1, unofficial]. Boundary conditions are handled by checking if neighbor indices are within $[0, NX)$ and $[0, NY)$, skipping out-of-bounds pixels which effectively applies zero-padding [S1, unofficial]. The accumulation is performed separately for real and imaginary parts: `finalPixelValue[0] += inputImage[imgIdx][0] * kernel[filIdx]` and `finalPixelValue[1] += inputImage[imgIdx][1] * kernel[filIdx]` [S1, unofficial].

## Operating characteristics
Time complexity: Not given in the sources [S1, unofficial].
Memory complexity: Not given in the sources [S1, unofficial].
Performance metrics: Not given in the sources [S1, unofficial].
Strengths and limitations: Not given in the sources [S1, unofficial].
Usage guidelines: Not given in the sources [S1, unofficial].

## Background
Not given in the sources [S1, unofficial].

## Sources
[S1] marwan-abdellah/FVR_Benchmarks, https://github.com/marwan-abdellah/FVR_Benchmarks, fetched 2026-10-26 (unofficial)

# GPU-based 2D FFT

Also called: 2D FFT on GPU, Fast Fourier Transform on GPU, Frequency Domain Volume Rendering Transform, GPU FFT, GPU-based Fast Fourier Transform (FFT)

## Overview
A GPU-based 2D Fast Fourier Transform (FFT) is a hardware-accelerated method for computing the discrete Fourier transform of a 2D array by exploiting the separability of the transform and the parallel processing capabilities of graphics hardware [S1, unofficial][S2, unofficial]. It solves the computational bottleneck of transforming 2D projection slices (extracted from a 3D frequency volume) back into the spatial domain for final image rendering [S2, unofficial]. Unlike CPU-based implementations, this method maps the iterative butterfly operations directly to fragment shaders using ping-pong buffer swapping and lookup textures [S1, unofficial][S2, unofficial].

## How it works
The method computes the 2D FFT by decomposing the operation into two identical 1D passes: one for rows and one for columns [S2, unofficial]. Each 1D pass consists of a scrambling step followed by $\log_2 N$ butterfly passes, where $N$ is the dimension size (number of rows or columns) [S2, unofficial].

### Inputs and Outputs
*   **Input:** A 2D texture containing complex data (real and imaginary components) representing the frequency domain slice [S2, unofficial].
*   **Output:** A 2D texture containing the transformed complex data in the spatial domain [S2, unofficial].
*   **Buffers:** Two render targets (framebuffers/textures) of size $N \times N$ are used for ping-pong buffering during the butterfly passes [S2, unofficial].

### Data Structures
1.  **Ping-Pong Buffers:** Two $N \times N$ textures (or framebuffers) used to store intermediate results [S1, unofficial][S2, unofficial]. One acts as the source texture, the other as the rendering target [S1, unofficial][S2, unofficial]. They swap roles after each butterfly pass [S1, unofficial][S2, unofficial].
2.  **Scramble Lookup Texture:** A pre-computed 1D texture (or uniform array) storing the bit-reversal permutation indices [S1, unofficial][S2, unofficial]. It maps an input index $x$ to its bit-reversed counterpart $y$ [S2, unofficial].
3.  **Butterfly Lookup Texture:** A pre-computed 1D texture storing the addresses of the two contributing samples ($a$ and $b$) and the principal $N$-th root of unity ($w$) for each butterfly stage [S1, unofficial][S2, unofficial].

### Algorithm Steps
1.  **Row Transformation:**
    *   **Scramble Pass:** Reorder the input data by swapping samples at position $x$ with samples at position $y$, where $y$ is the bit-reversal of $x$ [S2, unofficial]. This is implemented by binding the input texture and a target buffer, then using a fragment shader that fetches the scramble lookup texture to determine the source coordinates [S1, unofficial][S2, unofficial].
    *   **Butterfly Passes:** Perform $\log_2 N$ passes [S1, unofficial][S2, unofficial]. In each pass:
        *   Bind one buffer as the source 2D texture and the other as the rendering target [S1, unofficial][S2, unofficial].
        *   For each fragment (pixel), fetch the butterfly lookup texture to obtain:
            *   Addresses of two contributing samples, $a$ and $b$ [S1, unofficial][S2, unofficial].
            *   The principal $N$-th root of unity, $w$ [S1, unofficial][S2, unofficial].
        *   Fetch the complex values at $a$ and $b$ from the source texture [S1, unofficial][S2, unofficial].
        *   Perform complex multiplication and two additions to compute the new values for the current position [S1, unofficial][S2, unofficial].
        *   Write the result to the target buffer [S1, unofficial][S2, unofficial].
        *   Swap the source and target buffers for the next pass [S1, unofficial][S2, unofficial].
2.  **Column Transformation:**
    *   Repeat the Scramble Pass and $\log_2 N$ Butterfly Passes on the output of the row transformation, but operating on columns instead of rows [S1, unofficial][S2, unofficial]. This is achieved by transposing the access pattern or using a separate set of shaders that read/write column-wise [S2, unofficial].
3.  **Inverse Transform (IFFT):**
    *   The process is identical to the forward transform, except that in the final butterfly pass, the resulting values are scaled by a factor of $N^{-1}$ before writing to the framebuffer [S1, unofficial][S2, unofficial].

### Pseudocode
The following pseudocode describes the fragment shader logic for a single butterfly pass in one dimension [S1, unofficial][S2, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def butterfly_pass(source_texture, target_texture, butterfly_lookup, N, pass_index):
    distance = 2 ** pass_index
    half_distance = distance // 2
    for x in range(N):
        for y in range(N):
            idx = (pass_index * N) + (x % distance)
            offset_a, offset_b, w = butterfly_lookup[idx]
            coord_a = (x + offset_a) % N, y
            coord_b = (x + offset_b) % N, y
            val_a = source_texture[coord_a]
            val_b = source_texture[coord_b]
            wr, wi = w
            br, bi = val_b
            prod_r = wr * br - wi * bi
            prod_i = wr * bi + wi * br
            ar, ai = val_a
            res_r = ar + prod_r
            res_i = ai + prod_i
            target_texture[(x, y)] = (res_r, res_i)

def scramble_pass(source_texture, target_texture, scramble_lookup, N):
    for x in range(N):
        for y in range(N):
            y_idx = scramble_lookup[x]
            val = source_texture[(y_idx, y)]
            target_texture[(x, y)] = val
```

### Parameters
*   **N:** The size of the transform dimension (e.g., 256 or 512) [S1, unofficial][S2, unofficial].
*   **Precision:** Single-precision floating-point is commonly used for performance [S3, unofficial].

### Edge Cases and Pitfalls
*   **Boundary Artifacts:** The absence of zero-padding in the spatial domain causes copies of the dataset to appear in the rendered image due to periodic boundary conditions assumed by the FFT [S1, unofficial]. Mitigation requires zero-padding the volume by a factor of $k_2$ (typically $4/3$) and applying vignetting correction [G].
*   **Aliasing:** Insufficient output resolution violates the Nyquist criterion, causing aliasing [G].
*   **Precision:** Floating-point precision errors can accumulate in the butterfly passes, potentially affecting the accuracy of the final result [G].

## Subtopics

### [GPU-based FFT Convolution](4274-gpu-based-fft-convolution.md)
GPU-based FFT Convolution is a method for computing the matrix-vector product $Hx$ (convolution) efficiently on graphics hardware by leveraging CUDA's FFT library. It solves the problem of high computational cost in large-kernel spatial convolutions by transforming inputs to the frequency domain, multiplying transforms, and inverse transforming, which is computationally economical for large kernels. Unlike direct spatial convolution, it leverages the Convolution Theorem to reduce computational cost [G]. It builds on [GPU-based 2D FFT](841-gpu-based-2d-fft.md) by applying the FFT operations to both the input data and the filter [G].

### [Split-Stream-FFT](6639-split-stream-fft.md)
Split-Stream-FFT is a GPU-optimized implementation of the Fast Fourier Transform designed to map the recursive structure of the FFT to the stream architecture of graphics hardware. It solves the problem of efficiently computing the Discrete Fourier Transform (DFT) for volume rendering and other DSP applications by leveraging the parallel processing capabilities of commodity GPUs.

### Inverse 2D FFT (Butterfly)
An inverse 2D FFT implementation based on Hart et al., exploiting separability by transforming rows then columns, using scrambling and butterfly passes [S2, unofficial]. It splits the 2D transform into two passes: first transform rows (stack of independent 1D arrays), then transform columns [S2, unofficial]. Each pass consists of a reordering step (scrambling) followed by $\log_2(N)$ butterfly passes, where $N$ is the number of rows or columns [S2, unofficial]. Scrambling swaps samples at position $x$ and $y$, where $y$ is the bit-reversal of $x$ ($y = \text{bit\_reverse}(x)$), using a pre-computed scramble lookup texture for efficiency [S2, unofficial]. For the inverse transform, values are scaled by $N^{-1}$ in the last pass [S2, unofficial].

### Serial 2D FFT (FFTW)
Computes two-dimensional backward discrete Fourier transforms using the FFTW library with explicit multi-threading via OpenMP [S3, unofficial]. It solves the problem of efficiently transforming 2D spatial slices into the frequency domain for volume rendering benchmarks [S3, unofficial]. It is distinguished from sibling methods by its CPU-bound FFTW implementation and explicit thread management rather than GPU kernels [G]. It uses `fftwf_plan_dft_2d` with `FFTW_ESTIMATE` heuristic and `fftwf_complex` (typically `float[2]`) for data storage [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N^2 \log N)$ for a 2D transform of size $N \times N$ [G].
*   **Memory Complexity:** $O(N^2)$ for the input/output textures and ping-pong buffers [G].
*   **Performance:** The method is highly parallelizable and benefits from the high memory bandwidth of GPUs [S1, unofficial]. Benchmarks show significant speedups over CPU-based FFTs for large resolutions [S1, unofficial]. For example, on a 512x512 resolution, the 2D FFT pass can take as little as 35-40 ms depending on the hardware and implementation [S1, unofficial].
*   **Strengths:** Hardware-accelerated computation; efficient use of GPU parallelism; suitable for interactive volume rendering workflows [S1, unofficial][S2, unofficial].
*   **Limitations:** Requires pre-computed lookup textures; limited by GPU memory bandwidth and texture fetch efficiency; fixed parameters (opacity, lighting) cannot be changed interactively once transformed [S1, unofficial].
*   **When to use:** When real-time or near-real-time volume rendering is required and the viewing direction changes frequently [S1, unofficial].
*   **When not to use:** When the volume is static and the viewing direction does not change, or when memory bandwidth is a severe bottleneck [G].

## Background
The GPU-based 2D FFT for volume rendering was introduced by Engel et al. and Viola et al. in the early 2000s [S1, unofficial][S2, unofficial]. It builds on the work of Hart et al. [Engel 2003] and leverages the separability of the Fourier transform to map the 1D FFT operations to fragment shaders [S2, unofficial]. The method was developed to address the computational demands of frequency-domain volume rendering, which requires frequent 2D FFTs for slice extraction and inverse transformation [S1, unofficial][S2, unofficial].

## Sources
[S1] PDF GPU-based Frequency Domain Volume Rendering - TU Wien, https://www.cg.tuwien.ac.at/research/publications/2004/Viola-2004-GPU/Viola-2004-GPU-Paper.pdf, fetched 2026-10-27 (unofficial)
[S2] PDF Hardware-Accelerated Frequency Domain Volume Rendering, https://www.cg.tuwien.ac.at/research/publications/2004/viola-2004-har2/viola-2004-har2-Paper.pdf, fetched 2026-10-27 (unofficial)
[S3] marwan-abdellah/ParallelFVRBenchmarkingScripts, https://github.com/marwan-abdellah/ParallelFVRBenchmarkingScripts, fetched 2026-10-26 (unofficial)

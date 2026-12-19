# 3D Forward FFT via FFTW
Also called: 3D FFT (FFTW), FFTW 3D DFT, In-place serial 3D FFT (double precision), Out-of-place serial 3D FFT (double precision)

## Overview
This method computes the 3D discrete Fourier transform of a real-valued volume by treating the input as a complex array with zero imaginary components [S1, unofficial]. It operates on the full 3D domain using the CPU-bound FFTW library rather than GPU kernels [S3, unofficial].

## How it works
**Inputs:** A real-valued 3D volume of dimensions $W \times H \times D$ (where $W = \text{mVolWidth}$, $H = \text{mVolHeight}$, $D = \text{mVolDepth}$) [S1, unofficial].
**Outputs:** A complex-valued 3D array of size $W \times H \times D$ containing the spectral data [S1, unofficial].

**Data Structures:**
*   **Complex Array:** A contiguous block of memory allocated using `fftwf_malloc` (single precision) or `fftw_malloc` (double precision) [S1, S3, unofficial]. Each element consists of two components: the real part at index 0 and the imaginary part at index 1 [S3, unofficial]. The total number of elements is $N = W \times H \times D$ [S3, unofficial].

**Steps:**
1.  **Allocation:** Allocate a complex array of size $N$ using `fftwf_malloc` or `fftw_malloc` [S1, S3, unofficial].
2.  **Initialization:** Pack the volume data into the real component (index 0) of the complex array and explicitly set the imaginary component (index 1) to $0.0$ for all $N$ elements [S1, unofficial].
3.  **Plan Creation:** Create a 3D forward DFT plan using `fftw_plan_dft_3d` (double) or `fftwf_plan_dft_3d` (single) with dimensions $W, H, D$, input/output pointers, `FFTW_FORWARD` direction, and `FFTW_ESTIMATE` heuristic [S3, unofficial].
4.  **Execution:** Execute the plan using `fftw_execute` (or `fftwf_execute`), which overwrites the input array with the spectral data [S1, S3, unofficial].
5.  **Cleanup:** Destroy the plan using `fftw_destroy_plan` and clean up FFTW resources using `fftw_cleanup` (or `fftw_cleanup_threads` for threaded builds) [S3, unofficial].

**Formulas:**
The discrete Fourier transform computes the spectral coefficients as:
$$X_{k_1, k_2, k_3} = \sum_{n_1=0}^{W-1} \sum_{n_2=0}^{H-1} \sum_{n_3=0}^{D-1} x_{n_1, n_2, n_3} e^{-2\pi i \left(\frac{k_1 n_1}{W} + \frac{k_2 n_2}{H} + \frac{k_3 n_3}{D}\right)}$$
for $0 \le k_1 < W$, $0 \le k_2 < H$, and $0 \le k_3 < D$ [G]. Here, $x_{n_1, n_2, n_3}$ represents the input volume samples and $X_{k_1, k_2, k_3}$ represents the output spectral coefficients.

**Parameters:**
*   `FFTW_ESTIMATE`: Flag passed to plan creation to skip extensive benchmarking and use a fast, heuristic algorithm [S1, S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Threading Initialization Failure:** Calling `fftw_init_threads()` or `fftwf_init_threads()` and receiving a false return value causes a silent early return without plan creation or cleanup [S3, unofficial].
*   **In-place Overwrite:** The execution step overwrites the input array; if the original volume is needed, it must be copied beforehand [G].
*   **Precision Mismatch:** Single precision requires `fftwf_*` functions and `float[2]` layout, while double precision requires `fftw_*` functions and `double[2]` layout [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_3d_forward_fft(volume_data, width, height, depth):
    n = width * height * depth
    # Step 1: Allocate complex array (simulated contiguous layout)
    fft_array = [0.0] * (2 * n)
    # Step 2: Pack volume data into real component, zero imaginary component
    for i in range(n):
        fft_array[2 * i] = volume_data[i]
        fft_array[2 * i + 1] = 0.0
    # Step 3: Create in-place forward FFT plan with ESTIMATE heuristic
    # plan = create_fftw_plan_3d(width, height, depth, fft_array, fft_array, FORWARD, ESTIMATE)
    # Step 4: Execute plan to overwrite input with spectral data
    # execute_fftw_plan(plan)
    # Step 5: Clean up plan and FFTW resources
    # destroy_fftw_plan(plan)
    # cleanup_fftw()
    return fft_array
```

## Subtopics

### Volume Fourier
Calculates the 3D Fourier transform of a volume [S4]. Uses a `phase` parameter: if `false` (default), generates a magnitude map; if `true`, generates a phase map with values in the range $[-\pi, \pi]$ [S4]. Chosen when spectral magnitude or phase visualization is required directly from the command line [S4].

## Operating characteristics
**Time Complexity:** $O(N \log N)$ where $N = W \times H \times D$, typical for FFT algorithms [G].
**Memory Complexity:** $O(N)$ for the complex array [G].
**Performance:** Execution time depends on the hardware's CPU cache hierarchy and SIMD capabilities [G]. The `FFTW_ESTIMATE` flag minimizes planning overhead but may not yield the optimal execution kernel compared to measured strategies [S2, unofficial].
**Strengths:** Leverages a highly optimized, widely available library; supports both serial and threaded execution [S3, unofficial].
**Limitations:** CPU-bound execution; does not leverage GPU parallelism [G].
**When to use:** Suitable for CPU-based spectral analysis in scientific visualization and frequency-domain workflows [S3, unofficial].
**When not to use:** Unsuitable for real-time rendering or scenes requiring GPU-accelerated transforms [G].

## Background
Originates from benchmarking scripts for parallel volume rendering frameworks [S3, unofficial]. Used for benchmarking 3D forward FFTs in volume rendering frequency-domain workflows [S3, unofficial].

## Sources
[S1] marwan-abdellah/cuFVR, https://github.com/marwan-abdellah/cuFVR, fetched 2026-10-26 (unofficial)
[S2] marwan-abdellah/FVR_Benchmarks, https://github.com/marwan-abdellah/FVR_Benchmarks, fetched 2026-10-26 (unofficial)
[S3] marwan-abdellah/ParallelFVRBenchmarkingScripts, https://github.com/marwan-abdellah/ParallelFVRBenchmarkingScripts, fetched 2026-10-26 (unofficial)
[S4] Command: volume, https://www.rbvi.ucsf.edu/chimerax/docs/user/commands/volume.html, fetched 2026-10-27

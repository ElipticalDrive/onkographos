# Parallel 2D FFT (FFTW)

Also called: In-place parallel 2D FFT (single precision), Out-of-place parallel 2D FFT (double precision)

## Overview
Parallel 2D FFT (FFTW) computes two-dimensional backward discrete Fourier transforms using the FFTW library with explicit multi-threading via OpenMP [S1, unofficial]. It solves the problem of efficiently transforming 2D spatial slices into the frequency domain for volume rendering benchmarks [S1, unofficial]. It is distinguished from sibling methods by its CPU-bound FFTW implementation and explicit thread management rather than GPU kernels [G].

## How it works
**Inputs:**
- `N`: Integer dimension of the square 2D grid ($N \times N$) [S1, unofficial].
- `numThreads`: Integer count of OpenMP threads to use [S1, unofficial].
- `input`: Array of complex numbers representing the spatial domain data [S1, unofficial].
- `output`: Array of complex numbers for the frequency domain result (may be the same array as `input` for in-place operations) [S1, unofficial].

**Outputs:**
- `output`: The transformed 2D frequency domain data [S1, unofficial].

**Data Structures:**
- `fftw_complex`: Double-precision complex type, typically implemented as `double[2]` where index 0 is the real part and index 1 is the imaginary part [S1, unofficial].
- `fftwf_complex`: Single-precision complex type, typically implemented as `float[2]` where index 0 is the real part and index 1 is the imaginary part [S1, unofficial].

**Steps:**
1. Initialize FFTW threading support by calling `fftw_init_threads()` (for double precision) or `fftwf_init_threads()` (for single precision) [S1, unofficial]. If the function returns false, print "Initialization problem for parallel FFT" to `std::cout` and return immediately [S1, unofficial].
2. Set the number of threads for FFTW using `fftw_plan_with_nthreads(numThreads)` (or `fftwf_plan_with_nthreads`) and for OpenMP using `omp_set_num_threads(numThreads)` [S1, unofficial].
3. Create an FFTW plan for a 2D backward discrete Fourier transform using the `FFTW_ESTIMATE` heuristic [S1, unofficial].
   - For double precision: `fftw_plan fftPlan = fftw_plan_dft_2d(N, N, input, output, FFTW_BACKWARD, FFTW_ESTIMATE);` [S1, unofficial].
   - For single precision: `fftwf_plan fftPlan = fftwf_plan_dft_2d(N, N, input, output, FFTW_BACKWARD, FFTW_ESTIMATE);` [S1, unofficial].
   - If performing an in-place transform, `input` and `output` point to the same memory buffer [S1, unofficial].
4. Start profiling timer [S1, unofficial].
5. Execute the plan using `fftw_execute(fftPlan)` (or `fftwf_execute`) [S1, unofficial].
6. Stop profiling timer [S1, unofficial].
7. Log the results to a `stringstream` including the volume size $[N \times N]$ and the complex type (`fftw_complex` or `fftwf_complex`), then print via `profile.PrintProfile(log.str())` [S1, unofficial].
8. Clean up the plan using `fftw_destroy_plan(fftPlan)` (or `fftwf_destroy_plan`) and cleanup threads using `fftw_cleanup_threads()` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def parallel_fft_2d(N, num_threads, input_data, output_data, precision='double'):
    # 1. Initialize FFTW threading support
    # C API: fftw_init_threads() or fftwf_init_threads()
    if not initialize_fftw_threads(precision):
        print("Initialization problem for parallel FFT")
        return

    # 2. Set thread counts for FFTW and OpenMP
    # C API: fftw_plan_with_nthreads(num_threads) or fftwf_plan_with_nthreads(num_threads)
    # C API: omp_set_num_threads(num_threads)
    set_fftw_nthreads(num_threads, precision)
    set_omp_nthreads(num_threads)

    # 3. Create FFTW plan for 2D backward DFT with ESTIMATE heuristic
    # C API: fftw_plan_dft_2d(N, N, input, output, FFTW_BACKWARD, FFTW_ESTIMATE)
    # C API: fftwf_plan_dft_2d(N, N, input, output, FFTW_BACKWARD, FFTW_ESTIMATE)
    fft_plan = create_plan_2d_backward(N, N, input_data, output_data, precision)

    # 4. Start profiling
    # C API: START_PROFILING()
    start_profiling()

    # 5. Execute plan
    # C API: fftw_execute(fft_plan) or fftwf_execute(fft_plan)
    execute_plan(fft_plan)

    # 6. Stop profiling
    # C API: END_PROFILING()
    stop_profiling()

    # 7. Log results to stringstream and print
    # C API: profile.PrintProfile(log.str())
    log_str = f"In-place parallel FFT for volume size of : [{N}x{N}] and type {get_complex_type_name(precision)} is : "
    print_profile(log_str)

    # 8. Clean up plan and threads
    # C API: fftw_destroy_plan(fft_plan) or fftwf_destroy_plan(fft_plan)
    # C API: fftw_cleanup_threads()
    destroy_plan(fft_plan)
    cleanup_fftw_threads()

def initialize_fftw_threads(prec):
    # C API: fftw_init_threads() or fftwf_init_threads()
    return True

def set_fftw_nthreads(n, prec):
    # C API: fftw_plan_with_nthreads(n) or fftwf_plan_with_nthreads(n)
    pass

def set_omp_nthreads(n):
    # C API: omp_set_num_threads(n)
    pass

def create_plan_2d_backward(size_x, size_y, inp, out, prec):
    # C API: fftw_plan_dft_2d or fftwf_plan_dft_2d with FFTW_BACKWARD, FFTW_ESTIMATE
    return object()

def start_profiling():
    # C API: START_PROFILING()
    pass

def stop_profiling():
    # C API: END_PROFILING()
    pass

def print_profile(msg):
    # C API: profile.PrintProfile(msg)
    pass

def get_complex_type_name(prec):
    return 'fftw_complex' if prec == 'double' else 'fftwf_complex'

def destroy_plan(plan):
    # C API: fftw_destroy_plan or fftwf_destroy_plan
    pass

def cleanup_fftw_threads():
    # C API: fftw_cleanup_threads()
    pass
```

**Parameters:**
- `N`: Grid dimension. Not given in the sources [S1, unofficial].
- `numThreads`: Number of CPU threads. Not given in the sources [S1, unofficial].
- `precision`: Either 'double' or 'single' [S1, unofficial].

**Edge Cases and Pitfalls:**
- `fftw_init_threads()` or `fftwf_init_threads()` can fail [S1, unofficial]. If it fails, the function returns immediately without creating a plan or performing cleanup [S1, unofficial].
- In-place transforms require `input` and `output` to reference the same memory location [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** $O(N^2)$ for the input/output arrays. Not given in the sources [S1, unofficial].
- **Measured Performance:** Not given in the sources [S1, unofficial].
- **Scaling:** Scales with the number of CPU threads (`numThreads`) [S1, unofficial].
- **Strengths:** Leverages optimized FFTW library; supports both single and double precision; supports in-place and out-of-place transforms [S1, unofficial].
- **Limitations:** CPU-bound; requires explicit thread management; heuristic planning may not be optimal for all input sizes [G].
- **When to use:** Benchmarking 2D backward FFTs in volume rendering frequency-domain workflows [S1, unofficial].
- **When not:** When GPU acceleration is required or when 3D transforms are needed [G].

## Background
The method provides a CPU-based alternative for benchmarking 2D backward FFTs in volume rendering workflows [S1, unofficial]. It builds on [GPU-based 2D FFT](841-gpu-based-2d-fft.md) by providing a CPU-based alternative for comparison [G].

## Sources
[S1] marwan-abdellah/ParallelFVRBenchmarkingScripts, https://github.com/marwan-abdellah/ParallelFVRBenchmarkingScripts, fetched 2026-10-26 (unofficial)

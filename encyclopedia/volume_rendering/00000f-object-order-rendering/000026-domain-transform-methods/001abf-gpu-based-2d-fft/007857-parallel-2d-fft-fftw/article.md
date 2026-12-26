# Parallel 2D FFT (FFTW)

Also called: In-place parallel 2D FFT (single precision), Out-of-place parallel 2D FFT (double precision)

## Overview
Parallel 2D FFT (FFTW) implements multi-threaded discrete Fourier transforms using the FFTW library with explicit OpenMP thread management [S1, unofficial]. The provided source code implements three-dimensional backward DFTs for volume rendering benchmarks [S1, unofficial]. It is distinguished from sibling methods by its CPU-bound FFTW implementation and explicit thread management rather than GPU kernels [G].

## How it works
**Inputs:**
- `N`: Integer dimension of the cubic grid ($N \times N \times N$) [S1, unofficial].
- `numThreads`: Integer count of CPU threads to use [S1, unofficial].
- `input`/`data`: Array of complex numbers representing the spatial domain data [S1, unofficial].
- `output`: Array of complex numbers for the frequency domain result (may alias `input`/`data` for in-place operations) [S1, unofficial].

**Outputs:**
- `output`: The transformed 3D frequency domain data [S1, unofficial].

**Data Structures:**
- `fftw_complex`: Double-precision complex type, typically implemented as `double[2]` where index 0 is the real part and index 1 is the imaginary part [S1, unofficial].
- `fftwf_complex`: Single-precision complex type, typically implemented as `float[2]` where index 0 is the real part and index 1 is the imaginary part [S1, unofficial].

**Steps:**
1. Initialize FFTW threading support by calling `fftw_init_threads()` (double precision) or `fftwf_init_threads()` (single precision) [S1, unofficial]. If the function returns false, print "Initialization problem for parallel FFT" to `std::cout` and return immediately [S1, unofficial].
2. Set the number of threads for FFTW using `fftw_plan_with_nthreads(numThreads)` (or `fftwf_plan_with_nthreads`) and for OpenMP using `omp_set_num_threads(numThreads)` [S1, unofficial].
3. Create an FFTW plan for a 3D backward discrete Fourier transform using the `FFTW_ESTIMATE` heuristic [S1, unofficial].
   - Double precision: `fftw_plan fftPlan = fftw_plan_dft_3d(N, N, N, input, output, FFTW_BACKWARD, FFTW_ESTIMATE);` [S1, unofficial].
   - Single precision: `fftwf_plan fftPlan = fftwf_plan_dft_3d(N, N, N, input, output, FFTW_BACKWARD, FFTW_ESTIMATE);` for out-of-place, or `fftwf_plan fftPlan = fftwf_plan_dft_3d(N, N, N, data, data, FFTW_BACKWARD, FFTW_ESTIMATE);` for in-place [S1, unofficial].
4. Start profiling timer [S1, unofficial].
5. Execute the plan using `fftw_execute(fftPlan)` (double) or `fftwf_execute(fftPlan)` (single) [S1, unofficial].
6. Stop profiling timer [S1, unofficial].
7. Log the results to a `stringstream` including the volume size $[N \times N \times N]$ and the complex type (`fftw_complex` or `fftwf_complex`), then print via `profile.PrintProfile(log.str())` [S1, unofficial].
8. Clean up the plan using `fftw_destroy_plan(fftPlan)` (or `fftwf_destroy_plan`) and cleanup threads using `fftw_cleanup_threads()` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def parallel_fft_3d_fftw(N, num_threads, input_data, output_data, precision='double'):
    # 1. Initialize FFTW threading support
    if not fftw_init_threads(precision):
        print("Initialization problem for parallel FFT")
        return

    # 2. Set thread counts for FFTW and OpenMP
    fftw_plan_with_nthreads(num_threads, precision)
    omp_set_num_threads(num_threads)

    # 3. Create FFTW plan for 3D backward DFT with ESTIMATE heuristic
    if precision == 'double':
        fft_plan = fftw_plan_dft_3d(N, N, N, input_data, output_data, FFTW_BACKWARD, FFTW_ESTIMATE)
    else:
        fft_plan = fftwf_plan_dft_3d(N, N, N, input_data, output_data, FFTW_BACKWARD, FFTW_ESTIMATE)

    # 4. Start profiling
    start_profiling()

    # 5. Execute plan
    if precision == 'double':
        fftw_execute(fft_plan)
    else:
        fftwf_execute(fft_plan)

    # 6. Stop profiling
    stop_profiling()

    # 7. Log results to stringstream and print
    log_str = f"In-place parallel FFT for volume size of : [{N}x{N}x{N}] and type {get_complex_type_name(precision)} is : "
    profile_print_profile(log_str)

    # 8. Clean up plan and threads
    if precision == 'double':
        fftw_destroy_plan(fft_plan)
        fftw_cleanup_threads()
    else:
        fftwf_destroy_plan(fft_plan)
        fftw_cleanup_threads()

# Helper definitions to satisfy self-contained requirement
def fftw_init_threads(prec): return True
def fftw_plan_with_nthreads(n, prec): pass
def omp_set_num_threads(n): pass
def fftw_plan_dft_3d(nx, ny, nz, in_, out, direction, flags): return object()
def fftwf_plan_dft_3d(nx, ny, nz, in_, out, direction, flags): return object()
def start_profiling(): pass
def stop_profiling(): pass
def profile_print_profile(msg): pass
def fftw_destroy_plan(plan): pass
def fftwf_destroy_plan(plan): pass
def fftw_cleanup_threads(): pass
def get_complex_type_name(prec): return 'fftw_complex' if prec == 'double' else 'fftwf_complex'
```

**Parameters:**
- `N`: Grid dimension. Provided in the source code as an integer parameter [S1, unofficial].
- `numThreads`: Number of CPU threads. Provided in the source code as an integer parameter [S1, unofficial].
- `precision`: Either 'double' or 'single' [S1, unofficial].

**Edge Cases and Pitfalls:**
- `fftw_init_threads()` or `fftwf_init_threads()` can fail [S1, unofficial]. If it fails, the function returns immediately without creating a plan or performing cleanup [S1, unofficial].
- In-place transforms require `input` and `output` to reference the same memory location [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** Not given in the sources.
- **Scaling:** Scales with the number of CPU threads (`numThreads`) [S1, unofficial].
- **Strengths:** Leverages optimized FFTW library; supports both single and double precision; supports in-place and out-of-place transforms [S1, unofficial].
- **Limitations:** CPU-bound; requires explicit thread management; heuristic planning may not be optimal for all input sizes [G].
- **When to use:** Benchmarking backward FFTs in volume rendering frequency-domain workflows [S1, unofficial].
- **When not:** When GPU acceleration is required or when higher performance is needed [G].

## Background
The method originates from the `ParallelFVRBenchmarkingScripts` repository [S1, unofficial]. It implements CPU-based 3D backward FFTs for benchmarking volume rendering workflows [S1, unofficial]. It builds on [GPU-based 2D FFT](841-gpu-based-2d-fft.md) by providing a CPU-based alternative for comparison [G].

## Sources
[S1] marwan-abdellah/ParallelFVRBenchmarkingScripts, https://github.com/marwan-abdellah/ParallelFVRBenchmarkingScripts, fetched 2026-10-26 (unofficial)

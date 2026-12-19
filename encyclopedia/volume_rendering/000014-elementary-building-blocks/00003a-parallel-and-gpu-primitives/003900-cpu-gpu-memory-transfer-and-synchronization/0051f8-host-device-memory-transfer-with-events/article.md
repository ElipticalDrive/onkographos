# Host-Device Memory Transfer with Events

Also called: CUDA Event-based H2D/D2H Benchmarking

## Overview
This method provides a precise measurement pipeline for Host-to-Device (H2D) and Device-to-Host (D2H) memory transfer times, as well as kernel execution latency, using CUDA events [G]. It isolates transfer and compute phases to benchmark hardware throughput independently of CPU scheduling noise [G].

## How it works
**Inputs and Outputs:**
- **Inputs:** Host pointers for source data, device pointers for destination buffers, kernel launch parameters, and an output device pointer [G].
- **Outputs:** Elapsed times in milliseconds for H2D, kernel execution, and D2H phases, plus calculated throughput in GB/s and samples per second [G].

**Data Structures:**
- **CUDA Events:** Eight event handles are created to mark specific points in the execution stream: `e2e_start`, `e2e_stop`, `h2d_start`, `h2d_stop`, `kernel_start`, `kernel_stop`, `d2h_start`, `d2h_stop` [G].
- **Streams:** All operations are recorded on a CUDA stream to ensure sequential ordering of events [G].

**Steps:**
1. Create the eight CUDA events.
2. Record the start of the H2D transfer.
3. Perform H2D memory copies for sigma, source, and I0 data.
4. Record the stop of the H2D transfer.
5. Record the start of the kernel execution.
6. Launch the kernel.
7. Record the stop of the kernel execution.
8. Record the start of the D2H transfer.
9. Perform D2H memory copy from the output device buffer to the host buffer.
10. Record the stop of the D2H transfer.
11. Record the end-to-end stop event.
12. Synchronize the end-to-end stop event to ensure all preceding operations on the stream are complete.
13. Calculate elapsed times for each phase.

**Formulas:**
- **H2D Throughput:**
  $$ \text{Throughput}_{H2D} = \frac{2.0 \times \text{sample\_bytes} + \text{ray\_bytes}}{1.0 \times 10^9 / (\text{h2d\_ms} / 1000.0)} \text{ GB/s} $$
  Where `sample_bytes` is the size of a single sample structure and `ray_bytes` is the size of ray data [G].
- **D2H Throughput:**
  $$ \text{Throughput}_{D2H} = \frac{\text{ray\_bytes}}{1.0 \times 10^9 / (\text{d2h\_ms} / 1000.0)} \text{ GB/s} $$
  [G].
- **Samples per Second:**
  $$ \text{Samples/sec} = \frac{\text{total\_samples}}{\text{kernel\_ms} / 1000.0} $$
  [G].

**Parameters:**
- `sample_bytes`: Size of the sample data structure in bytes [G].
- `ray_bytes`: Size of the ray data structure in bytes [G].
- `total_samples`: Total number of samples processed by the kernel [G].

**Edge Cases and Pitfalls:**
- **Warm-up:** Warm-up runs are excluded from the benchmarking pipeline to avoid measuring hardware initialization overhead [G].
- **Synchronization:** Synchronization is required to ensure accurate timing, as CUDA events are asynchronous with respect to the host [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def benchmark_memory_transfer_and_kernel(h_sigma, h_source, h_I0, d_sigma, d_source, d_I0, d_output, h_output_gpu, sample_bytes, ray_bytes, total_samples):
    # Helper stubs for CUDA operations
    def create_event(): return object()
    def create_stream(): return object()
    def record_event(event, stream): pass
    def memcpy_htod(dst, src, stream): pass
    def memcpy_dtoh(dst, src, stream): pass
    def launch_kernel(stream): pass
    def synchronize_event(event): pass
    def elapsed_time(start, stop): return 0.0  # Standard CUDA implementation returns float
    
    e2e_start = create_event()
    e2e_stop = create_event()
    h2d_start = create_event()
    h2d_stop = create_event()
    kernel_start = create_event()
    kernel_stop = create_event()
    d2h_start = create_event()
    d2h_stop = create_event()
    stream = create_stream()
    
    record_event(h2d_start, stream)
    memcpy_htod(d_sigma, h_sigma, stream)
    memcpy_htod(d_source, h_source, stream)
    memcpy_htod(d_I0, h_I0, stream)
    record_event(h2d_stop, stream)
    
    record_event(kernel_start, stream)
    launch_kernel(stream)
    record_event(kernel_stop, stream)
    
    record_event(d2h_start, stream)
    memcpy_dtoh(h_output_gpu, d_output, stream)
    record_event(d2h_stop, stream)
    
    record_event(e2e_stop, stream)
    synchronize_event(e2e_stop)
    
    h2d_ms = elapsed_time(h2d_start, h2d_stop)
    kernel_ms = elapsed_time(kernel_start, kernel_stop)
    d2h_ms = elapsed_time(d2h_start, d2h_stop)
    
    h2d_throughput = (2.0 * sample_bytes + ray_bytes) / 1.0e9 / (h2d_ms / 1000.0)
    d2h_throughput = ray_bytes / 1.0e9 / (d2h_ms / 1000.0)
    samples_per_sec = total_samples / (kernel_ms / 1000.0)
    
    return h2d_ms, kernel_ms, d2h_ms, h2d_throughput, d2h_throughput, samples_per_sec
```

## Subtopics

### Neural-module Latency Benchmark
A variant used to measure feed-forward neural-module latency on discrete GPUs (specifically an H20) [S2, unofficial]. The method executes one warmup run to stabilize hardware state, followed by five synchronized CUDA-event measurements to capture execution time [S2, unofficial]. It was tested on the ETH3D scene with 8 input views at resolutions 1022×756, 756×560, 504×378, and 378×280 [S2, unofficial]. Measured latencies were: 5.619 s (mean) at 1022×756, 2.533 s at 756×560, 1.032 s at 504×378, and 0.564 s at 378×280 [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Measurement overhead is constant relative to the number of events; benchmarked operations dominate execution time [G].
- **Memory Complexity:** Requires memory for event handles and data buffers [G].
- **Performance:** Measures PCIe bandwidth and kernel execution speed [G].
- **Strengths:** Isolates H2D, D2H, and kernel times for bottleneck identification [G].
- **Limitations:** Requires host synchronization for accurate timing, which can stall the CPU [G].

## Background
The method originates from high-performance computing benchmarking practices for GPU kernels. It is applied in recent research on feed-forward 3D Gaussian Splatting to benchmark neural module latency on discrete GPUs [S2, unofficial].

## Sources
[S1] wyh1309/hpc_foundational_demos, https://github.com/wyh1309/hpc_foundational_demos, fetched 2026-10-26 (unofficial)
[S2] InfiniSplat v2: Analyzing and Improving Feed-Forward 3DGS from Any Views, https://arxiv.org/abs/2610.20341, fetched 2026-10-29 (unofficial)

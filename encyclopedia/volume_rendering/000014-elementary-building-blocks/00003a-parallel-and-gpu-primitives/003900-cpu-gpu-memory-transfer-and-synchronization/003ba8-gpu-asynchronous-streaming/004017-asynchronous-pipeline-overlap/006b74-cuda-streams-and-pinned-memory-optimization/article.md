# CUDA Streams and Pinned Memory Optimization

Also called: Final Pinned Memory and CUDA Streams, Pinned Memory and CUDA Streams Optimization, VolRec Pinned Memory and CUDA Streams Optimization, VolRec Pipeline Latency

## Overview
This method optimizes GPU-accelerated volumetric reconstruction by overlapping device-to-host data transfers with GPU kernel computation using CUDA streams and page-locked host memory [S1]. It sets itself apart from naive CUDA implementations by eliminating driver-level synchronization stalls caused by pageable memory, thereby maximizing throughput for real-time processing [S1]. It serves as the final optimization layer in the VolRec pipeline, enabling the system to process more than 25 volumes per second with a total latency of no more than 100 ms [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Raw OCT data (B-scans), GPU device memory, and host memory buffers [S1].
*   **Output:** Reconstructed volumetric data on the host, processed in real-time [S1].

**Data Structures:**
1.  **Pinned Memory Buffer:** A contiguous region of host memory allocated in a temporary page-locked mode [S1]. All data moved between the host and device are routed through this region to avoid implicit copies to pageable memory [S1].
2.  **CUDA Streams:** Multiple independent execution contexts assigned to different B-scans or volume portions [S1].

**Parameters:**
*   **Stream Count:** One stream per B-scan or parallel processing unit [S1].
*   **Memory Allocation:** Direct allocation into pinned memory is required to avoid implicit copies [S1].

**Steps:**
1.  **Allocate Pinned Memory:** Allocate host memory regions in a temporary page-locked mode for all data copies between host and device [S1]. Data must be allocated directly into this pinned memory to avoid implicit copies from pinned to pageable memory, which would cause driver synchronization and break asynchronous behavior [S1].
2.  **Initialize CUDA Streams:** Create multiple CUDA streams to allow concurrent execution of different CUDA operations [S1].
3.  **Map B-scans to Streams:** Assign each B-scan computation to a distinct CUDA stream [S1].
4.  **Execute Asynchronous Pipeline:** For each B-scan:
    a. Perform host-to-device (H2D) copy asynchronously into the device memory using the assigned stream [S1].
    b. Launch the GPU kernel (e.g., convolution, interlacing) on the assigned stream [S1].
    c. Perform device-to-host (D2H) copy asynchronously from the device memory back to the pinned host buffer using the assigned stream [S1].
5.  **Overlap Operations:** Configure the streams so that kernel computation and D2H copies from one B-scan overlap with the H2D copies and computation of another B-scan [S1]. This effectively parallelizes the majority of B-scan transfers between host and device [S1].
6.  **Calculate Latency:** Calculate pipeline latency as the sum of the three stages: acquisition time + preprocess time + reconstructed time [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Self-contained CUDA stream simulation demonstrating asynchronous overlap
class Stream:
    def __init__(self, id):
        self.id = id
        self.queue = []
    def memcpy_async(self, dst, src, size, direction):
        self.queue.append(('memcpy', dst, src, size, direction))
    def launch_kernel(self, grid_size, block_size, data_ptr):
        self.queue.append(('kernel', grid_size, block_size, data_ptr))

def allocate_pinned_memory(size):
    """Allocate a page-locked host memory region."""
    return bytearray(size)

def create_stream():
    """Create an independent CUDA execution stream."""
    return Stream(len(streams))

# Inputs: num_bscans, bscan_size, block_size
# Outputs: reconstructed_data (host_buffers)

host_buffers = [allocate_pinned_memory(bscan_size) for _ in range(num_bscans)]
streams = [create_stream() for _ in range(num_bscans)]
device_memory = bytearray(num_bscans * bscan_size)

# Pipeline enqueue: H2D -> Kernel -> D2H for each B-scan
for i in range(num_bscans):
    stream = streams[i]
    dst_offset = i * bscan_size
    src_offset = i * bscan_size

    # Asynchronous H2D copy
    stream.memcpy_async(device_memory[dst_offset:dst_offset+bscan_size],
                        host_buffers[i], bscan_size, 'H2D')
    # Asynchronous kernel launch
    stream.launch_kernel(grid_size=bscan_size // block_size,
                         block_size=block_size,
                         data_ptr=device_memory[dst_offset:dst_offset+bscan_size])
    # Asynchronous D2H copy
    stream.memcpy_async(host_buffers[i],
                        device_memory[dst_offset:dst_offset+bscan_size],
                        bscan_size, 'D2H')

# Synchronize all streams to ensure completion
for stream in streams:
    stream.queue # Operations are queued asynchronously; synchronization waits for queue completion
```

**Edge Cases and Pitfalls:**
*   **Pageable Memory:** Allocating data in pageable host memory when using asynchronous copies causes the CUDA driver to implicitly synchronize and copy data, breaking the overlap [S1].
*   **Latency Calculation:** The pipeline latency is the sum of acquisition, preprocessing, and reconstruction times [S1].

## Operating characteristics
*   **Speedup:** Achieves a 3.70× speedup over the naive version for the preprocessing stage, including all H2D and D2H copies [S1]. For the final volumetric reconstruction stage, it achieves a 15.53× speedup over the naive CUDA version [S1].
*   **Performance:** Processes each low-resolution volume in 11.2 ms in the preprocessing stage [S1]. In the final reconstruction stage, it processes each volume in 39.17 ms, enabling more than 25 volumes per second [S1].
*   **Latency:** Total pipeline latency is no more than 100 ms, calculated as the sum of acquisition time (< 40 ms), preprocessing time (≈ 12 ms), and reconstruction time (≈ 40 ms) [S1].
*   **Strengths:** Enables real-time processing by overlapping compute with data transfers [S1]. Maximizes throughput by utilizing pinned memory and multiple streams [S1].

## Background
This method was introduced in the VolRec project for 4D real-time volumetric reconstruction of Optical Coherence Tomography (OCT) data [S1]. It builds upon earlier optimizations such as OpenMP parallelization and naive CUDA mapping, addressing the bottleneck of data transfer and synchronization in high-throughput medical imaging [S1]. The technique is part of a broader strategy to pipeline acquisition, preprocessing, and processing stages to achieve real-time performance with low latency [S1].

## Sources
[S1] VolRec: 4D real-time volumetric reconstruction of OCT data, https://doi.org/10.1007/s11227-025-06969-6, fetched 2026-10-26

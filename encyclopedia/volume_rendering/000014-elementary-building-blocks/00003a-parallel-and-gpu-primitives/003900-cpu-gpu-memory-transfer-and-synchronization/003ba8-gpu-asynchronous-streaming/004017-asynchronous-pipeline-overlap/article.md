# Asynchronous Pipeline (Overlap)

Also called: Concurrent SSD Read and GPU Rendering, Hierarchical Asynchronous Execution, Overlap, Overlap operations

## Overview
Asynchronous Pipeline (Overlap) is a pipelining strategy that overlaps SSD read/prefetch, host-to-device (H2D) staging, and GPU rendering/backpropagation to hide I/O latency [S1, unofficial]. It solves the performance bottleneck of out-of-core volume rendering and training, where sequential execution of cache scanning, data fetching, and rendering drastically reduces frame rates and iteration speeds [S1, unofficial]. It sets itself apart from sequential implementations by using multi-threading and asynchronous I/O to allow rendering to proceed while data is still being fetched from storage or the network [S1, unofficial].

## How it works
### Inputs and Outputs
Inputs include a set of data blocks (e.g., 3D Gaussian primitives or volume voxels) stored on an SSD, a working set of blocks currently resident in VRAM, and camera trajectory or training batch indices [G]. Outputs are rendered images or updated model parameters, along with an updated cache state on the CPU and VRAM [G].

### Data Structures
Double-buffered GPU block buffers hold the current iteration's resident blocks and the next iteration's incoming blocks [S1, unofficial]. A CPU cache manages caching and dirty tracking for blocks that have been modified or need to be flushed [S1, unofficial]. Separate CUDA streams are allocated for GPU compute and for data copies (H2D and D2H) [S1, unofficial].

### Steps
1. **Initialization:** Allocate double-buffered GPU block buffers. Initialize separate CUDA streams for compute and communication. Start dedicated I/O threads for SSD operations [S1, unofficial].
2. **Prefetch and Stage (Concurrent):** Dedicated I/O threads perform SSD read/prefetch of the next iteration's required blocks into the CPU cache [S1, unofficial]. Simultaneously, an asynchronous H2D transfer moves these prefetched blocks from CPU memory to the "incoming" buffer in VRAM using a dedicated copy stream [S1, unofficial].
3. **Compute (Concurrent):** The GPU executes the rendering or backpropagation kernel on the "current" resident blocks in VRAM using the compute stream [S1, unofficial]. This step proceeds independently of the data movement for the *next* iteration [S1, unofficial].
4. **Eviction and Flush (Concurrent):** As blocks are evicted from the working set, they are transferred back to CPU memory (D2H) [S1, unofficial]. Dedicated I/O threads asynchronously flush dirty blocks from the CPU cache back to the SSD [S1, unofficial].
5. **Synchronization and Swap:** Use CUDA events to synchronize operations across streams. Ensure that in-frustum parameters are fully loaded before executing the microbatch, and gradients are offloaded after finishing the backward pass [S3]. Swap the "current" and "incoming" buffers for the next iteration [S1, unofficial].

### Formulas
Not given in the sources.

### Parameters and Typical Values
Stream priority: The communication stream priority is set higher than the computation stream priority to prevent delays in communication kernel execution [S3]. Batch size: Processing 4 images per forward pass improves throughput [S2, unofficial].

### Edge Cases and Pitfalls
Memory usage: Using double buffers raises memory usage, requiring precise timing in managing creation and deallocation to prevent the coexistence of double buffers for previous microbatch gradients and upcoming microbatch parameters [S3]. Synchronization stalls: Naive copying underutilizes CPU-GPU communication bandwidth if the access pattern is sparse [S3]. Precision: Not given in the sources.

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Self-contained definitions for async operations and helpers
class Stream:
    def __init__(self, priority=0):
        self.priority = priority
    def memcpy_htod_async(self, dst, src):
        """Asynchronously copies data from host (src) to device (dst)."""
        pass
    def memcpy_dtoh_async(self, dst, src):
        """Asynchronously copies data from device (src) to host (dst)."""
        pass
    def synchronize(self):
        """Blocks until all preceding operations on this stream complete."""
        pass
    def __enter__(self):
        return self
    def __exit__(self, *args):
        pass

class IOThread:
    def prefetch(self, block_ids):
        """Reads blocks specified by block_ids from SSD into CPU cache."""
        pass
    def flush(self, dirty_blocks):
        """Writes dirty blocks back to SSD from CPU cache."""
        pass

def get_next_iteration_blocks():
    """Returns block IDs required for the next iteration based on camera trajectory or batch indices [G]."""
    return []

def get_evicted_blocks(current_blocks):
    """Returns blocks to be evicted from the working set based on cache replacement policy [G]."""
    return []

def render_kernel(blocks):
    """Executes rendering or backpropagation computation on the given blocks."""
    pass

def update_working_set(blocks):
    """Updates the resident working set to reflect the new current blocks."""
    pass

# Initialization
compute_stream = Stream(priority=0)
copy_stream = Stream(priority=1)  # Higher priority for communication [S3]
io_thread = IOThread()
current_blocks = []  # Resident blocks in VRAM
next_blocks = []     # Incoming blocks in VRAM
iteration_done = False

# Initial prefetch
io_thread.prefetch(next_blocks)
copy_stream.memcpy_htod_async(next_blocks, next_blocks)

while not iteration_done:
    # 1. Prefetch next-next iteration's data to CPU cache
    next_next_blocks = get_next_iteration_blocks()
    io_thread.prefetch(next_next_blocks)

    # 2. Stage next-next iteration's data to GPU (concurrent with compute)
    copy_stream.memcpy_htod_async(next_blocks, next_next_blocks)

    # 3. Compute on current iteration's data (concurrent with staging)
    with compute_stream:
        render_kernel(current_blocks)

    # 4. Evict and flush (concurrent with compute)
    evicted_blocks = get_evicted_blocks(current_blocks)
    copy_stream.memcpy_dtoh_async(evicted_blocks, current_blocks)
    io_thread.flush(evicted_blocks)

    # 5. Synchronize and Swap
    copy_stream.synchronize()  # Ensure next_blocks are ready before swap [S3]
    current_blocks, next_blocks = next_blocks, current_blocks  # Swap buffers [S1, unofficial]
    update_working_set(current_blocks)
```

## Subtopics

### [Overlapped Implementation](17179-overlapped-implementation.md)
The Overlapped Implementation is a rendering technique that hides data transfer overhead by fully overlapping data loading, volume slicing, and rendering. It addresses the performance bottleneck of out-of-core volume roaming, where sequential execution of cache scanning, data fetching, and rendering drastically reduces frame rates. It sets itself apart from sequential implementations by using multi-threading and asynchronous I/O to allow rendering to proceed while data is still being fetched from storage or the network.

### [CUDA Streams and Pinned Memory Optimization](20882-cuda-streams-and-pinned-memory-optimization.md)
This method optimizes GPU-accelerated volumetric reconstruction by overlapping device-to-host data transfers with GPU kernel computation using CUDA streams and page-locked host memory. It sets itself apart from naive CUDA implementations by eliminating driver-level synchronization stalls caused by pageable memory, thereby maximizing throughput for real-time processing. It serves as the final optimization layer in the VolRec pipeline, enabling the system to process more than 25 volumes per second with a total latency of no more than 100 ms.

### Concurrent 3-Stage Pipeline
A pipeline architecture that maximizes hardware utilization by running three stages (Image Preparation, TripoSR Inference, Voxelization) simultaneously using queues and separate process pools [S2, unofficial]. Stage 1 (CPU) uses `ProcessPoolExecutor` with N workers to render emojis and apply stylization [S2, unofficial]. Stage 2 (GPU) uses the MPS GPU to run TripoSR inference, processing 4 images per forward pass [S2, unofficial]. Stage 3 (CPU) uses `ProcessPoolExecutor` with N workers to voxelize meshes [S2, unofficial]. Stages are orchestrated using queues so that while the GPU processes batch N, CPUs are preparing batch N+1 and voxelizing batch N-1 [S2, unofficial]. On an M4 Pro with 48 GB RAM, processing takes ~5 seconds per emoji, with ~225 emojis completed in ~19 minutes [S2, unofficial]. GPU utilization is ~80%, CPU ~60%, RAM ~23 GB [S2, unofficial]. The GPU is the bottleneck because TripoSR inference is sequential, whereas CPU stages can be parallelized and overlapped with GPU work to prevent idle time [S2, unofficial].

### Separate Communication Stream with 1F1B Pipelining
A pipelined execution strategy using two CUDA streams (computation and communication) to interleave parameter loading and gradient offloading, analogous to 1F1B (1 Forward, 1 Backward) pipelining [S3]. It adds CUDA events to synchronize operations across streams, ensuring in-frustum Gaussian parameters are loaded before executing the microbatch, and gradients are offloaded after finishing the backward pass [S3]. It sets the communication stream priority higher than the computation stream priority to prevent delays [S3]. It uses a double buffer approach: prefetch parameters for the upcoming microbatch while postponing gradient offloading from the prior one [S3]. Precise management of creation and deallocation prevents the coexistence of double buffers for previous microbatch gradients and upcoming microbatch parameters, controlling memory usage [S3]. In the gradient offloading kernel, it fetches previously accumulated gradients, adds them within CUDA registers, and stores the sum back in CPU memory [S3].

### Asynchronous Online Placement
A technique to hide online assignment overhead by computing placement for future batches on the CPU while GPUs process the current batch [S4, unofficial]. It approximates the access pattern A for future batches using data collected by a profiler from previous epochs, as points evolve gradually [S4, unofficial].

### Two-level Software Pipelining for Prefetching
A two-level prefetching strategy to overlap computation with global memory access latency during rendering, addressing the dependency between fetching Gaussian indices and fetching Gaussian data [S5]. It maximizes overlap between computation and memory access by issuing instructions during memory latency periods, alleviating stalls caused by data dependencies [S5]. For computation at step $i$, it first fetches the Gaussian index for step $i+2$ from global memory [S5]. Using the already fetched index, it retrieves the specific Gaussian information (coordinates, ellipse, opacity) for step $i+1$ from global memory [S5]. Finally, it performs the rendering computation for step $i$ using the Gaussian information fetched at step $i-1$ [S5]. It overlaps independent instructions as much as possible in fine-grained rearrangement to achieve a more efficient instruction dispatch pipeline [S5].

## Operating characteristics
Time complexity: Serializing data movement and compute increases iteration time to 210.5 ms compared to 90.7 ms with overlap [S1, unofficial]. Memory complexity: Double buffering increases memory usage, but precise management prevents excessive accumulation [S3]. Measured performance: On MatrixCity (~102M primitives), the full method achieves 90.7 ms/iteration with 0.10 GB/iter PCIe traffic [S1, unofficial]. Scaling: Overlap allows the GPU to remain busy while I/O occurs, effectively hiding I/O latency [S1, unofficial]. Strengths: Hides I/O latency, maximizes hardware utilization, prevents GPU idle time [S1, S2, unofficial]. Limitations: Increased complexity in synchronization and memory management; potential for memory overflow if double buffers are not managed carefully [S3].

## Background
The concept of asynchronous pipeline overlap in volume rendering and 3D Gaussian Splatting has been developed to address the bottlenecks of out-of-core processing [S1, S2, unofficial][S3][S4, unofficial][S5]. TideGS introduced hierarchical asynchronous execution to overlap SSD reads, H2D transfers, and GPU compute [S1, unofficial]. Concurrent 3-Stage Pipeline applied similar principles to image-to-voxel generation [S2, unofficial]. CLM utilized separate communication streams with 1F1B pipelining for efficient gradient offloading [S3]. Asynchronous online placement was introduced to hide assignment overhead in large-scale reconstruction [S4, unofficial]. FlashGS implemented two-level software pipelining for prefetching to reduce global memory access latency [S5].

## Sources
[S1] TideGS: Scalable Training of Over One Billion 3D Gaussian Splatting Primitives via Out-of-Core Optimization, https://doi.org/10.48550/arxiv.2605.20150, fetched 2026-10-26 (unofficial)
[S2] mohamedmansour/image-to-voxel, https://github.com/mohamedmansour/image-to-voxel, fetched 2026-10-26 (unofficial)
[S3] CLM: Removing the GPU Memory Barrier for 3D Gaussian Splatting, https://doi.org/10.1145/3779212.3790140, fetched 2026-10-31
[S4] Scaling Point-based Differentiable Rendering for Large-scale Reconstruction, https://doi.org/10.48550/arxiv.2512.20017, fetched 2026-10-26 (unofficial)
[S5] FlashGS: Efficient 3D Gaussian Splatting for Large-scale and High-resolution Rendering, https://doi.org/10.1109/cvpr52734.2025.02482, fetched 2026-10-26

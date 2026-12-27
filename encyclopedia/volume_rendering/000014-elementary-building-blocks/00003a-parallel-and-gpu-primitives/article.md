# Parallel and GPU primitives
## Overview
This family provides the foundational parallel execution model and memory hierarchy for mapping volume rendering tasks to modern GPUs and distributed systems [G]. It is distinguished from algorithm-specific siblings by its focus on hardware constraints, thread mapping, and low-level synchronization primitives required for efficient parallel processing [G].
## Shared principles
The shared principles of this family are the geometric definition of rays and the parallel execution model [G].
**Ray Definition**
Rays are defined by an origin $\mathbf{o}$ and a direction $\mathbf{d}$ [G]. The direction is typically normalized. The origin is often the camera eye position, but can vary based on the camera model [G].
**Parallel Execution**
Computations are mapped to parallel threads [G]. Each thread typically processes one or more pixels or samples [G]. Memory access patterns are optimized for coalescing [G]. Synchronization is used to manage data dependencies between threads [G].
## Subtopics

### [Tiled Parallel Compositing](1192-tiled-parallel-compositing.md)
Tiled Parallel Compositing is a memory layout and processing strategy that divides an image into smaller, disjoint subrects (tiles) to improve cache hit rates during traversal and to enable lock-free parallel processing. It solves the problem of cache thrashing in linear memory layouts by grouping spatially adjacent pixels into fixed-size blocks, and enables lock-free parallel processing on CPUs by partitioning the framebuffer into disjoint tiles that eliminate write conflicts. It is distinguished from [Parallel Direct Compositing](3201-parallel-direct-compositing.md) by its explicit spatial decomposition into fixed-size blocks that guarantee no write conflicts between threads, whereas direct compositing often relies on atomic operations or more complex synchronization primitives [G].

### [Compute Shader Kernel](1202-compute-shader-kernel.md)
A Compute Shader Kernel is a GPU compute shader entry point that executes a user-defined function in parallel across a grid of threads. It serves as a basic example of GPU parallel execution by writing a gradient texture based on thread IDs.

### [CUDA-OpenGL Interoperability](1738-cuda-opengl-interoperability.md)
CUDA-OpenGL Interoperability is a method for sharing GPU memory between CUDA computational kernels and the OpenGL rendering pipeline without CPU-mediated data transfers. It solves the bottleneck of CPU-mediated data transfers and API overhead by allowing CUDA kernels to write directly to OpenGL resources such as Pixel Buffer Objects (PBOs) or textures, enabling zero-copy data sharing between simulation and rendering. Unlike traditional raster engines that rely on CPU-issued draw calls, this method eliminates the host bottleneck by uploading parameter arrays directly to device memory.

### [Atomic Fragment List Insertion](2465-atomic-fragment-list-insertion.md)
Atomic Fragment List Insertion is a GPU-side algorithm for building a per-pixel linked list of fragments using atomic operations to handle concurrent writes from multiple fragments without locks. It solves the problem of dynamically collecting variable numbers of geometry or volume fragments into a single pixel's output buffer in a parallel environment. It differs from [Tiled Parallel Compositing](1192-tiled-parallel-compositing.md) by avoiding tile-based sorting and compositing in favor of a global atomic counter and linked list structure, and from [A-buffer linked-list creation and ray processing](3878-a-buffer-linked-list-creation-and-ray-processing.md) by relying on a global atomic counter for list construction rather than geometry shader-based quad generation and explicit ray-primitive intersection checks.

### [Hardware and Platform Specific](2517-hardware-and-platform-specific.md)
This family encompasses volume rendering techniques that map computational tasks directly to parallel hardware execution units, primarily GPUs, using specific programming models (CUDA, OpenCL, WebGL) or dedicated hardware architectures. It solves the problem of mapping computational tasks to parallel processors by leveraging specific memory hierarchies, shader languages, or hardware-specific APIs. What sets this family apart from siblings like [Tiled Parallel Compositing](1192-tiled-parallel-computing.md) and [Compute Shader Kernel](1202-compute-shader-kernel.md) is its focus on the physical constraints and specific APIs of the target hardware (e.g., texture sampling units, PCIe bandwidth) rather than just algorithmic parallelism.

### [Parallel Prefix Sum (Scan) Orchestration](2593-parallel-prefix-sum-scan-orchestration.md)
Parallel Prefix Sum (Scan) Orchestration computes cumulative sums of an input array in parallel, serving as the fundamental indexing engine for stream compaction and hierarchical subdivision. It maps parallel culling decisions or fragment counts to sequential indices in a compacted list, allowing data to be reorganized without data races. Unlike [Naive Parallel Prefix Sum (Scan)](10348-naive-parallel-prefix-sum-scan.md) which uses iterative global memory reductions, this method employs a work-efficient balanced binary tree approach with up-sweep and down-sweep phases to optimize memory access and parallelism.

### [Parallel Vector Multiplication](2949-parallel-vector-multiplication.md)
Parallel Vector Multiplication is a fundamental GPU primitive where each thread independently multiplies corresponding elements from two input arrays to produce an output array. It solves the problem of element-wise vector scaling or Hadamard product computation at massive scale by mapping one thread per data element [G]. It is distinct from sibling primitives like [Parallel Prefix Sum](2593-parallel-prefix-sum-scan-orchestration.md) (which requires inter-thread dependency) or [Atomic Fragment List Insertion](2465-atomic-fragment-list-insertion.md) (which requires synchronization), as it involves no communication between threads [G].

### [Parallel Direct Compositing](3201-parallel-direct-compositing.md)
Parallel Direct Compositing is a distributed memory volume rendering technique where image compositing is performed directly across processors following the subdivision of the data domain. Unlike tiled approaches that require complex synchronization or reduction trees, this method relies on a host processor to collect and combine subimages, accepting a serial bottleneck in display rates in exchange for simplified communication logic and decreasing relative communication costs as processor count increases.

### [CUDA-OpenGL Buffer Interoperability](3209-cuda-opengl-buffer-interoperability.md)
CUDA-OpenGL Buffer Interoperability maps OpenGL Vertex Buffer Objects (VBOs) and other buffer resources into CUDA device memory, enabling direct read/write access by CUDA kernels. It solves the performance bottleneck of transferring GPU-generated geometry (e.g., isosurface vertices, normals) back to the CPU for re-uploading to OpenGL in standalone renderers. Unlike general CUDA-OpenGL Interoperability which includes textures and framebuffers, this method specifically targets buffer objects (VBOs/EBOs) for zero-copy data exchange between compute kernels and the rendering pipeline.

### [Compute Shader Render Pass](3658-compute-shader-render-pass.md)
A compute shader render pass dispatches a compute shader to process data in parallel on the GPU, writing results directly to storage buffers or images while explicitly managing resource layouts and synchronization. It solves the problem of performing custom parallel computations (such as sorting, buffer initialization, or custom projections) without relying on the fixed-function graphics pipeline.

### [Atomic Operations for Global Counters](3684-atomic-operations-for-global-counters.md)
Atomic operations for global counters provide a mechanism to safely write to global memory from multiple GPU threads simultaneously, avoiding race conditions (collisions). This method solves the problem of concurrent access to shared state by using hardware-supported read-modify-write primitives, allowing threads to obtain unique indices or update counters without explicit locking.

### [Parallelism and Distribution](6265-parallelism-and-distribution.md)
Parallelism and Distribution covers strategies that decompose volume rendering workloads across multiple processing units to handle datasets or frame rates exceeding single-unit capacity [G]. It solves the bottleneck of rendering large, high-resolution, or time-varying volumes by distributing data, tasks, or image regions among independent processors [G]. What sets this family apart from its siblings is the variety of decomposition dimensions: it includes spatial data partitioning ([Sort-last Parallel Rendering](6889-sort-last-parallel-rendering.md)), screen-space partitioning ([Sort-middle Parallel Rendering](6893-sort-middle-parallel-rendering.md)), temporal decomposition ([Temporal Division of Uniform Resolution Data](7094-temporal-division-of-uniform-resolution-data.md)), and hybrid object/image-order approaches ([Hybrid Distributed-Memory Parallel Volume Rendering](11442-hybrid-distributed-memory-parallel-volume-rendering.md)), each optimizing for different constraints like memory bandwidth, load balance, or communication latency [G].

### [Williams Distributed Projection](8153-williams-distributed-projection.md)
Williams Distributed Projection is a parallel volume rendering technique that partitions a 3D dataset among multiple processing nodes to render volumes larger than a single machine can handle. It distributes volume cells round-robin-like across nodes, where each node independently scan-converts its local cells and composites ray segments, distinguishing it from single-machine parallel methods like [Tiled Parallel Compositing](1192-tiled-parallel-compositing.md) by relying on inter-node data distribution. The method builds on [Parallel and GPU primitives](771-parallel-and-gpu-primitives.md).

### [CPU-GPU Memory Transfer and Synchronization](8387-cpu-gpu-memory-transfer-and-synchronization.md)
This method coordinates data movement between host (CPU) memory and device (GPU) memory while managing execution timelines to prevent pipeline stalls. It solves the bottleneck of independent memory architectures in discrete GPUs, where CPU-accessible memory is limited and data transfer via PCIe is constrained. Unlike synchronous streaming, which blocks the CPU, this approach utilizes staging buffers and explicit synchronization primitives (barriers, fences, semaphores) to overlap data preparation with rendering.

### [Transform Feedback GPGPU](9634-transform-feedback-gpgpu.md)
Transform Feedback GPGPU is a general-purpose computing on graphics processing units (GPGPU) paradigm that maps algorithm inputs, processing, and outputs to the graphics pipeline by utilizing vertex and geometry shaders while completely discarding fragment shaders. It differs from common render-to-texture approaches by using transform feedback (stream-out) to record processed data directly into buffer objects, offering greater flexibility for multiple outputs compared to Multiple Render Targets (MRT).

### [Multipass Partitioning (MPP)](9704-multipass-partitioning-mpp.md)
Multipass Partitioning (MPP) is a technique for solving resource-constrained GPU shader execution by partitioning a shader program's dependency graph (DAG) into multiple passes, minimizing total runtime while respecting precedence and hardware limits. It sets itself apart from single-pass approaches by allowing complex applications, such as texture-mapped volume rendering, to exceed the resource capacity of GPU hardware through strategic decomposition. Unlike greedy scheduling methods that may yield locally optimal but globally suboptimal results, dynamic programming variants like DPMPP solve the partitioning problem using optimal substructure.

### [Warp/Subgroup Level Primitives](10234-warp-subgroup-level-primitives.md)
Warp/Subgroup Level Primitives are GPU-specific mechanisms that allow threads within a single execution unit (a warp on NVIDIA, a subgroup/wavefront on AMD) to communicate directly via registers or on-chip interconnects, bypassing global and shared memory [G]. They solve the problem of high-latency synchronization and memory bandwidth pressure inherent in traditional parallel reductions and atomic operations [G]. Unlike sibling methods that rely on shared memory buffers or global atomics, these primitives leverage hardware-supported shuffle instructions and collective operations to achieve significantly lower latency and higher throughput for intra-warp data exchange [G].

### [GPU Offloaded Calculations](13060-gpu-offloaded-calculations.md)
GPU Offloaded Calculations migrates specific computational tasks, such as bias and scale operations, from the CPU to the GPU to leverage parallel processing for faster execution. This method is distinct from general compute shader kernels by focusing specifically on offloading mathematical transformations within the volume rendering pipeline, particularly in OpenGL-based volume mappers.

### [Batched Fault Injection Engine](16416-batched-fault-injection-engine.md)
The Batched Fault Injection Engine is a parallel workload that batches multiple corrupted variants of a scene into a single rasterizer call to saturate device throughput, removing latency bounds associated with host control between renders. It differs from standard fault injection by treating the injection campaign itself as a data-parallel rendering task rather than a sequence of latency-bound host-driven calls, allowing it to sustain near-maximum hardware utilization.

### [Hybrid MPI + OpenMP Parallelization](18286-hybrid-mpi-openmp-parallelization.md)
Hybrid MPI + OpenMP parallelization combines message-passing across distributed nodes with shared-memory threading on SMP nodes to leverage large supercomputing resources for volume rendering. It balances computational load against memory constraints inherent to the rendering pipeline by adjusting the ratio of MPI tasks to OpenMP threads.

### [Parallel Partitioning and Tiling](21565-parallel-partitioning-and-tiling.md)
Parallel Partitioning and Tiling decomposes volume rendering workloads into smaller units distributed across processing threads or cores [G]. It addresses uneven computational load and memory bandwidth bottlenecks by mapping data elements or screen regions to parallel execution units [G]. It differs from sibling methods like [Tiled Parallel Compositing](1192-tiled-parallel-compositing.md) by focusing on initial decomposition and load-balancing mechanisms rather than the final compositing stage, and from [Multipass Partitioning (MPP)](9704-multipass-partitioning-mpp.md) by typically employing static or semi-static partitioning schemes [G].

### Parallel Reduction
**Definition**
Calculation of vector dot products using NVIDIA's CUDA CUBLAS library [S2, unofficial]. A method to calculate vector dot products using point-wise multiplication followed by a parallel reduction operation within each thread block [S2, unofficial].
**Steps**
Create a dot product handler [S2, unofficial]. Calculate the dot product of arbitrary sized vectors using the `cublasSDot` function with necessary parameters [S2, unofficial]. Write the result into device memory [S2, unofficial]. Point-wise multiplication is performed in the kernel, storing results in shared memory sized to the number of threads in the block [S2, unofficial]. Parallel reduction is performed using a tree-based approach within each thread block to sum the multiplied values [S2, unofficial].
**Layout**
Shared memory is used to store intermediate results for each variable, with each block maintaining its own copy [S2, unofficial].
**Complexity**
Complexity of parallel reduction is $O(\log n)$, compared to $O(n)$ for traditional summation [S2, unofficial].

### glFinish
**Definition**
A synchronization primitive that introduces a sync point and blocks CPU-side execution until all previously issued GPU commands are executed [S3, unofficial].
**Pitfall**
Using `glFinish` to measure rendering time does not accurately measure the execution time of the commands; instead, it measures the time it takes to stall the pipeline, which includes waiting for the GPU to catch up and complete all prior work [S3, unofficial]. On tiled architectures, `glFinish` provides particularly inaccurate timing results [S3, unofficial].
**Comparison**
Unlike asynchronous CPU/GPU interaction where commands are buffered in driver internal command buffers, `glFinish` forces synchronous execution, eliminating the uncertainty that commands are not yet executed by the time the CPU reads the timestamp [S3, unofficial].

## Background
The foundation of parallel volume rendering on GPUs relies on the CUDA programming model, which utilizes kernels running in parallel on thousands of threads grouped into blocks [S1]. Threads within a block share on-chip shared memory and can be synchronized with negligible overhead, while global memory is accessible to all threads but is considerably slower [S1]. Modern GPUs, such as those based on the Fermi architecture, feature configurable L1 cache and shared memory allocation per kernel, plus a global L2 cache accessible to all threads [S1]. Threads are batched into warps of 32 threads, which are scheduled sequentially on processor resources, defining the SIMD width of the GPU computing model [S1]. Memory performance is heavily dependent on access patterns; coalesced access where nearby threads access global memory locations that are close boosts performance via L1 and L2 caching [S1]. This approach scales well to other manufacturers' GPUs given the use of standard programming models like OpenCL [S1].
## Sources
[S1] Raytracing dynamic scenes on the GPU using grids, https://ieeexplore.ieee.org/abstract/document/5728799/, fetched 2026-10-25
[S2] GPU-based Compressive Volume Rendering, https://doi.org/10.11575/prism/5366, fetched 2026-10-26 (unofficial)
[S3] How to calculate rendering time in WebGL? Looks like I am calculating it wrongly, https://stackoverflow.com/questions/39922716/how-to-calculate-rendering-time-in-webgl-looks-like-i-am-calculating-it-wrongly, fetched 2026-10-28 (unofficial)

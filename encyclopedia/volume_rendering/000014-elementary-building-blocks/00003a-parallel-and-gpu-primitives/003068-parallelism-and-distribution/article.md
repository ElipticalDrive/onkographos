# Parallelism and Distribution

Also called: Distributed Rendering, Parallel Volume Rendering, Parallel Rendering Architectures

## Overview
Parallelism and Distribution covers strategies that decompose volume rendering workloads across multiple processing units to handle datasets or frame rates exceeding single-unit capacity [G]. It solves the bottleneck of rendering large, high-resolution, or time-varying volumes by distributing data, tasks, or image regions among independent processors [G]. What sets this family apart from its siblings is the variety of decomposition dimensions: it includes spatial data partitioning ([Sort-last Parallel Rendering](6889-sort-last-parallel-rendering.md)), screen-space partitioning ([Sort-middle Parallel Rendering](6893-sort-middle-parallel-rendering.md)), temporal decomposition ([Temporal Division of Uniform Resolution Data](7094-temporal-division-of-uniform-resolution-data.md)), and hybrid object/image-order approaches ([Hybrid Distributed-Memory Parallel Volume Rendering](11442-hybrid-distributed-memory-parallel-volume-rendering.md)), each optimizing for different constraints like memory bandwidth, load balance, or communication latency [G].

## Shared principles
This family builds on [Parallel and GPU primitives](771-parallel-and-gpu-primitives.md) [G], inheriting its core mechanism of mapping computational tasks to parallel execution units, leveraging memory hierarchies, managing synchronization, and ensuring data parallelism [G].

## Subtopics

### [Parallel Image Compositing with Overlapping](3554-parallel-image-compositing-with-overlapping.md)
Parallel Image Compositing with Overlapping is a distributed rendering strategy where ray segments are transmitted to responsible processors immediately upon generation, rather than waiting for local ray-tracing to complete. It distinguishes itself from siblings like [Sort-last Parallel Rendering](6889-sort-last-parallel-rendering.md) by decoupling the rendering and compositing phases temporally, allowing communication to proceed in parallel with computation. Choose this method when network congestion and latency bottlenecks from synchronized batch transfers are a primary concern.

### [Ray Compaction](4039-ray-compaction.md)
Ray Compaction is a parallel GPU primitive that filters a list of ray payloads, removing terminated rays and packing the remaining active rays into a dense, contiguous array. It distinguishes itself from [In-Kernel Stream Compaction (InK-Compact)](6991-in-kernel-stream-compaction-ink-compact.md) by specializing in ray state management and optionally separating shadow rays or rays outside the bounding box into distinct buffers[G]. Choose this method when preparing ray state for subsequent traversal or shading stages by eliminating terminated rays.

### [Manager/Workers Parallel Implementation](6359-manager-workers-parallel-implementation.md)
The Manager/Workers Parallel Implementation is a task-based parallel architecture that distributes independent computational units across a cluster of distant worker processes via a central manager. It distinguishes itself from sibling methods like [Hybrid Distributed-Memory Parallel Volume Rendering](11442-hybrid-distributed-memory-parallel-volume-rendering.md) by relying on a centralized task scheduler rather than explicit message passing interfaces for coordination, and from [Sort-last Parallel Rendering](6889-sort-last-parallel-rendering.md) by managing task dispatch dynamically rather than pre-partitioning data. Choose this method when dynamic load balancing and resource management are required in environments where the number of available processors varies over time.

### [Sort-last Parallel Rendering](6889-sort-last-parallel-rendering.md)
Sort-last parallel rendering is a distributed memory parallelization strategy where the dataset is decomposed spatially among processing nodes, each node renders a complete partial image of its assigned data portion at full resolution, and these partial images are composited into a final image using a parallel compositing algorithm. It distinguishes itself from [Sort-first](6265-parallelism-and-distribution.md) methods by distributing primitives or volume blocks evenly, offering superior load balancing and reduced communication costs for the geometry itself, though it incurs significant bandwidth requirements during the image compositing phase. Choose this method when rendering datasets too large for single-node memory or compute capacity by leveraging the independence of local rendering tasks.

### [Sort-middle Parallel Rendering](6893-sort-middle-parallel-rendering.md)
Sort-middle parallel rendering is a distributed rendering strategy that partitions the workload between the geometry processing (transformation and lighting) stage and the rasterization stage. It distinguishes itself from sort-first methods by assigning arbitrary subsets of primitives to geometry processors, transforming them, and then routing the results to rasterizers based on screen-space coverage. Choose this method when high bandwidth is available for data transfer between the geometry processing and rasterization stages.

### [Temporal Division of Uniform Resolution Data](7094-temporal-division-of-uniform-resolution-data.md)
Temporal division of uniform resolution data is a parallelism strategy for time-varying volume rendering where processors are assigned unique groups of time steps rather than spatial partitions of a single volume. It distinguishes itself from spatial decomposition methods by allowing each processor to render complete, independent time steps, significantly reducing preprocessing overhead and simplifying the assembly phase. Choose this method when rendering large time-varying datasets by distributing the temporal workload across multiple processors to maintain smooth animation.

### [Breakable Integrals](10328-breakable-integrals.md)
Breakable integrals are a family of integral functions defined over a domain $[t_1, t_{N+1}]$ that can be decomposed into a sum of products of integrals over individual segments $[t_k, t_{k+1}]$. It distinguishes itself from simple parallel summation by its ability to handle coupled terms where the value at a segment depends on the history of previous segments via product structures, such as transmittance in volume rendering. Choose this method when parallel or distributed computation of the total integral is required by allowing partial results from independent segments to be combined.

### [Hybrid Distributed-Memory Parallel Volume Rendering](11442-hybrid-distributed-memory-parallel-volume-rendering.md)
This method is a distributed-memory parallel volume rendering algorithm that combines object-order and image-order approaches to mitigate load imbalance on unstructured grids. It distinguishes itself from pure object-order methods, which suffer from uneven sample distribution due to camera zoom or mesh heterogeneity, and pure image-order methods, which struggle when tile boundaries cut through dense cell regions, by bounding both the number of cells and samples per processor to maintain scalability. Choose this method when rendering unstructured grids on many-core architectures by introducing partial composites to reduce memory and communication costs.

### [SMT Parallelization with Logical Ray Lists](13634-smt-parallelization-with-logical-ray-lists.md)
This method is a parallelization strategy for Simultaneous Multithreading (SMT) architectures that allows multiple threads to operate within the same processing block to share cache resources. It distinguishes itself from [Ray Compaction](4039-ray-compaction.md), which focuses on data density, or [Manager/Workers Parallel Implementation](6359-manager-workers-parallel-implementation.md), which uses a master-slave hierarchy for general distribution, by structuring data access so threads process neighboring data items within a single block, avoiding synchronization overhead and cache conflicts. Choose this method when solving race conditions and cache trashing on hardware where logical processors share physical execution units and caches.

#### Coalescing Launch Mode
- **Definition:** A launch mode that coalesces input records into batches to reduce workload, providing expansion (many threads spawned for a single input record) but not thread coalescing for SIMD groups [S1, unofficial].
- **Step:** Opportunistically merge input records to reduce workload [S1, unofficial].
- **Parameter:** Merge targets: rectangles before drawing, draw call parameters into draw instance call parameters, or draw leaf records to pass a list of leaves to draw to a mesh node [S1, unofficial].
- **Layout:** Spawns one workgroup for a variable number of input records [S1, unofficial].

#### Distributed Data Parallel Training
- **Definition:** Multi-GPU training using PyTorch DDP with NCCL backend [S2, unofficial].
- **Step:** Initialize distributed process group with NCCL backend: `dist.init_process_group("nccl", rank=rank, world_size=world_size)` [S2, unofficial]. Wrap model in DDP: `model = DDP(model.to(rank), device_ids=[rank])` [S2, unofficial]. Use `DistributedSampler` for data loading to ensure each GPU processes unique data [S2, unofficial]. Synchronize epoch for sampler: `train_loader.sampler.set_epoch(epoch)` [S2, unofficial].
- **Parameter:** Master address is `localhost` and port is `12355` [S2, unofficial]. World size equals number of available CUDA devices: `world_size = torch.cuda.device_count()` [S2, unofficial].
- **Code:** DDP setup and model wrapping [S2, unofficial].

#### Rayon Multicore Parallelism
- **Definition:** Automatic parallelization of CPU rendering tasks using the rayon library, requiring no explicit API calls from the user [S3].
- **Step:** World-voxel lighting baking fans out per column batch [S3]. Sprite passes batch per sprite [S3].
- **Parameter:** RAYON_NUM_THREADS: Environment variable used to bound the thread pool size [S3].
- **Usage:** In the browser, parallelism runs on Web Workers via wasm-bindgen-rayon [S3].

#### Two-phase parallel read
- **Definition:** A parallel I/O algorithm that mitigates non-contiguous disk access by using a subset of processes (aggregators) to read large contiguous blocks from disk, then transferring data to all processes via the network for re-ordering [S4].
- **Step:** Assign a select few processes as aggregators [S4]. These aggregators access the file system and make large-sized contiguous read requests [S4]. Transfer the data read by aggregators to every process over the network for re-ordering into the conventional multidimensional application layout [S4].
- **Layout:** Data is read into a hierarchy of z-buffers (from the IDX format) and then reordered to the conventional multidimensional application layout [S4].
- **Code:** One-sided MPI communication is used: after aggregators finish reading, all processes use MPI get() to gather data directly from the aggregators' remote buffers [S4].
- **Comparison:** Contrasts with the one-phase approach where every process reads data at each HZ level and orders it, causing high non-contiguous access that impedes scalability [S4].

#### MPI Java Wrapper
- **Definition:** Java object providing JNI bindings to MPI functions for distributed rendering communication [S5, unofficial]. Native wrapper for MPI operations used in VDI rendering, providing JNI bindings to MPI functions for distributed rendering [S5, unofficial].
- **Step:** Load native library 'MPIJNIBridge' on initialization [S5, unofficial]. init(args): Initialize MPI environment with command-line arguments [S5, unofficial]. finalizeMPI(): Finalize MPI environment [S5, unofficial]. commRank(): Get rank of calling process [S5, unofficial]. commSize(): Get number of processes in communicator [S5, unofficial]. send(data, dest, tag): Send byte array to destination process with tag [S5, unofficial]. recv(source, tag): Receive byte array from source process with tag [S5, unofficial]. Returns newly allocated byte array [S5, unofficial]. bcast(data, root): Broadcast byte array from root process to all others [S5, unofficial]. Data updated in place on non-root processes [S5, unofficial]. gather(sendbuf, sendcount, recvbuf, recvcount, root): Gather data from all processes to root [S5, unofficial]. Root receives array of byte arrays [S5, unofficial]. Load native library 'vdi_mpi_wrapper' on initialization [S5, unofficial]. Initialize VDI resources for MPI communication with parameters: colorCapacity (max color buffer size in bytes), depthCapacity (max depth buffer size in bytes), prefixCapacity (max prefix buffer size in bytes) [S5, unofficial].

## Background
The family encompasses techniques ranging from distributed memory clusters to GPU thread-level parallelism and deep learning frameworks [G]. Specific implementations include coalescing launch modes for mesh shading [S1, unofficial], multi-GPU training with PyTorch DDP [S2, unofficial], automatic CPU parallelization via rayon [S3], two-phase parallel I/O for simulation datasets [S4], and MPI-based Java wrappers for distributed rendering [S5, unofficial].

## Sources
[S1] Real-Time Rendering of Ultra-Large and Ultra-Detailed Virtual World using Voxels, https://hal.science/tel-05803730v1, fetched 2026-10-26 (unofficial)
[S2] suvadityamuk/NeRF-Experiments, https://github.com/suvadityamuk/NeRF-Experiments, fetched 2026-10-27 (unofficial)
[S3] roxlap-cli 0.32.0, https://docs.rs/crate/roxlap-cli/latest, fetched 2026-10-29
[S4] Fast Multiresolution Reads of Massive Simulation Datasets, https://doi.org/10.1007/978-3-319-07518-1_20, fetched 2026-10-26
[S5] aryaman-gupta/LiV-renderer, https://github.com/aryaman-gupta/LiV-renderer, fetched 2026-10-27 (unofficial)

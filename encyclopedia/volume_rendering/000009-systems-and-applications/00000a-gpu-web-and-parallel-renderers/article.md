# GPU, web and parallel renderers


## Overview
This family encompasses rendering architectures that map volumetric data to perceptible outputs by leveraging parallel hardware (GPUs, multi-core CPUs, clusters) or web-based client-side execution [G]. It is distinguished from [Voxel engines and games](47-voxel-engines-and-games.md) by its focus on general-purpose parallel execution models rather than game-engine-specific optimizations, and from [Film and production rendering](48-film-and-production-rendering.md) by its emphasis on real-time or near-real-time interactivity over offline quality [G].

## Shared principles
The articles in this family share the goal of mapping abstract volumetric data $I(x,y,z)$ to a perceptible output through specific system constraints [G]. Common mechanisms include:
1. **Hardware Acceleration Mapping**: Offloading computationally intensive tasks (ray casting, splatting, sorting) to parallel execution units (GPUs, multi-core CPUs) to achieve real-time or near-real-time performance [G].
2. **Data Structure Optimization**: Storing volumetric data in formats optimized for the target hardware, such as 3D/4D textures for coalesced memory access on GPUs or sparse structures (e.g., OpenVDB) for memory efficiency [G].
3. **Depth Management**: Handling the ordering of contributions for alpha-blended rendering, often requiring GPU-based sorting algorithms (radix sort, linked lists) to ensure correct compositing [G].
4. **Physical-to-Digital Mapping**: In the case of volumetric displays, transforming 3D voxel coordinates into 2D control signals (pixel buffers, SLM patterns) synchronized with mechanical or optical processes to create a physical 3D light field [G].

## Subtopics

### [CPU-Driven Task Spawning](4397-cpu-driven-task-spawning.md)
CPU-driven task spawning is a rendering architecture where the CPU acts as the central governor, deciding when and how GPU tasks are launched, while the GPU executes these work requests as a coprocessor. It solves the problem of coordinating complex volumetric pipelines by centralizing decision-making logic on the CPU, which has access to all system resources. Unlike GPU-driven approaches where the GPU generates its own work, this model treats the GPU as a passive executor, but suffers from high communication latency that creates bottlenecks in pipelines with fine-grain micro-dependencies.

### [Pure client-side renderers](5040-pure-client-side-renderers.md)
Pure client-side renderers execute the entire visualization pipeline locally within the user's browser, requiring only a file server for data retrieval rather than a dedicated rendering backend. This approach tightens the user-visualization loop and reduces server demands, distinguishing it from server-side or hybrid systems that offload computation to remote clusters.

### [CPU Multithreaded Rendering](6052-cpu-multithreaded-rendering.md)
CPU Multithreaded Rendering maps volumetric data to a perceptible output by distributing computational load across multiple cores on a general-purpose processor. It solves the performance bottleneck of sequential volume rendering by decomposing the rendering domain into spatially disjoint work blocks, allowing multiple cores to render pixels or sample cells concurrently. Unlike GPU-based parallel raycasting which relies on hardware-level SIMT execution, this method uses explicit thread management and dynamic work distribution to handle load imbalance.

### [Threaded Chunk Rendering](8234-threaded-chunk-rendering.md)
Threaded Chunk Rendering is a CPU-based parallelization strategy that decomposes a volumetric world into spatial chunks and dispatches their rendering to a managed thread pool. It solves the performance bottleneck of single-threaded volume rendering by allowing multiple chunks to be processed simultaneously, leveraging Z-Buffering to handle overdraw within each chunk. It differs from [CPU Multithreaded Rendering](6052-cpu-multithreaded-rendering.md) by explicitly managing chunk-level granularity and resource pooling, and from [Multi-GPU and Cluster Rendering](10538-multi-gpu-and-cluster-rendering.md) by operating entirely on the CPU without distributed or GPU-accelerated compute pipelines.

### [Multi-GPU and Cluster Rendering](10538-multi-gpu-and-cluster-rendering.md)
Multi-GPU and Cluster Rendering maps volumetric data to a perceptible output by distributing the computational load across multiple graphics processing units (GPUs) or physical nodes to handle datasets and resolutions that exceed the capacity of a single machine. It differs from [CPU Multithreaded Rendering](6052-cpu-multithreaded-rendering.md) and [Threaded Chunk Rendering](8234-threaded-chunk-rendering.md) by offloading the heavy volumetric computations to parallel GPU accelerators or networked clusters rather than relying on CPU cores, and from [Pure client-side renderers](5040-pure-client-side-renderers.md) by utilizing server-side or distributed hardware to manage large-scale data and rendering pipelines [G].

#### Concurrent CUDA Streams for VR
- **Definition**: A VR optimization that concurrently runs CUDA kernels for the left and right eye in multiple streams to better utilize the GPU and mitigate under-utilization caused by imbalanced workloads (varying amounts of splats per tile) [S1]. It overlaps rendering pipelines for left and right eyes in VR using separate, non-blocking CUDA streams to fill GPU utilization gaps [S1].
- **Steps**: Overlap the right eye's tile ID sorting and rasterization stages with the left eye's rasterization stage [S1].
- **Pitfalls**: Imbalanced workloads under-utilize the GPU because the stream waits until the kernel's longest-running thread-blocks are finished [S1]. Do not overlap the left and right eye's sorting stages, as this would require creating separate intermediate sorting buffers, increasing memory usage [S1].
- **Performance**: On the Berlin scene (1.0 M splats), single stream takes 6.3 ms while concurrent streams take 5.2 ms. On the Campus scene (28.6 M splats), single stream takes 16.2 ms while concurrent streams take 13.8 ms [S1].

#### Neuroglancer Multi-channel Rendering
- **Definition**: Uses the same technique as Viv for representing multiple channels on the GPU (accumulation-level intermixing) [S2, unofficial].

## Background
Not given in the sources.

## Sources
[S1] Splatshop: Efficiently Editing Large Gaussian Splat Models, https://doi.org/10.1111/cgf.70214, fetched 2026-10-31
[S2] Skalierbares Webbasiertes Volume Rendering großer biomedizinischer Datensätze, https://doi.org/10.34726/hss.2023.106203, fetched 2026-10-26 (unofficial)

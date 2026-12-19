# GPU, web and parallel renderers


## Overview
This family encompasses rendering architectures that map volumetric data to perceptible outputs by leveraging parallel hardware (GPUs, multi-core CPUs) or distributed networks to overcome the computational limits of sequential processing [G]. It differs from its siblings by focusing on the system-level distribution of work—whether across GPU queues, CPU threads, network nodes, or web clients—rather than the specific mathematical volume rendering algorithm used within those units.

## Shared principles
The articles in this family share the goal of mapping abstract volumetric data $I(x,y,z)$ to a perceptible output through specific system constraints [G]. Common mechanisms include:
1. **Hardware Acceleration Mapping**: Offloading computationally intensive tasks (ray casting, splatting, sorting) to parallel execution units (GPUs, multi-core CPUs) to achieve real-time or near-real-time performance [G].
2. **Data Structure Optimization**: Storing volumetric data in formats optimized for the target hardware, such as 3D/4D textures for coalesced memory access on GPUs or sparse structures (e.g., OpenVDB) for memory efficiency [G].
3. **Depth Management**: Handling the ordering of contributions for alpha-blended rendering, often requiring GPU-based sorting algorithms (radix sort, linked lists) to ensure correct compositing [G].
4. **Physical-to-Digital Mapping**: In the case of volumetric displays, transforming 3D voxel coordinates into 2D control signals (pixel buffers, SLM patterns) synchronized with mechanical or optical processes to create a physical 3D light field [G].

## Subtopics

### [CPU-Driven Task Spawning](4397-cpu-driven-task-spawning.md)
A rendering architecture where the CPU acts as the central governor, deciding when and how GPU tasks are launched, while the GPU executes these work requests as a coprocessor. It solves the problem of coordinating complex volumetric pipelines by centralizing decision-making logic on the CPU, which has access to all system resources. Unlike GPU-driven approaches where the GPU generates its own work, this model treats the GPU as a passive executor, but suffers from high communication latency that creates bottlenecks in pipelines with fine-grain micro-dependencies.

### [Pure client-side renderers](5040-pure-client-side-renderers.md)
Pure client-side renderers visualize volumetric data by executing all rendering computations within the user's web browser, requiring only a file server as a backend to serve the data and application code [G]. This approach contrasts with server-side rendering by reducing server computational demands, though it requires transmitting the entire visualization software and raw volume data to the client in advance [G]. It differs from siblings like [Multi-GPU and Cluster Rendering](10538-multi-gpu-and-cluster-rendering.md) by relying entirely on local hardware resources [G].

### [CPU Multithreaded Rendering](6052-cpu-multithreaded-rendering.md)
CPU Multithreaded Rendering maps volumetric data to a perceptible output by distributing computational load across multiple cores on a general-purpose processor, serving as the primary alternative to GPU-based acceleration. It solves the performance bottleneck of sequential volume rendering by decomposing the rendering domain into spatially disjoint work blocks, allowing multiple cores to render pixels or sample cells concurrently. Unlike GPU-based parallel raycasting which relies on hardware-level SIMT execution, this method uses explicit thread management and dynamic work distribution to handle load imbalance.

### [Threaded Chunk Rendering](8234-threaded-chunk-rendering.md)
Threaded Chunk Rendering is a CPU-based parallelization strategy that decomposes a volumetric world into spatial chunks and dispatches their rendering to a managed thread pool. It solves the performance bottleneck of single-threaded volume rendering by allowing multiple chunks to be processed simultaneously, leveraging Z-Buffering to handle overdraw within each chunk. It differs from [CPU Multithreaded Rendering](6052-cpu-multithreaded-rendering.md) by explicitly managing chunk-level granularity and resource pooling, and from [Multi-GPU and Cluster Rendering](10538-multi-gpu-and-cluster-rendering.md) by operating entirely on the CPU without distributed or GPU-accelerated compute pipelines.

### [Multi-GPU and Cluster Rendering](10538-multi-gpu-and-cluster-rendering.md)
Multi-GPU and Cluster Rendering maps volumetric data to a perceptible output by distributing the computational load across multiple graphics processing units (GPUs) or physical nodes to handle datasets and resolutions that exceed the capacity of a single machine. It differs from [Single Node Multi-GPU/Server Architecture](5165-single-node-multi-gpu-server-architecture.md) by spanning multiple physical machines rather than confining hardware to a single server node, and from [Multi-GPU Load Balancing](1758-multi-gpu-load-balancing.md) by encompassing broader network-based synchronization and task scheduling strategies beyond local context interleaving.

### Concurrent CUDA Streams for VR
A VR optimization that concurrently runs CUDA kernels for the left and right eye in multiple streams to better utilize the GPU and mitigate under-utilization caused by imbalanced workloads (varying amounts of splats per tile) [S1]. Overlapping rendering pipelines for left and right eyes in VR using separate, non-blocking CUDA streams fills GPU utilization gaps caused by imbalanced workloads [S1]. The method overlaps the right eye's tile ID sorting and rasterization stages with the left eye's rasterization stage [S1]. Imbalanced workloads under-utilize the GPU because the stream waits until the kernel's longest-running thread-blocks are finished [S1]. Do not overlap the left and right eye's sorting stages, as this would require creating separate intermediate sorting buffers, increasing memory usage [S1]. On the Berlin scene (1.0 M splats), single stream takes 6.3 ms while concurrent streams take 5.2 ms [S1]. On the Campus scene (28.6 M splats), single stream takes 16.2 ms while concurrent streams take 13.8 ms [S1].

### Neuroglancer Multi-channel Rendering
Uses the same technique as Viv for representing multiple channels on the GPU (accumulation-level intermixing) [S2, unofficial].

## Background
The family encompasses architectures for GPU, web, and parallel rendering [G]. GPU-based parallel execution for volumetric data has been standard since the advent of CUDA and OpenCL [G]. Web-based visualization of large biomed datasets utilizes techniques like accumulation-level intermixing and bricking to manage GPU memory constraints [S2, unofficial]. VR optimization leverages concurrent CUDA streams to overlap left and right eye rendering pipelines, mitigating under-utilization from imbalanced splat workloads [S1].

## Sources
[S1] Splatshop: Efficiently Editing Large Gaussian Splat Models, https://doi.org/10.1111/cgf.70214, fetched 2026-10-31
[S2] Skalierbares Webbasiertes Volume Rendering großer biomedizinischer Datensätze, https://doi.org/10.34726/hss.2023.106203, fetched 2026-10-26 (unofficial)

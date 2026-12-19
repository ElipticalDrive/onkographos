# CPU Multithreaded Rendering

Also called: Multi-core Volume Rendering, Parallel CPU Rendering

## Overview
CPU Multithreaded Rendering maps volumetric data to a perceptible output by distributing computational load across multiple cores on a general-purpose processor, serving as the primary alternative to GPU-based acceleration [S1][S2, unofficial][S4]. It solves the performance bottleneck of sequential volume rendering by decomposing the rendering domain into spatially disjoint work blocks, allowing multiple cores to render pixels or sample cells concurrently [S1]. Unlike GPU-based parallel raycasting which relies on hardware-level SIMT execution, this method uses explicit thread management and dynamic work distribution to handle load imbalance [S1][S4].

## How it works
The method distributes volumetric computation across multiple CPU cores using persistent worker threads, shared sample buffers, and explicit synchronization primitives.

### Inputs and Outputs
*   **Inputs**: Volumetric data (structured or unstructured grids), transfer functions, camera parameters, and scene configuration [S1][S4][S5, unofficial].
*   **Outputs**: A 2D image buffer containing pixel colors and depths, or a sequence of rendered frames [S2, unofficial][S3].

### Data Structures
*   **Shared Sample Buffer**: A contiguous memory region where threads store intermediate samples, indexed by screen-space coordinates $(x, y, z)$ [S4].
*   **Double-Buffer System**: Paired memory regions assigned to separate threads to handle concurrent read/write access during mesh updates [S5, unofficial].
*   **Persistent Thread Pool**: A fixed set of worker threads that sleep when idle to preserve OpenGL context binding across asynchronous operations [S3].

### Steps
1.  **Domain Decomposition**: Split the world or volume into sections for parallel processing [S1]. For unstructured grids, apply a hybrid object/image order approach to prevent load imbalance [S4]. For voxel sets, isolate structures of interest rather than processing the monolithic volume [S2, unofficial].
2.  **Thread Initialization**: Create a fixed pool of worker threads. In persistent models, assign two threads per scene to handle asynchronous operations, allowing threads to sleep when idle to preserve OpenGL context binding [S3].
3.  **Parallel Sampling/Raycasting**: Distribute work units (cells, tiles, or voxel sets) to threads. Threads sample cells or cast rays, storing results in the shared buffer indexed by screen-space coordinates [S4].
4.  **Geometry Processing (Optional)**: In hybrid pipelines, a dedicated geometry thread computes meshes (e.g., Clip-Box meshes) while a rendering thread draws them [S5, unofficial].
5.  **Compositing**: Combine samples along each ray to produce final pixel colors, typically using back-to-front blending [S4]. For voxel sets, composite individual object renderings based on accumulated transparency [S2, unofficial].
6.  **Synchronization**: Swap double-buffers synchronously after geometry updates to handle concurrent access, or use mutexes to protect shared state [S5, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import threading
import queue
import math

def cpu_multithreaded_render(volume_data, camera, num_threads):
    # Shared buffer indexed by screen coordinates (x, y, z)
    height, width = camera.resolution
    shared_buffer = [None] * (height * width)
    buffer_lock = threading.Lock()
    
    # Persistent thread pool
    work_queue = queue.Queue()
    results = []
    results_lock = threading.Lock()
    
    def thread_worker():
        while True:
            task = work_queue.get()
            if task is None:
                break
            # Parallel sampling/raycasting
            samples = []
            for ray in task['rays']:
                # Sample volume along ray
                sample = sample_volume_along_ray(ray, volume_data)
                samples.append(sample)
            
            # Store in shared buffer indexed by screen coordinates
            for i, sample in enumerate(samples):
                x, y, z = task['coords'][i]
                idx = y * width + x
                with buffer_lock:
                    shared_buffer[idx] = sample
            
            # Compositing: combine samples along each ray for final color
            final_color = composite_samples_back_to_front(samples)
            with results_lock:
                results.append(final_color)
            work_queue.task_done()

    # Thread Initialization
    threads = []
    for _ in range(num_threads):
        t = threading.Thread(target=thread_worker)
        t.start()
        threads.append(t)
        
    # Task Distribution
    for tile in task_tiles:
        work_queue.put(tile)
        
    # Wait for completion
    work_queue.join()
    
    # Final Assembly
    final_image = assemble_tiles(results, camera.resolution)
    
    # Cleanup
    for _ in threads:
        work_queue.put(None)
    for t in threads:
        t.join()
        
    return final_image

def sample_volume_along_ray(ray, volume_data):
    # Standard volume sampling step
    # Not given in the sources.
    pass

def composite_samples_back_to_front(samples):
    # Standard compositing step
    # Not given in the sources.
    pass
```

### Parameters
*   **Number of Threads**: Typically matches the number of physical cores. Tested on systems from 1 to 32 cores (Opteron) [S1].
*   **Tile Size**: For image-based rendering, tile size affects load balancing. Screen-based partitioning is used for load balancing [S1][S2, unofficial].
*   **Voxel Set Size**: For voxel-set rendering, performance depends on the size and structure of visualized features, not the total volume size [S2, unofficial].

### Edge Cases and Pitfalls
*   **OpenGL Context Binding**: Creating a new thread for each asynchronous operation causes costly context binding. Use persistent threads per scene [S3].
*   **Load Imbalance**: In unstructured grids, cell sizes vary. Use a hybrid object/image order approach to prevent load imbalance [S4].
*   **Data Races**: Concurrent access to mesh data requires double-buffering or synchronization primitives [S5, unofficial].
*   **Critical Patterns**: In procedural terrain rendering, certain voxel patterns can cause smoothing artifacts. Use search-and-replace filters to detect and reduce these patterns [S5, unofficial].
*   **Stereo Synchronization**: Rendering stereo pairs in parallel requires careful synchronization to avoid frame tearing [S2, unofficial].

## Subtopics

### [Multithreading for Parallelism](14494-multithreading-for-parallelism.md)
Exploits spare CPU cycles by separating compute, sorting, and OpenGL calls into distinct threads. Achieves pipeline parallelism by sorting the next frame while rendering the current one, using screen-based partitioning for load balancing.

### [Shared-Memory Parallel Raycasting (CPU)](16318-shared-memory-parallel-raycasting-cpu.md)
Distributes ray casting and integration across multiple threads in a single process using shared memory. Solves sequential bottlenecks by decomposing the output image into spatially disjoint work blocks. Distinguished from GPU raycasting by explicit thread management (e.g., POSIX threads) and dynamic work queues instead of SIMT.

### Voxel-set rendering
A software-based approach that renders sets of voxels representing structures of interest, rather than the entire monolithic volume [S2, unofficial]. Performance depends on feature size/structure, not total volume size [S2, unofficial]. Supports stereo pairs in parallel via multi-threading [S2, unofficial]. Achieves up to 35 fps on a single CPU for 256^3 medical datasets [S2, unofficial].

### Multi-threaded Scene Management with Persistent OpenGL Contexts
A threading strategy for managing multiple scenes and asynchronous rendering [S3]. Minimizes OpenGL context binding cost by using persistent threads per scene [S3]. Each scene has two persistent threads (one for user context, one for internal context) that fall asleep when idle [S3]. Avoids creating new threads per operation [S3].

### Many-Core Sampler (EAVL)
A many-core sampler where cells are sampled in parallel using multi-threading [S4]. Samples are stored in a shared buffer indexed by screen coordinates [S4]. Adapted for distributed systems from a single-node implementation by Larsen et al. [S4].

### Two-Thread Implementation
A specific implementation using two threads: one for geometry processing (computing Clip-Box mesh) and one for rendering [S5, unofficial]. Uses double-buffering to handle concurrent use of mesh data [S5, unofficial]. Buffers are swapped synchronously after updates [S5, unofficial].

## Operating characteristics
*   **Time Complexity**: Scales linearly with workload divided by thread count, tested up to 32 cores (Opteron) [S1].
*   **Memory Complexity**: Not given in the sources.
*   **Measured Performance**: Up to 35 fps on a single CPU for 256^3 medical datasets using voxel-set rendering [S2, unofficial].
*   **Strengths**: Leverages multi-core CPUs without specialized hardware, supports object-aware rendering and stereo pairs [S2, unofficial][S4].
*   **Limitations**: Lower throughput than GPUs for massive parallelism, context binding overhead, load imbalance on unstructured grids [S3][S4].
*   **When to Use**: Object-aware rendering, stereo pairs, or when GPU access is unavailable [S2, unofficial][S4].
*   **When Not to Use**: Real-time rendering of very large volumes requiring maximum parallel throughput [S1].

## Background
CPU multithreaded rendering has evolved as a software-based alternative to hardware-accelerated rendering [S1]. Early implementations focused on splitting the world into sections for parallel rendering [S1]. The Voxel-set rendering approach was developed to improve performance by focusing on structures of interest [S2, unofficial]. The Many-Core Sampler (EAVL) was implemented by Larsen et al. and adapted for distributed systems [S4]. The Two-Thread Implementation was developed for visualizing large procedural volumetric terrains using nested Clip-Boxes [S5, unofficial].

## Sources
[S1] Voxel Game Engine, http://voxelgames.com/, fetched 2026-10-27
[S2] Distributed Software-Based Volume Visualization in a Virtual Environment, https://doi.org/10.2312/egve/ipt_egve2005/129-140, fetched 2026-10-26 (unofficial)
[S3] The VRE volume rendering engine, https://doi.org/10.1145/1925059.1925072, fetched 2026-11-05
[S4] A Scalable Hybrid Scheme for Ray-Casting of Unstructured Volume Data, https://doi.org/10.1109/tvcg.2018.2833113, fetched 2026-10-24
[S5] Visualizing Large Procedural Volumetric Terrains Using Nested Clip-Boxes, https://waseda.repo.nii.ac.jp/records/19543, fetched 2026-10-26 (unofficial)

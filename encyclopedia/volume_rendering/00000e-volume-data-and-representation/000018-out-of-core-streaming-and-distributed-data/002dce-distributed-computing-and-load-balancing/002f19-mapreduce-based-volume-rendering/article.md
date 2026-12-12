# MapReduce-based Volume Rendering

Also called: Distributed Multi-GPU Volume Rendering, GPU MapReduce library, GPU MapReduce volume renderer, MapReduce Volume Rendering, MapReduce-based parallel volume rendering, Multi-GPU MapReduce Volume Rendering, Multi-GPU Volume Rendering using MapReduce

## Overview
MapReduce-based Volume Rendering is a distributed parallel volume rendering method that utilizes a modified MapReduce programming model to stream large volumetric datasets across a cluster of GPUs [S1][S2, unofficial]. It solves the problem of rendering massive volumes that exceed single-GPU memory by partitioning the data into bricks and processing them in an embarrassingly parallel Map phase, followed by a global Sort and Reduce phase to composite ray fragments into final pixels [S1][S2, unofficial]. It is distinguished from sibling methods like [Scalable Distributed Volume Rendering (SDVR)](863-scalable-distributed-volume-rendering-sdvr.md) and [MPI Volume Rendering (1D/2D Decomposition)](2249-mpi-volume-rendering-1d-2d-decomposition.md) by its explicit use of the MapReduce abstraction (Map, Partition, Sort, Reduce) and its strategy of streaming ray fragments rather than compositing partial images or swapping buffers [S1][S2, unofficial].

## How it works
The method partitions the volume rendering pipeline into four distinct stages: Map, Partition, Sort, and Reduce [S1][S2, unofficial]. Partial reduce/combine stages are omitted as they do not increase performance for this specific formulation [S1][S2, unofficial].

### Inputs and Outputs
*   **Input**: A large volumetric dataset stored on disk, partitioned into bricks (Chunks) [S1][S2, unofficial].
*   **Output**: A final composited 2D image [S1][S2, unofficial].
*   **Intermediate Data**: Ray fragments (key-value pairs) generated during the Map phase and sorted during the Sort phase [S1][S2, unofficial].

### Data Structures
*   **Chunk**: A brick of volume data. It requests GPU memory for its volume samples [S1][S2, unofficial].
*   **Key**: A 4-byte integer representing the pixel index. Calculated as:
    $$ Key = y_{pixel} \times Width_{image} + x_{pixel} $$
    Where $x_{pixel}$ and $y_{pixel}$ are the pixel coordinates and $Width_{image}$ is the final image width [S1][S2, unofficial].
*   **Value**: A ray fragment containing color, opacity, and depth. Values are homogeneous in size and computed in GPU local memory [S1][S2, unofficial].
*   **Volume Storage**: Volume data is stored in a 3D texture with 4-byte floating-point samples to leverage hardware texture caches and filtering units [S1][S2, unofficial].

### Numbered Steps

1.  **Mapper Initialization**: The Mapper allocates static GPU data, such as the view matrix. This occurs at the beginning of the process and does not require asynchronous handling [S1].
2.  **Map Stage (Ray Casting)**:
    *   A Chunk is streamed to a GPU Mapper. Volume data is copied synchronously to the GPU (required for CUDA 3D textures) [S1][S2, unofficial].
    *   A CUDA kernel is executed. The kernel uses a 2D grid of 2D blocks, where each block is $16 \times 16$ threads [S1][S2, unofficial]. The grid size matches the sub-image size onto which the chunk projects [S1][S2, unofficial].
    *   Each thread casts a ray. Rays are intersected against the Chunk's bounding box; non-intersecting rays are discarded [S1][S2, unofficial].
    *   For intersecting rays, non-adaptive trilinear sampling is used. Rays advance through the chunk at fixed increments until exit [S1].
    *   Early ray termination is applied [S1][S2, unofficial].
    *   Front-to-back compositing is performed using a texture-based 1D transfer function to determine the final color and opacity of the ray fragment [S1][S2, unofficial].
    *   Every GPU thread must emit a key-value pair. If a thread computes a useless pair (e.g., no intersection), it emits a placeholder that is later discarded [S1].
    *   Ray fragments are sent asynchronously to the Partition stage once enough pairs are generated [S1][S2, unofficial].
3.  **Partition Stage**:
    *   Key-value pairs are distributed to Reducer processes based on the Key [S1][S2, unofficial].
    *   Distribution is per-pixel round-robin. The target Reducer is determined by:
        $$ ReducerID = Key \pmod{Y} $$
        Where $Y$ is the number of nodes/reducers [S1].
    *   This method is empirically the highest-performing distribution strategy [S1][S2, unofficial].
4.  **Sort Stage**:
    *   After all Mappers finish and data is routed, a specialized counting sort is performed [S1][S2, unofficial].
    *   The sort runs in $\Theta(n)$ time, where $n$ is the number of key-value pairs [S2, unofficial].
    *   The library utilizes knowledge of the minimum and maximum keys for each node to optimize the sort [S1][S2, unofficial].
    *   The sort compacts all like keys and arranges their respective values together [S1][S2, unofficial].
    *   The sort can be executed on the CPU or GPU depending on the data volume [S1][S2, unofficial].
5.  **Reduce Stage (Compositing)**:
    *   Reducers iterate through the sorted data to composite ray fragments for a single pixel [S1][S2, unofficial].
    *   All ray fragments for a given pixel are sorted in ascending depth order [S1].
    *   Fragments are composited and blended against the background color using front-to-back compositing [S1][S2, unofficial].
    *   Reducers execute on the CPU or GPU. Empirically, CPU compositing is quicker due to the overhead of sorting ray fragments on the GPU, though GPU compositing may become efficient with hundreds or thousands of GPUs [S1][S2, unofficial].
6.  **Image Stitching**: A separate phase where final pixels are assembled. This happens in parallel and requires copying data from the GPU [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def mapper_init():
    # Allocate static GPU data (e.g., view matrix)
    gpu_alloc_static_data()

def mapper_execute(chunk, view_matrix, transfer_func):
    fragments = []
    # Grid matches sub-image size, blocks are 16x16
    for y in range(0, chunk.image_height, 16):
        for x in range(0, chunk.image_width, 16):
            for dy in range(16):
                for dx in range(16):
                    px = x + dx
                    py = y + dy
                    # Compute ray origin and direction for pixel
                    ray_o, ray_d = compute_ray(px, py, view_matrix)
                    # Intersect with chunk bounding box
                    t_min, t_max = intersect_bbox(ray_o, ray_d, chunk.bbox)
                    if t_min > t_max:
                        # Emit placeholder for non-intersecting rays
                        key = py * chunk.final_image_width + px
                        fragments.append((key, (0.0, 0.0, 0.0), 0.0, 0.0))
                        continue
                    
                    t = t_min
                    step = chunk.step_size
                    accum_color = (0.0, 0.0, 0.0)
                    accum_alpha = 0.0
                    
                    while t < t_max:
                        # Sample volume at current position
                        sample = trilinear_sample(chunk.texture, ray_o + ray_d * t)
                        color, alpha = transfer_func(sample)
                        
                        # Front-to-back compositing
                        new_color = accum_color * (1.0 - alpha) + color * alpha
                        new_alpha = accum_alpha + alpha * (1.0 - accum_alpha)
                        accum_color = new_color
                        accum_alpha = new_alpha
                        
                        if accum_alpha >= 1.0:
                            break
                        t += step
                        
                    key = py * chunk.final_image_width + px
                    fragments.append((key, accum_color, accum_alpha, t))
    return fragments

def partition(fragments, num_nodes):
    partitioned_data = {}
    for frag in fragments:
        key = frag[0]
        reducer_id = key % num_nodes
        if reducer_id not in partitioned_data:
            partitioned_data[reducer_id] = []
        partitioned_data[reducer_id].append(frag)
    return partitioned_data

def sort(partitioned_data):
    sorted_data = {}
    for reducer_id, frags in partitioned_data.items():
        # Counting sort runs in O(n) time
        sorted_frags = counting_sort(frags, key_extractor=lambda f: f[0])
        sorted_data[reducer_id] = sorted_frags
    return sorted_data

def reduce(sorted_data, background_color):
    final_image = {}
    for reducer_id, frags in sorted_data.items():
        pixel_groups = group_by_key(frags)
        for pixel_key, pixel_frags in pixel_groups.items():
            # Ascending-depth sort
            pixel_frags.sort(key=lambda f: f[3])
            
            accum_color = (0.0, 0.0, 0.0)
            accum_alpha = 0.0
            
            for frag in pixel_frags:
                color, alpha, depth = frag[1], frag[2], frag[3]
                # Front-to-back compositing
                new_color = accum_color * (1.0 - alpha) + color * alpha
                new_alpha = accum_alpha + alpha * (1.0 - accum_alpha)
                accum_color = new_color
                accum_alpha = new_alpha
                if accum_alpha >= 1.0:
                    break
            
            # Blend against background
            final_color = accum_color + background_color * (1.0 - accum_alpha)
            final_image[pixel_key] = final_color
    return final_image
```

### Parameters and Typical Values
*   **Block Size**: $16 \times 16$ threads per block in the CUDA kernel [S1][S2, unofficial].
*   **Key Type**: 4-byte integer [S1][S2, unofficial].
*   **Volume Sample Type**: 4-byte floating-point [S1][S2, unofficial].
*   **Image Resolution**: Benchmarks often use $512 \times 512$ pixels [S1][S2, unofficial].
*   **Volume Resolution**: Tested up to $1024^3$ [S1][S2, unofficial].
*   **GPU Count**: Demonstrated with 8 to 32 GPUs [S1][S2, unofficial].

### Edge Cases and Pitfalls
*   **GPU Memory Constraint**: Any single Map (ray casting) task must fit in the GPU's main memory. Large volumes must be bricked and mapped in stages [S1].
*   **GPU Memory Constraint**: Any single Reduce (compositing of a single pixel) task must completely reside in the GPU's main memory if executed on GPU [S1].
*   **Synchronous Copy Requirement**: CUDA 3D textures require synchronous memory copies for volume data loading. Asynchronous copies cannot be used [S1][S2, unofficial].
*   **Memory Allocation Overhead**: GPU memory allocation/deallocation functions are implicitly synchronous and have high overhead; they are omitted from staging functions [S1][S2, unofficial].
*   **Key Existence Probability**: If a key $X$ exists, all keys $0 \le X$ have a high probability of existing. This allows for efficient binning but assumes dense pixel coverage [S1].
*   **Placeholder Emission**: Every GPU thread must emit a key-value pair. Useless pairs must emit placeholders that are later discarded, adding overhead [S1].
*   **Network vs. Memory Speed**: Network transmission time is several orders of magnitude higher than GPU-to-CPU transfer time. The worst-case communication load is $Y-1$ requests of size $\text{sizeof(Ray Fragment)} \times O(BX/Y)$ per node, where $Y$ is nodes, $B$ is bricks, and $X$ is pixels [S1].

## Subtopics

### Direct-Send Compositing
A strategy where ray fragments are sent directly to reducers for compositing, allowing overlap of communication and computation. It fits the MapReduce model better than swap compositing [S1].

### In-Core vs. Out-of-Core
The renderer supports both. In-core is faster if GPUs fit the volume. Out-of-core is still faster than CPU-based out-of-core renderers [S1].

## Operating characteristics
*   **Time Complexity**: The Sort stage runs in $\Theta(n)$ time, where $n$ is the number of key-value pairs [S2, unofficial].
*   **Ray Fragment Bounds**: For an image of $X$ pixels, $Y$ nodes, and $B$ bricks, the lower bound on generated ray fragments is $O(X)$ and the loose upper bound is $O(BX)$ [S1][S2, unofficial].
*   **Performance Metrics**:
    *   **VPS (Voxels Per Second)**: Illustrates the performance of the software, and also the PCI-e bus and memory system of the GPU [S1].
    *   **Runtime**: Inversely correlated to frame rate [S1].
    *   **Parallel Efficiency**: Measures scalability; goal is to double GPUs and achieve nearly double performance [S1].
*   **Measured Performance**:
    *   Rendering a $1024^3$ floating-point volume takes under one second using 8 GPUs [S2, unofficial].
    *   Using 16 GPUs on 4 nodes, the renderer achieves more than double the rate of ParaView (346M VPS) which used 512 processes on 256 nodes [S1].
    *   Loading a $64^3$ brick from disk takes ~20 ms; transferring to GPU takes <0.2 ms (<1% overhead) [S1][S2, unofficial].
    *   GPU-to-CPU transfer of ray fragments takes <2 ms [S1][S2, unofficial].
*   **Strengths**:
    *   Modular design allows easy swapping of sampling/compositing techniques [S1].
    *   Eliminates need for custom I/O algorithms; streams data [S2, unofficial].
    *   High performance due to VRAM speed (>10x CPU DRAM) and texture units [S1].
*   **Limitations**:
    *   Does not provide fault tolerance, advanced scheduling, or distributed file system [S2, unofficial].
    *   Partial reduce/combine does not improve performance for this formulation [S1][S2, unofficial].
    *   CPU compositing is empirically faster than GPU compositing for typical fragment counts due to sort overhead [S1][S2, unofficial].
*   **When to Use**: Interactive visualization of large-scale volumetric data, especially when leveraging multi-GPU clusters and streaming data [S2, unofficial].
*   **When Not to Use**: When fault tolerance is required, or when the number of bricks is not close (within a factor of four) to the number of GPUs, as performance degrades [S1].

## Background
The method was introduced by Jeff A. Stuart, Cheng-Kai Chen, Kwan-Liu Ma, and John D. Owens in 2010 [S1][S2, unofficial]. It was implemented on the Accelerator Cluster (AC) at the National Center for Supercomputing Applications (NCSA) using NVIDIA Tesla C1090 GPUs, Linux 2.6, CUDA 3.0, and QDR Infiniband [S1][S2, unofficial]. The work addresses the gap in existing MapReduce libraries which lacked GPU support, providing a specialized library for multi-GPU volume rendering [S2, unofficial].

## Sources
[S1] Multi-GPU Volume Rendering using MapReduce, https://aiichironakano.github.io/cs653/Stuart-MultiGPU-rendering-HPDC10.pdf, fetched 2026-10-26
[S2] (PDF) Multi-GPU volume rendering using MapReduce - ResearchGate, https://www.researchgate.net/publication/202260516_Multi-GPU_volume_rendering_using_MapReduce, fetched 2026-10-31 (unofficial)

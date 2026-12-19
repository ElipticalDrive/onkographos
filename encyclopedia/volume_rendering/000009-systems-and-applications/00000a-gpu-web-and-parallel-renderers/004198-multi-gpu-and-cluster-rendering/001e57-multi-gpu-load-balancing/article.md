# Multi-GPU Load Balancing

Also called: Multi-Context GPU Rendering, Multi-GPU Rendering

## Overview
Multi-GPU Load Balancing splits volumetric data and rendering tasks across multiple graphics processing units (GPUs) to accelerate large dataset rendering [S1, S2]. It differs from [Single Node Multi-GPU/Server Architecture](5165-single-node-multi-gpu-server-architecture.md) by focusing on algorithmic data distribution (e.g., interleaved coefficients) and context synchronization rather than hardware topology [S1]. It differs from [Node-Local Support Guard](16415-node-local-support-guard.md) by actively managing workload splits and result combination [S1].

## How it works
### Inputs and Outputs
- **Inputs**: Large volumetric dataset (e.g., wavelet-based or octree representation), number of available GPUs ($N$) [S1, S2].
- **Outputs**: A single composite image combining contributions from all GPUs [S1, S2].

### Data Structures
1. **Voxel Coefficients**: For wavelet-based rendering, the sorted array of voxels is split [S1].
   - **Layout**: Detail coefficients and histogram for each pyramid level [S1].
   - **Splitting Strategy**: Interleaved distribution [S1]. For two GPUs, GPU 0 receives coefficients at indices $0, 2, 4, \dots$ and GPU 1 receives $1, 3, 5, \dots$ for each pyramid level [S1]. This ensures better load division during progressive refinement compared to a simple middle split [S1].
2. **Intermediate Image**:
   - **Format**: `GL_UNSIGNED_INT_8_8_8_8` (32-bit unsigned integer, 8 bits per channel RGBA) is preferred for CPU transfer to minimize bandwidth overhead [S1].
   - **Size**: Resolution of the viewport [S1].

### Steps (Multi-Context Interleaving Method)
1. **Context Creation**: Create a GL context on each X-screen for multiple NVIDIA cards [S1].
2. **Data Distribution**: Split the sorted array of voxels equally by interleaving detail coefficients and histogram for each pyramid level [S1].
3. **Rendering Loop (Per Frame)**:
   a. Switch rendering context to GPU 0 [S1].
   b. Render the volume subset assigned to GPU 0 [S1].
   c. Read the resulting image from GPU 0 using `glReadPixels` into system memory (CPU) [S1].
   d. Switch rendering context to GPU 1 [S1].
   e. Render the volume subset assigned to GPU 1 [S1].
   f. Read the resulting image from GPU 1 using `glReadPixels` into system memory [S1].
4. **Combination**: Combine the two images on the CPU using a pixel-wise maximum operator (for Maximum Intensity Projection, MIP) [S1].
   - Formula: $I_{final}(x,y) = \max(I_{GPU0}(x,y), I_{GPU1}(x,y))$ [S1].
5. **Display**: Display the combined image. The second GPU does not need to be connected to a monitor if results are combined in memory [S1].

### Steps (Sort-First Distributed Method)
1. **Cost Calculation**: Calculate render costs per pixel for the current view [S2].
2. **Dynamic Balancing**: Distribute the rendering workload between nodes/GPUs based on the calculated costs [S2].
3. **Rendering**: Each GPU renders its assigned portion, supporting features like early ray termination and volume shadowing [S2].
4. **Aggregation**: Results are aggregated across nodes [S2].

### Parameters
- **Pixel Format**: `GL_UNSIGNED_INT_8_8_8_8` for intermediate transfers [S1].
- **Splitting**: Interleaved coefficients are preferred over contiguous blocks [S1].

### Edge Cases and Pitfalls
- **Data Shuffling**: No extension exists for direct data shuffling between cards. Intermediate results must pass through the CPU using `glReadPixels` on one context and `glDrawPixels` on the other [S1].
- **Multi-threading**: Using separate threads for rendering loops for multiple contexts does not yield performance gains. The algorithm is GPU-bound, and CPU synchronization overhead outweighs the tiny load of queuing commands [S1].
- **Progressive Refinement**: Splitting coefficients in the middle (contiguous blocks) leads to unbalanced loads during progressive refinement. Interleaving mitigates this [S1].

### Pseudocode (Multi-Context Interleaving)
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def interleave_even_odd(data):
    """Split data into even and odd indices for interleaved distribution."""
    return data[0::2], data[1::2]

def gl_read_pixels(width, height, format):
    """Read rendered image from GPU to CPU memory. Format: GL_UNSIGNED_INT_8_8_8_8 [S1]."""
    # Implementation-specific: bind OpenGL context and call glReadPixels [S1]
    return [0] * (width * height)

def gl_draw_pixels(image, x, y):
    """Draw image to GPU context. [S1]"""
    # Implementation-specific: bind OpenGL context and call glDrawPixels [S1]
    pass

def render_multi_gpu_interleaved(gpu_contexts, volume_data, viewport_size):
    width, height = viewport_size
    # 1. Data Distribution: Interleave coefficients for progressive refinement [S1]
    data_gpu0, data_gpu1 = interleave_even_odd(volume_data)

    # 2. Rendering Loop (one switch per frame)
    for frame in range(num_frames):
        # Render GPU 0
        # Implementation-specific: bind OpenGL context to GPU X-screen [S1]
        upload_data(data_gpu0)
        execute_ray_cast()
        img_gpu0 = gl_read_pixels(width, height, 0x8035)

        # Render GPU 1
        # Implementation-specific: bind OpenGL context to GPU X-screen [S1]
        upload_data(data_gpu1)
        execute_ray_cast()
        img_gpu1 = gl_read_pixels(width, height, 0x8035)

        # 3. Combine
        img_final = [max(a, b) for a, b in zip(img_gpu0, img_gpu1)]
        present_image(img_final)
```

## Subtopics

### [Parallel streaming model with GPU-CPU matching](9376-parallel-streaming-model-with-gpu-cpu-matching.md)
This method defines a hardware mapping and concurrency model for multi-GPU rendering systems, ensuring that communication, CPU/GPU data transfers, disk access, and GPU kernel execution occur concurrently. It matches each GPU to a CPU core as part of a parallel streaming model to support multiple GPUs per node.

### Sort-First Distributed Rendering
A parallel rendering technique using multiple GPUs where render costs per pixel are used for dynamic load balancing between nodes [S2]. It calculates render costs per pixel, dynamically balances load between nodes based on these costs, and supports early ray termination and volume shadowing [S2].

## Operating characteristics
- **Time Complexity**: Dominated by the GPU rendering time [S1].
- **CPU Overhead**: Minimal but present due to `glReadPixels` and combination [S1].
- **Memory Complexity**: Scales linearly with the number of GPUs as data is split [S1].
- **Performance**: Achieves "almost optimal speedup" for large volumes when using interleaved splitting [S1].
- **Limitations**:
  - **Bandwidth Bottleneck**: The requirement to pass intermediate results through the CPU (`glReadPixels` → CPU → `glDrawPixels`) creates a significant bottleneck, as no direct GPU-to-GPU data transfer extension is available [S1].
  - **GPU-Bound**: Multi-threading the CPU side provides no benefit because the CPU is not the bottleneck; it only queues commands [S1].
- **When to Use**: When rendering large volumes that exceed single-GPU memory or compute capacity, and direct GPU-to-GPU communication is unavailable [S1].
- **When Not to Use**: When the workload is CPU-bound or when low-latency direct GPU communication is required [S1].

## Background
The method was developed for multiresolution MIP rendering of large volumetric data on graphics hardware [S1]. It leverages NVIDIA driver support for multiple cards on a single X-server with multiple screens [S1]. The approach was evaluated in the context of EuroVis 2007 [S1].

## Sources
[S1] Multiresolution MIP Rendering of Large Volumetric Data Accelerated on Graphics Hardware, https://doi.org/10.2312/vissym/eurovis07/243-250, fetched 2026-10-26
[S2] State-of-the-Art in GPU-Based Large-Scale Volume Visualization, https://vcg.seas.harvard.edu/publications/20150513-stateof-the-art-in-gpu-based-large-scale-volume-visualization/paper, fetched 2026-10-24

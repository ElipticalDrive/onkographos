# GPU-accelerated ray casting

Also called: CUDA Raycasting Kernel, GPU raycasting algorithm, CUDA Grid/Block Raycasting, Many-Core GPU Implementation

## Overview
GPU-accelerated ray casting is a direct volume rendering method that offloads ray traversal and front-to-back compositing to a graphics processing unit (GPU) to achieve real-time frame rates [S2]. It is an embarrassingly parallel standard image-order approach that supports many performance and quality enhancements [S4, unofficial]. Each individual CUDA thread performs raycasting for a single pixel [S3, unofficial]. It builds on [CUDA GPU Implementation](13016-cuda-gpu-implementation.md) by mapping the image grid to CUDA thread blocks [S3, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A 3D volumetric data set $V$, a camera view (eye point, direction), and a transfer function mapping scalar values to color and opacity [G].
- Output: A 2D image of resolution $W \times H$ [G].

**Data Structures:**
- **Thread Block Layout:** The image is treated as a 2D CUDA grid divided into thread blocks [S3, unofficial]. An $M \times N$ thread block corresponds to an $M \times N$ pixel image tile [S3, unofficial].
- **Memory Layout:** The source volume $S$ can be stored in array-order or Z-order [S3, unofficial].
    - Array-order: $S[i, j, k]$ is at memory location $i + j \cdot xsize + k \cdot xsize \cdot ysize$ [S3, unofficial].
    - Z-order: A 1D layout of a $2^n$ tree where nearby index space points are nearby in physical memory, computed via the formulation by Pascucci and Frank [S3, unofficial].

**Steps:**
1. **Ray-Bounding Box Intersection:** Calculate the entry ($p_{in}$) and exit ($p_{out}$) points of the ray intersecting the volume bounding box by rendering the bounding box twice: once culling front faces and once culling back faces [S2].
2. **Thread Assignment:** The CUDA runtime dynamically schedules thread blocks, assigning up to eight blocks at a time to each of the GPU’s multiprocessors [S3, unofficial].
3. **Ray Marching:** Each individual CUDA thread performs raycasting for a single pixel [S3, unofficial].
4. **Resampling and Compositing:** Perform resampling and compositing on the shader to reduce running time [S2].
5. **Optimizations:** The method uses parallelization, empty space skipping, early ray termination, and pre-integration for quality [S1].

**Formulas:**
- Front-to-back compositing: $C_{out} = C_{in} + (1 - \alpha_{in}) \alpha_{sample} C_{sample}$ and $\alpha_{out} = \alpha_{in} + (1 - \alpha_{in}) \alpha_{sample}$, where $C$ is color, $\alpha$ is opacity, and subscript $sample$ denotes the current voxel [G].
- Ray-bounding box intersection: Standard slab method computing $t_{min}$ and $t_{max}$ along each axis [G].

**Parameters:**
- **CUDA Version:** 3.2 compiler and runtime [S3, unofficial].
- **NVIDIA Driver:** Version 270.41.19 [S3, unofficial].
- **Compute Capability:** Targeted at 2.0 (Fermi-series) for additional optimizations [S3, unofficial].
- **Shared Memory:** Configured to be used as L1 cache for global memory requests [S3, unofficial].
- **ECC Support:** Enabled [S3, unofficial].

**Edge Cases and Pitfalls:**
- **Memory Latency:** The GPU uses hardware context switches between blocks within a multiprocessor to hide memory latency [S3, unofficial].
- **Data Size Scaling:** Computational complexity for tri-linear interpolation and compositing is approximately constant regardless of data set size increase for the same viewpoint [S2]. Processing time shows a slowly wavelike rising trend as data set size increases due to increased RAM/graphics card memory addressing time and varying computing resources [S2].
- **Performance Variance:** Final speed is dependent on the nature of volumetric data and classification settings [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def gpu_ray_cast_kernel(thread_id, block_id, block_dims, image_dims, volume_data, transfer_function, camera, bbox, steps_per_ray, framebuffer):
    block_w, block_h = block_dims
    img_w, img_h = image_dims
    px = block_id.x * block_w + thread_id.x
    py = block_id.y * block_h + thread_id.y

    if px >= img_w or py >= img_h:
        return

    ray_origin = camera.eye
    ray_direction = normalize(camera.unproject(px, py))

    t_min, t_max = ray_aabb_intersect(ray_origin, ray_direction, bbox)
    if t_max < 0 or t_min > t_max:
        framebuffer[py * img_w + px] = (0.0, 0.0, 0.0, 0.0)
        return

    p_in = ray_origin + ray_direction * t_min
    p_out = ray_origin + ray_direction * t_max
    ray_length = distance(p_in, p_out)
    step_size = ray_length / steps_per_ray

    acc_color = (0.0, 0.0, 0.0)
    acc_alpha = 0.0
    t = 0.0

    while t < ray_length:
        current_pos = ray_origin + ray_direction * t
        scalar = sample_volume(volume_data, current_pos)
        color, opacity = apply_transfer_function(scalar, transfer_function)

        if acc_alpha >= 1.0:
            break

        acc_color, acc_alpha = composite(acc_color, acc_alpha, color, opacity)
        t += step_size

    framebuffer[py * img_w + px] = (acc_color[0], acc_color[1], acc_color[2], acc_alpha)

def ray_aabb_intersect(origin, direction, bbox):
    t_min = -float('inf')
    t_max = float('inf')
    for i in range(3):
        if direction[i] == 0:
            if origin[i] < bbox.min[i] or origin[i] > bbox.max[i]:
                return -1.0, -1.0
        else:
            t1 = (bbox.min[i] - origin[i]) / direction[i]
            t2 = (bbox.max[i] - origin[i]) / direction[i]
            if t1 > t2: t1, t2 = t2, t1
            t_min = max(t_min, t1)
            t_max = min(t_max, t2)
    if t_max < t_min:
        return -1.0, -1.0
    return t_min, t_max

def sample_volume(data, pos):
    # [G] Tri-linear interpolation from 3D texture with bounds clamping
    ix, iy, iz = pos
    x0, y0, z0 = int(ix), int(iy), int(iz)
    x1, y1, z1 = x0 + 1, y0 + 1, z0 + 1
    x0 = max(0, min(x0, data.shape[0] - 2))
    y0 = max(0, min(y0, data.shape[1] - 2))
    z0 = max(0, min(z0, data.shape[2] - 2))
    x1 = min(x0 + 1, data.shape[0] - 1)
    y1 = min(y0 + 1, data.shape[1] - 1)
    z1 = min(z0 + 1, data.shape[2] - 1)
    dx, dy, dz = ix - x0, iy - y0, iz - z0
    v000 = data[x0, y0, z0]
    v100 = data[x1, y0, z0]
    v010 = data[x0, y1, z0]
    v110 = data[x1, y1, z0]
    v001 = data[x0, y0, z1]
    v101 = data[x1, y0, z1]
    v011 = data[x0, y1, z1]
    v111 = data[x1, y1, z1]
    c00 = v000 + dx * (v100 - v000)
    c10 = v010 + dx * (v110 - v010)
    c01 = v001 + dx * (v101 - v001)
    c11 = v011 + dx * (v111 - v011)
    c0 = c00 + dy * (c10 - c00)
    c1 = c01 + dy * (c11 - c01)
    return c0 + dz * (c1 - c0)

def apply_transfer_function(scalar, tf):
    # [G] Lookup color and opacity from transfer function
    return (0.0, 0.0, 0.0), 0.0

def composite(acc_color, acc_alpha, color, opacity):
    new_alpha = acc_alpha + (1.0 - acc_alpha) * opacity
    new_color = (
        acc_color[0] + (1.0 - acc_alpha) * opacity * color[0],
        acc_color[1] + (1.0 - acc_alpha) * opacity * color[1],
        acc_color[2] + (1.0 - acc_alpha) * opacity * color[2]
    )
    return new_color, new_alpha

def normalize(v):
    length = sqrt(v[0]**2 + v[1]**2 + v[2]**2)
    return (v[0]/length, v[1]/length, v[2]/length)

def distance(a, b):
    return sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2 + (a[2]-b[2])**2)
```

## Subtopics

### [GPU Ray Casting Pipeline](14281-gpu-ray-casting-pipeline.md)
The foundational hardware-accelerated method defining the data flow between CPU-side texture preparation and GPU-side ray execution. Chosen when explicit pipeline control is needed for real-time displays like HTC Vive.

### [GPU Direct Volume Rendering with Anisotropic Shading](16499-gpu-direct-volume-rendering-with-anisotropic-shading.md)
Enhances visual quality by applying anisotropic shading models (Ward or Lafortune BRDFs) using precomputed covariance matrices. Chosen when surface orientation and anisotropy are critical.

### [GPU-Based Ray-Casting for AMR](17572-gpu-based-ray-casting-for-amr.md)
Supports Adaptive Mesh Refinement (AMR) data with wavelength-dependent absorption. Chosen for complex light models and higher quality compared to slicing-based approaches.

## Operating characteristics
- **Time Complexity:** The computational complexity for tri-linear interpolation and compositing is approximately constant regardless of data set size increase, as the number of resampling points does not grow with data set size for the same viewpoint [S2].
- **Performance:** In experiments with a $101 \times 101 \times 250$ seismic data volume at 10 viewpoints (50 trials each, removing max/min), the GPU average time was 14.9947 ms (range [14.1886, 15.7046]), compared to a CPU average of 9486.24 ms (range [9250.04, 9737.42]) [S2].
- **Scaling:** When the data set size increased ten times (increment $10 \times 28 \times 25$) at the same viewpoint, both GPU and CPU processing times showed a slowly wavelike rising trend due to increased memory addressing time and varying computing resources, despite constant computational complexity for interpolation and compositing [S2].
- **Strengths:** The algorithm is significantly faster than CPU algorithms due to lower computational complexity for intersection calculation, resampling, and compositing [S2]. It is an embarrassingly parallel standard image-order approach that supports many performance and quality enhancements [S4, unofficial].
- **Limitations:** Processing time can fluctuate based on the number of resampling points required for different viewpoints and intersections [S2].

## Background
The method was released by Röttger in 1999 and further introduced by Röttger et al. in 2003 and Krüger and Westermann in 2003 [S1][S4, unofficial]. It emerged as a standard image-order approach to overcome the limitations of earlier texture slicing methods, which suffered from visual artifacts and less flexibility [S4, unofficial]. The method meets real-time requirements for interactive visualization [S2].

## Sources
[S1] Innovative Computing Systems in Volume Rendering for the Medical Images, https://doi.org/10.1145/3003733.3003752, fetched 2026-11-01
[S2] Volume Rendering Method for Spatial Seismic Data Based on GPU, https://doi.org/10.2991/isccca.2013.95, fetched 2026-10-26
[S3] Multi-core and Many-core Shared-memory Parallel Raycasting Volume Rendering Optimization and Tuning, https://digital.library.unt.edu/ark:/67531/metadc829701/?q=empty space skipping volume rendering, fetched 2026-10-28 (unofficial)
[S4] GPU-Based Large-Scale Scientific Visualization, https://johanna-b.github.io/LargeSciVis2018/slides/LargeScaleVisualization_Architectures.pdf, fetched 2026-10-29 (unofficial)

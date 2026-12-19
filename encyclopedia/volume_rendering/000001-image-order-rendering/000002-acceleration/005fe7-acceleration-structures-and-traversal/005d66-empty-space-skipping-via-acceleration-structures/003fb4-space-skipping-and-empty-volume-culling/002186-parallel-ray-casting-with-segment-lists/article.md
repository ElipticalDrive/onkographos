# Parallel Ray Casting with Segment Lists


## Overview
Parallel Ray Casting with Segment Lists is a distributed rendering algorithm that accelerates volume visualization by combining spatial empty-space skipping with multi-level parallelism [S1, unofficial]. It solves the performance bottleneck of standard ray casting by precomputing non-empty voxel intervals (segments) for each ray, thereby skipping empty space, and distributing the resulting work across MPI ranks and OpenMP threads [S1, unofficial]. It differs from its siblings by explicitly generating a list of sampling points per ray before the integration loop, rather than traversing a tree or bounding volume hierarchy at runtime [S1, unofficial].

## How it works
**Inputs:**
*   Volume dataset with dimensions $dims = (W, H, D)$ and brick structure [S1, unofficial].
*   Camera configuration: position, look direction, up direction, field of view (FOV), and aspect ratio [S1, unofficial].
*   Rendering parameters: `sampling_rate` (default 1.0), `thread_nums` (default 4), and multi-threading configuration [S1, unofficial].
*   Image dimensions: `width`, `height` [S1, unofficial].

**Outputs:**
*   Rendered image pixels [S1, unofficial].

**Data Structures:**
*   **Segment List (`seg_list`):** A list of intervals $(s_{beg}, s_{end})$ representing the entry and exit points of the ray within non-empty blocks of the volume [S1, unofficial].
*   **Point List (`point_list`):** A list of scalar distances along the ray where samples must be taken [S1, unofficial].
*   **Raytracer Job Struct:** Contains `m_start_x`, `m_end_x` for column range, `m_start_y`, `m_end_y` for row range, `m_width`, `m_height`, `m_depth` for image/volume dimensions, `m_writer` for the output buffer reference, and `m_threadId` for the thread identifier [S2, unofficial].

**Step-by-Step Method:**

1.  **Calculate Step Length:**
    Compute the distance between samples along the ray:
    $$ step\_len = \frac{1.0}{sampling\_rate \cdot \|dims\|} $$
    where $\|dims\|$ is the Euclidean norm of the volume dimensions [S1, unofficial].

2.  **Calculate Row Distribution:**
    Distribute image rows across MPI ranks and threads:
    $$ line\_nums = \left\lceil \frac{height}{comm\_size} \right\rceil $$
    $$ t\_line\_nums = \left\lceil \frac{line\_nums}{thread\_nums} \right\rceil $$
    Divide the image height into segments, where each job processes rows from $i \cdot \frac{height}{jobs}$ to $(i+1) \cdot \frac{height}{jobs}$ [S2, unofficial].

3.  **Precompute Block Offsets:**
    Iterate over brick dimensions $(k, j, i)$ [S1, unofficial]. For each block, if the block is null, set offset to -1 [S1, unofficial]. Else, set offset to `block->data - buf_base` [S1, unofficial]. This prepares for Memory Management Unit (MMU) access [S1, unofficial].

4.  **Parallel Region Initialization:**
    Enter parallel region with `thread_nums` [S1, unofficial]. For each thread `t_id`:
    *   Iterate `i` from 0 to `t_line_nums` [S1, unofficial].
    *   Calculate global row index:
        $$ row = my\_rank + (t\_id \cdot t\_line\_nums + i) \cdot comm\_size $$
    *   If $row \ge height$, break loop [S1, unofficial].

5.  **Ray Generation:**
    For each column `col` in the assigned row range:
    *   Calculate normalized pixel coordinates:
        $$ u = \left(-0.5 + \frac{col + 0.5}{width}\right) \cdot aspect $$
        $$ v = -0.5 + \frac{row + 0.5}{height} $$
    *   Calculate ray direction using camera parameters (FOV, rotation axis, etc.) and normalize `ray_dir` [S1, unofficial].

6.  **Get Ray Distance to Volume Bounding Box:**
    Compute the intersection of the ray with the volume bounding box:
    $$ seg = volume \rightarrow getRayDistance(cam\_pos, ray\_dir) $$
    This yields the global entry and exit distances of the ray relative to the volume [S1, unofficial].

7.  **Get Segment List:**
    Retrieve the list of non-empty intervals for the ray:
    $$ volume \rightarrow getSegList(*seg\_list, cam\_pos, ray\_dir) $$
    Clear the `point_list` [S1, unofficial].

8.  **Generate Sampling Points:**
    Iterate over each segment $(s_{beg}, s_{end})$ in `seg_list`:
    *   Align $s_{beg}$ to the step grid:
        $$ s_{beg} = seg.x + \left\lceil \frac{s_{beg} - seg.x}{step\_len} \right\rceil \cdot step\_len $$
    *   While $s_{beg} \le s_{end}$:
        *   Push $s_{beg}$ to `point_list`.
        *   $s_{beg} += step\_len$ [S1, unofficial].

9.  **Integration:**
    Iterate through `point_list`, sample the volume at each distance, and accumulate color using front-to-back compositing (see Parent principles) [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def parallel_ray_casting_segment_lists(volume, camera, config, image):
    # 1. Calculate Step Length
    dims_norm = math.sqrt(volume.width**2 + volume.height**2 + volume.depth**2)
    step_len = 1.0 / (config.sampling_rate * dims_norm)
    
    # 2. Row Distribution (Simplified for single MPI rank context for clarity)
    # In full MPI, comm_size and my_rank are used.
    # Here we assume a single rank processing a subset of rows based on thread_id
    thread_nums = config.thread_nums
    line_nums = math.ceil(image.height / 1) # comm_size = 1 for single node example
    t_line_nums = math.ceil(line_nums / thread_nums)
    
    # 3. Precompute Block Offsets (Implementation detail from source)
    # Iterate bricks, set offset = block->data - buf_base if not null
    for k in range(volume.depth):
        for j in range(volume.height):
            for i in range(volume.width):
                block = volume.get_block(k, j, i)
                if block is None:
                    volume.offsets[k][j][i] = -1
                else:
                    volume.offsets[k][j][i] = block.data - volume.buf_base
    
    # 4. Parallel Region
    for t_id in range(thread_nums):
        for i in range(t_line_nums):
            # Calculate row index
            row = t_id * t_line_nums + i # Assuming my_rank=0, comm_size=1
            if row >= image.height:
                break
                
            # 5. Ray Generation
            for col in range(image.width):
                u = (-0.5 + (col + 0.5) / image.width) * camera.aspect
                v = -0.5 + (row + 0.5) / image.height
                
                # Calculate ray direction based on camera model
                ray_dir = calculate_ray_direction(camera, u, v)
                ray_dir = normalize(ray_dir)
                
                # 6. Get Ray Distance to Volume Bounding Box
                seg = volume.get_ray_distance(camera.position, ray_dir)
                
                # 7. Get Segment List
                seg_list = volume.get_seg_list(camera.position, ray_dir)
                point_list = []
                
                # 8. Generate Sampling Points
                for s_beg, s_end in seg_list:
                    # Align s_beg to step grid
                    # seg.x is the entry point of the ray into the volume bbox
                    aligned_beg = seg.x + math.ceil((s_beg - seg.x) / step_len) * step_len
                    
                    current_pos = aligned_beg
                    while current_pos <= s_end:
                        point_list.append(current_pos)
                        current_pos += step_len
                
                # 9. Integration
                color = integrate_ray(camera.position, ray_dir, point_list, volume)
                image.set_pixel(row, col, color)

def calculate_ray_direction(camera, u, v):
    # Simplified ray generation logic based on source snippet
    # Uses up_direction, right_direction, look_direction, fov
    dx = u / camera.aspect
    dy = v
    
    theta = math.pi * math.sqrt(dx*dx + dy*dy)
    vec = [camera.up_direction[0]*dy + camera.right_direction[0]*dx,
           camera.up_direction[1]*dy + camera.right_direction[1]*dx,
           camera.up_direction[2]*dy + camera.right_direction[2]*dx]
    
    neg_look = [-x for x in camera.look_direction]
    rotation_axis = cross(vec, neg_look)
    if length(rotation_axis) < 1e-6:
        return camera.look_direction
        
    # Rotate look_direction by theta around rotation_axis
    ray_dir = rotate_vector(camera.look_direction, camera.focus, rotation_axis, theta)
    return normalize(ray_dir)

def integrate_ray(origin, direction, points, volume):
    acc_color = [0.0, 0.0, 0.0]
    acc_alpha = 0.0
    
    for dist in points:
        sample_pos = [origin[0] + direction[0]*dist,
                      origin[1] + direction[1]*dist,
                      origin[2] + direction[2]*dist]
        color_sample, alpha_sample = volume.sample(sample_pos)
        
        # Front-to-back compositing
        contribution = [c * alpha_sample * (1.0 - acc_alpha) for c in color_sample]
        acc_color = [a + c for a, c in zip(acc_color, contribution)]
        acc_alpha += alpha_sample * (1.0 - acc_alpha)
        
        if acc_alpha > 0.99: # Termination condition
            break
            
    return acc_color

# Helper vector operations for valid Python
def cross(a, b):
    return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]

def length(v):
    return math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)

def normalize(v):
    l = length(v)
    if l == 0: return [0, 0, 0]
    return [x/l for x in v]

def rotate_vector(v, pivot, axis, theta):
    # Rodrigues' rotation formula
    axis = normalize(axis)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    dot = v[0]*axis[0] + v[1]*axis[1] + v[2]*axis[2]
    return [
        v[0]*cos_t + cross(axis, v)[0]*sin_t + axis[0]*dot*(1-cos_t),
        v[1]*cos_t + cross(axis, v)[1]*sin_t + axis[1]*dot*(1-cos_t),
        v[2]*cos_t + cross(axis, v)[2]*sin_t + axis[2]*dot*(1-cos_t)
    ]
```

## Subtopics

### Parallel Ray Casting on SIMD
A parallel implementation of ray casting on a SIMD architecture where data is aligned in the view direction [S3, unofficial]. It assigns one viewing ray to each processor of a massively parallel SIMD computer [S3, unofficial]. Unlike the segment list approach which skips empty space, this method pre-processes data values so they are aligned in the view direction and decomposes rotation such that communication between neighboring processors is only necessary along the main axes [S3, unofficial]. It performs ray-integration and integration for all pixels in parallel [S3, unofficial]. A key limitation is that it cannot simultaneously scale the dataset [S3, unofficial]. Computing times vary from 5 to 30 seconds for a medium size dataset of $128^3$ nodes, depending on precision and illumination model complexity [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of non-empty segments per ray and the number of threads [G]. The precomputation of segment lists adds overhead but reduces per-ray traversal cost [S1, unofficial].
*   **Memory Complexity:** Requires storage for the volume data, block offsets, and segment lists [G]. The segment list size depends on the sparsity of the volume [S1, unofficial].
*   **Performance:** The method is efficient for sparse volumes due to empty space skipping [S1, unofficial]. Performance scales with the number of MPI ranks and OpenMP threads [S1, unofficial].
*   **Strengths:** Effective parallelization across distributed memory (MPI) and shared memory (OpenMP) [S1, unofficial]. Reduces unnecessary sampling in empty regions [S1, unofficial].
*   **Limitations:** Requires precomputation of segment lists [S1, unofficial]. Load balancing depends on the distribution of non-empty segments across rows [S1, unofficial].
*   **When to Use:** Suitable for large, sparse volume datasets on multi-core or cluster systems where empty space skipping provides significant speedup [S1, unofficial].
*   **When Not to Use:** For dense volumes where most rays intersect many voxels, the overhead of segment list generation may not be justified [G].

## Background
The method originates from implementations using OpenMP and MPI for parallel volume rendering [S1, unofficial]. It builds on the principles of space skipping and empty volume culling [S1, unofficial]. The SIMD variant is discussed in the context of early parallel volume rendering research, specifically by Schröder and Salem [S3, unofficial].

## Sources
[S1] hopexn/VolumeRenderingParallel, https://github.com/hopexn/VolumeRenderingParallel, fetched 2026-10-27 (unofficial)
[S2] cgibson/Mr-Voxel, https://github.com/cgibson/Mr-Voxel, fetched 2026-10-27 (unofficial)
[S3] Volume Rendering Mathematical Models and Algorithmic Aspects, https://core.ac.uk/works/16970577, fetched 2026-10-29 (unofficial)

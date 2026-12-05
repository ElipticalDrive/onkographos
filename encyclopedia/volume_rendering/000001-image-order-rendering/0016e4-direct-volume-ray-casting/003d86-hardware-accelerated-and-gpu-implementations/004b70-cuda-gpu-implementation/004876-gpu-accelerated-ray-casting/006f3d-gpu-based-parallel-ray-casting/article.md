# GPU-based Parallel Ray Casting

Also called: CUDA Parallel Ray Tracing, Volume Ray Casting using Different GPU based Parallel APIs

## Overview
GPU-based parallel ray casting implements volume rendering algorithms by leveraging various GPU parallel Application Programming Interfaces (APIs) to optimize performance [S1]. It differs from CPU-based approaches by exploiting the highly parallel nature of the GPU to accelerate ray traversal and shading [S2, unofficial]. Unlike hardware-accelerated APIs such as OptiX or DirectX Raytracing, standard CUDA implementations require the programmer to manually write all code for acceleration structure construction, ray traversal, and intersection logic [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Volume dataset (scalar field), camera parameters (origin, direction), and rendering resolution [S1].
*   **Output:** Final framebuffer image [S1].

**Data Structures:**
*   **Acceleration Structure:** Typically a Bounding Volume Hierarchy (BVH) or similar spatial partitioning structure, built manually by the programmer [S2, unofficial].
*   **Ray Data:** Origin and direction vectors for each pixel or thread [G].
*   **Volume Data:** 3D texture or linear array representing the scalar field [G].

**Intersection Approaches:**
The intersection of the ray with the volume object is calculated using one of two primary approaches [S1]:
1.  **Rasterization:** Uses back-face culling to find the entry point (first hit) and front-face culling to find the exit point (last hit) [S1].
2.  **Ray/Box Intersection Test:** Uses a divide-and-conquer approach to determine intersections with volume elements [S1].

**Algorithm Steps:**
1.  **Initialization:** Launch parallel threads (one per pixel or ray) on the GPU [S1].
2.  **Acceleration Structure Build:** Construct the BVH or similar structure on the GPU memory [S2, unofficial].
3.  **Ray Traversal:** Traverse the acceleration structure to find the entry and exit points of the ray within the volume [S1][S2, unofficial].
    *   If using rasterization, calculate entry/exit via culling [S1].
    *   If using ray/box intersection, perform the divide-and-conquer test [S1].
4.  **Sampling and Compositing:** For each step along the ray between entry and exit, sample the volume data, apply transfer functions, and accumulate color and opacity using front-to-back compositing [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_box_intersect(ray_origin, ray_direction, box_min, box_max):
    # Handle zero direction components to avoid division by zero [G]
    inv_dir = [1.0 / d if d != 0.0 else float('inf') for d in ray_direction]
    t_min = (box_min[0] - ray_origin[0]) * inv_dir[0]
    t_max = (box_max[0] - ray_origin[0]) * inv_dir[0]
    if t_min > t_max: t_min, t_max = t_max, t_min
    t_entry = t_min
    t_exit = t_max
    for axis in range(1, 3):
        t_min = (box_min[axis] - ray_origin[axis]) * inv_dir[axis]
        t_max = (box_max[axis] - ray_origin[axis]) * inv_dir[axis]
        if t_min > t_max: t_min, t_max = t_max, t_min
        t_entry = max(t_entry, t_min)
        t_exit = min(t_exit, t_max)
        if t_entry > t_exit: return None, None
    if t_exit < 0: return None, None
    return t_entry, t_exit

def ray_cast_kernel(volume_data, bvh_root, camera_origin, camera_direction, num_samples):
    # BVH traversal logic is not detailed in the sources [G]
    t_entry, t_exit = traverse_bvh_and_intersect(bvh_root, camera_origin, camera_direction)
    if t_entry is None: return [0.0, 0.0, 0.0]
    color = [0.0, 0.0, 0.0]
    alpha = 0.0
    step = (t_exit - t_entry) / num_samples
    for i in range(num_samples):
        t = t_entry + i * step
        pos = [camera_origin[j] + t * camera_direction[j] for j in range(3)]
        # Standard trilinear interpolation and transfer function mapping [G]
        density = sample_volume(volume_data, pos)
        sample_color = [0.0, 0.0, 0.0]
        sample_alpha = 0.0
        # Front-to-back compositing [G]
        color[0] = color[0] + sample_color[0] * sample_alpha * (1.0 - alpha)
        color[1] = color[1] + sample_color[1] * sample_alpha * (1.0 - alpha)
        color[2] = color[2] + sample_color[2] * sample_alpha * (1.0 - alpha)
        alpha = alpha + sample_alpha * (1.0 - alpha)
    return color
```

**Parameters:**
*   **Num Samples:** Number of steps between entry and exit points [G].
*   **Transfer Function:** Maps density to color and opacity [G].

**Edge Cases and Pitfalls:**
*   **Precision:** Floating-point precision errors in ray-box intersection tests may cause gaps or artifacts [G].
*   **Memory Coalescing:** Ensure volume data access patterns are coalesced for optimal memory bandwidth [G].

### GPU Ray Casting Pipeline
Describes the standard data flow and kernel organization for executing ray casting on the GPU [G]. It sets itself apart by defining the host-device memory transfers and launch configurations required for parallel execution [G]. Choose it when establishing a baseline rendering architecture [G]. [GPU Ray Casting Pipeline](14281-gpu-ray-casting-pipeline.md)

### GPU Direct Volume Rendering with Anisotropic Shading
Extends standard GPU ray casting by incorporating directional shading models that account for light interaction with anisotropic volume structures [G]. It differs from isotropic methods by preserving directional detail in materials like muscle or wood [G]. Choose it when rendering anisotropic biological or geological data [G]. [GPU Direct Volume Rendering with Anisotropic Shading](16499-gpu-direct-volume-rendering-with-anisotropic-shading.md)

### GPU-Based Ray-Casting for AMR
Adapts GPU ray casting algorithms to handle Adaptive Mesh Refinement (AMR) grids, which contain non-uniform cell sizes and hierarchical data layouts [G]. It sets itself apart by implementing dynamic traversal logic that skips empty or coarse cells efficiently [G]. Choose it when rendering scientific simulations with localized high-resolution features [G]. [GPU-Based Ray-Casting for AMR](17572-gpu-based-ray-casting-for-amr.md)

## Operating characteristics
*   **Time Complexity:** Theoretical complexity is reduced to $O(\log n / \log 2)$ compared to conventional ray casting due to the binary tree-like structure of the acceleration structure [S1].
*   **Memory Complexity:** Depends on the size of the volume data and the acceleration structure [G].
*   **Performance:** Performance varies across APIs. Comparisons are made among OpenCL, OpenGL with fragment shader, CUDA, and OpenGL with compute shader [S1].
*   **Strengths:** High parallelism allows for significant speedup over CPU implementations [S2, unofficial].
*   **Limitations:** Requires manual implementation of traversal and intersection logic in CUDA, increasing development effort [S2, unofficial]. Does not utilize specialized RTX hardware accelerators unless using APIs like OptiX [S2, unofficial].
*   **When to Use:** When hardware-accelerated APIs (OptiX, DXR) are not available or when custom traversal logic is required [S2, unofficial].
*   **When Not to Use:** When maximum performance is needed and RTX hardware is available; consider OptiX instead [S2, unofficial].

## Background
GPU-based parallel ray casting has been implemented using various APIs including OpenCL, OpenGL (fragment and compute shaders), and CUDA [S1]. CUDA, as a general-purpose compute API, does not have built-in raycasting facilities or access to RTX hardware accelerators, requiring programmers to write all code for acceleration structure building, traversal, and intersection [S2, unofficial]. This contrasts with APIs like OptiX, which provide built-in acceleration for ray traversal and intersection using specialized hardware [S2, unofficial].

## Sources
[S1] Different Ray-Casting Algorithm Implementations for Volume Rendering, https://doi.org/10.35940/ijitee.g1011.0597s20, fetched 2026-10-24
[S2] Is Hardware Accelerated Min/Max Ray Casting Available with Cuda/Optix?, https://stackoverflow.com/questions/66978061/is-hardware-accelerated-min-max-ray-casting-available-with-cuda-optix, fetched 2026-10-26 (unofficial)

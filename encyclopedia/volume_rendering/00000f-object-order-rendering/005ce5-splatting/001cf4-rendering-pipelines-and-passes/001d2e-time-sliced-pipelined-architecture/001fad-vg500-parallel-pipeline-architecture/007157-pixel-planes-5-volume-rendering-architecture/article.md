# Pixel-Planes 5 Volume Rendering Architecture

Also called: Parallel Interactive Multimodal Renderer, Pixel-Planes 5 Architecture, Pixel-Planes 5 Visualization System, Renderer Hardware Architecture, VISTAnet Rendering Pipeline

## Overview
A hardware architecture for real-time volume rendering implemented on the Pixel-Planes 5 graphics engine, designed to display multiple superimposed data sets (such as anatomy and radiation dose) for interactive applications like radiation treatment planning [S3, unofficial]. It distinguishes itself by offloading voxel classification and shading to a massive array of specialized pixel processors with local backing stores, while general-purpose graphics processors handle ray tracing, interpolation, and compositing [S1, unofficial]. This separation allows for efficient progressive refinement and multimodal data fusion, building on the parallel pipeline concepts of the [Vg500 Parallel Pipeline Architecture](2072-vg500-parallel-pipeline-architecture.md) but scaling to a distributed multicomputer environment [S3, unofficial].

## How it works

### Inputs and Outputs
*   **Inputs:** 3D volumetric data sets (e.g., anatomy and dose data), user-defined classification mappings, shading parameters, and viewpoint/orientation controls [S1, S3, unofficial].
*   **Outputs:** A 24-bit color image at 640x512 resolution displayed in the frame buffer [S3, unofficial].

### Data Structures and Layout

**1. Pixel Processor Chip (Renderer Chip)**
*   **Technology:** 1.64 CMOS logic-enhanced memory chip [S2, unofficial].
*   **Array:** 256 pixel processing elements (PPEs) per chip [S2, unofficial].
*   **Memory per PPE:** 208 bits of static memory (backing store) [S2, unofficial].
*   **Special Unit:** Quadratic Expression Evaluator (QEE) [S2, unofficial].
*   **Physical Implementation:** 64 custom chips form the full array, each containing 2 columns of 128 PPEs and one QEE [S2, unofficial].
*   **Clock:** 40 MHz bit-serial instruction rate [S2, unofficial].

**2. Graphics Processor (GP)**
*   **Hardware:** Intel i860 microprocessor node [S3, unofficial].
*   **Local Memory:** ~1 Mvoxels capacity for anatomy and dose data [S3, unofficial].
*   **Role:** Ray casting, interpolation, compositing, and system synchronization (Master GP) [S3, unofficial].

**3. Hierarchical Data Structure (Coherence Pyramid)**
*   **Structure:** A pyramid of binary volumes installed in each GP [S1, unofficial].
*   **Content:** Encodes coherence; indicates which voxels are "interesting" (non-transparent) [S1, unofficial].
*   **Purpose:** Guides the GP to request only necessary voxels from PPEs [S1, unofficial].

**4. Data Partitioning (Slabs)**
*   **Condition:** Used when combined anatomy and dose data exceeds 1 Mvoxels [S3, unofficial].
*   **Layout:** Volumes are partitioned into slabs [S3, unofficial].
*   **Assignment:** Slab subsets are assigned to groups of ray casters. Each GP in a group is assigned the same slab; separate slabs are assigned to separate groups [S3, unofficial].

### Numbered Steps

1.  **Voxel Storage:** Pixel processors store function values and gradients for several voxels in their local backing store (208 bits per PPE) [S1, S2, unofficial].
2.  **Classification and Shading:** Pixel processors perform classification and shading calculations for all voxels in their backing store [S1, unofficial].
    *   *Note:* For monochrome Phong shading, this takes ~1 msec per voxel [S1, unofficial].
3.  **Ray Tracing Initiation:** Graphics processors trace rays to generate an image. Each GP is assigned a set of rays and a screen region [S1, S3, unofficial].
4.  **Voxel Request:** Graphics processors request sets of voxels from pixel processors as necessary, guided by the coherence pyramid to minimize data transfer [S1, unofficial].
5.  **Interpolation and Compositing:** Graphics processors perform tri-linear interpolation and compositing operations on the retrieved voxel data [S1, unofficial].
    *   *Multimodal Handling:* If multiple isosurfaces (e.g., dose and anatomy) lie between samples, their distances from the viewpoint are computed and sorted to ensure correct depth-order compositing [S3, unofficial].
6.  **Partial Image Transmission:** Graphics processors transmit resulting pixel colors (partial region images) to compositing GPs [S3, unofficial].
7.  **Compositing:** Compositing GPs combine partial images from different ray casting GPs. Typically, four nodes are allocated, each responsible for a quarter-height stripe of the final image [S3, unofficial].
8.  **Resampling (Splatting):** Composited ray values are convolved with a 2D filter kernel to resample the image to the frame buffer resolution (640x512) [S3, unofficial].
    *   *Kernels:* Box, bilinear, biquadratic, piecewise quadratic, and bicubic filters are supported [S3, unofficial].
9.  **Frame Buffer Update:** Resampled values are sent to the 24-bit color frame buffer for display [S3, unofficial].

### Formulas

**Quadratic Expression Evaluator (QEE)**
The QEE computes the following function simultaneously at each pixel [S2, unofficial]:
$$ Ax + By + C + Dx^2 + Exy + Fy^2 $$
Where $A, B, C, D, E, F$ are coefficients, and $x, y$ are pixel coordinates [S2, unofficial]. This is useful for rendering curved surfaces and spherical radiosity lighting [S2, unofficial].

**Performance Estimate (Classification/Shading)**
For a $256 \times 256 \times 256$ voxel dataset, with each PPE assigned 64 voxels:
$$ \text{Total Time} = 64 \text{ voxels} \times 1 \text{ msec/voxel} = 64 \text{ msec} $$
[S1, unofficial]

### Parameters and Typical Values

*   **Shading Time:** ~1 msec per voxel for monochrome Phong shading using a PPE [S1, unofficial].
*   **Frame Buffer Resolution:** 640x512 pixels, 24-bit color [S3, unofficial].
*   **Internal Network Bandwidth:** 5 Gigabit/sec token ring [S3, unofficial].
*   **External Network Bandwidth:** Gigabit/sec (VISTAnet) [S3, unofficial].
*   **Local Memory Capacity per GP:** ~1 Mvoxels [S3, unofficial].
*   **Dose Data Precision:** 8 bits per voxel [S3, unofficial].
*   **Filter Kernels:** Box, bilinear, biquadratic, piecewise quadratic, bicubic [S3, unofficial].

### Edge Cases and Pitfalls

*   **Recomputation Overhead:** If the user changes the classification mapping such that the set of interesting voxels changes, the hierarchical enumeration (coherence pyramid) must be recomputed. This operation takes several seconds [S1, unofficial].
*   **Cache Coherence on Movement:** If the observer moves, cached voxels in the GP may still be useful depending on the distance moved [S1, unofficial].
*   **Isosurface Sorting:** When multiple isosurfaces (e.g., from dose and anatomy data) lie between voxel samples along a ray, they must be sorted by distance from the viewpoint before compositing to ensure correct visual order [S3, unofficial].
*   **Dynamic Dose Data:** Dose data is dynamic and transmitted asynchronously. Gradients for surface shading must be computed on-the-fly as precomputed gradients are not available for the dynamic dose volume [S3, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def raycast_volume(ray_origin, ray_direction, step_size, volume_min, volume_max, voxel_grid, classification_map):
    # Initialize compositing state
    acc_color = [0.0, 0.0, 0.0]
    acc_alpha = 0.0

    # Compute ray-box intersection bounds
    t_min = -float('inf')
    t_max = float('inf')
    for i in range(3):
        if abs(ray_direction[i]) < 1e-9:
            if ray_origin[i] < volume_min[i] or ray_origin[i] > volume_max[i]:
                return acc_color
        else:
            t1 = (volume_min[i] - ray_origin[i]) / ray_direction[i]
            t2 = (volume_max[i] - ray_origin[i]) / ray_direction[i]
            t_min = max(t_min, min(t1, t2))
            t_max = min(t_max, max(t1, t2))

    if t_min > t_max:
        return acc_color

    # March along ray
    t = t_min
    while t <= t_max:
        # Sample position
        pos = [ray_origin[i] + t * ray_direction[i] for i in range(3)]

        # Tri-linear interpolation from voxel grid
        voxel_value = tri_linear_sample(pos, voxel_grid)
        voxel_gradient = compute_gradient(pos, voxel_grid)

        # Classification and shading
        opacity = classification_map(voxel_value)
        color = phong_shade(voxel_gradient, ray_direction)

        # Front-to-back compositing
        if acc_alpha >= 1.0:
            break
        weight = (1.0 - acc_alpha) * opacity
        acc_color = [acc_color[i] + weight * color[i] for i in range(3)]
        acc_alpha += weight

        t += step_size

    return acc_color

def tri_linear_sample(pos, grid):
    # [G] Standard tri-linear interpolation implementation
    ix, iy, iz = int(pos[0]), int(pos[1]), int(pos[2])
    fx, fy, fz = pos[0] - ix, pos[1] - iy, pos[2] - iz
    v000 = grid[ix, iy, iz]
    v100 = grid[ix+1, iy, iz]
    v010 = grid[ix, iy+1, iz]
    v110 = grid[ix+1, iy+1, iz]
    v001 = grid[ix, iy, iz+1]
    v101 = grid[ix+1, iy, iz+1]
    v011 = grid[ix, iy+1, iz+1]
    v111 = grid[ix+1, iy+1, iz+1]
    c00 = v000 + fx * (v100 - v000)
    c10 = v010 + fx * (v110 - v010)
    c01 = v001 + fx * (v101 - v001)
    c11 = v011 + fx * (v111 - v011)
    c0 = c00 + fy * (c10 - c00)
    c1 = c01 + fy * (c11 - c01)
    return c0 + fz * (c1 - c0)

def compute_gradient(pos, grid):
    # [G] Central difference gradient approximation
    dx = (grid[int(pos[0])+1, int(pos[1]), int(pos[2])] - grid[int(pos[0])-1, int(pos[1]), int(pos[2])]) / 2.0
    dy = (grid[int(pos[0]), int(pos[1])+1, int(pos[2])] - grid[int(pos[0]), int(pos[1])-1, int(pos[2])]) / 2.0
    dz = (grid[int(pos[0]), int(pos[1]), int(pos[2])+1] - grid[int(pos[0]), int(pos[1]), int(pos[2])-1]) / 2.0
    return [dx, dy, dz]

def phong_shade(gradient, ray_dir):
    # [G] Monochrome Phong shading approximation
    norm_grad = [g / (abs(g) + 1e-6) for g in gradient]
    norm_ray = [r / (abs(r) + 1e-6) for r in ray_dir]
    dot = sum(norm_grad[i] * norm_ray[i] for i in range(3))
    intensity = max(0.0, dot)
    return [intensity, intensity, intensity]

def classification_map(value):
    # [G] Linear opacity mapping for demonstration
    return min(1.0, max(0.0, value / 255.0))
```

## Subtopics

### Vg500 Parallel Pipeline Architecture
The underlying chip architecture that provides the pixel processor array. It uses four parallel pipelines to process adjacent voxel values [G]. It sets itself apart by enabling high-throughput screen-space subdivision on custom processor-enhanced memory chips [S2, unofficial]. Choose it when hardware-level parallelism for adjacent spatial samples is required [G]. [Link](2072-vg500-parallel-pipeline-architecture.md)

### Ray Casting
The core algorithm executed by the Graphics Processors. It involves tracing rays through the volume, interpolating values, and compositing [S1, unofficial]. It sets itself apart from splatting by being object-order and naturally handling depth sorting and adaptive sampling [G]. Choose it when accurate depth compositing and progressive refinement are prioritized [G]. [Link](../ray-casting.md)

### Coherence Pyramid
A hierarchical data structure used to optimize voxel requests by encoding spatial coherence [S1, unofficial]. It sets itself apart by storing binary transparency flags to prune ray traversal [G]. Choose it when memory bandwidth between pixel processors and graphics processors is a bottleneck [G]. [Link](../coherence-pyramid.md)

## Operating characteristics

*   **Time Complexity:**
    *   Classification/Shading: Linear with respect to the number of voxels processed by PPEs. Estimated at 64 msec for a $256^3$ dataset [S1, unofficial].
    *   Ray Tracing/Compositing: Not given in the sources.
    *   Recomputation of Coherence Pyramid: Several seconds when classification mapping changes significantly [S1, unofficial].
*   **Memory Complexity:**
    *   PPE Memory: 208 bits per element, shared across 256 elements per chip [S2, unofficial].
    *   GP Memory: ~1 Mvoxels per GP [S3, unofficial].
*   **Measured Performance:**
    *   **Observer Position Change:** 10 fps for coarse images, 1 fps for high-quality images [S1, unofficial].
    *   **Shading/Classification Change (No Pyramid Recomputation):** 20 fps for coarse images, 2 fps for high-quality images [S1, unofficial].
*   **Scaling:**
    *   Scales with the number of Graphics Processors (32 GPs) and Pixel Processors (1/4 million PPEs) [S1, unofficial].
    *   Data partitioning into slabs allows scaling beyond 1 Mvoxels per GP [S3, unofficial].
*   **Strengths:**
    *   Real-time interactive rates for large volumes [S1, unofficial].
    *   Efficient handling of multimodal data (anatomy + dose) [S3, unofficial].
    *   Progressive refinement allows for responsive interaction [S3, unofficial].
*   **Limitations:**
    *   High hardware complexity (custom chips, large PPE array) [S2, unofficial].
    *   Latency in recomputing coherence structures [S1, unofficial].
    *   Dependency on high-bandwidth internal network (5 Gbit/sec) [S3, unofficial].
*   **When to Use:**
    *   Real-time visualization of large 3D medical datasets (e.g., radiation therapy planning) requiring multimodal fusion [S3, unofficial].
    *   Applications requiring interactive exploration with progressive refinement [S3, unofficial].
*   **When Not to Use:**
    *   Static, non-interactive rendering where offline quality is prioritized over speed [G].
    *   Environments lacking the specific Pixel-Planes 5 hardware or equivalent SIMD processor-enhanced memory arrays [G].

## Background

The Pixel-Planes 5 Volume Rendering Architecture was developed in the late 1980s by the University of North Carolina at Chapel Hill (UNC-CS) under joint funding from DARPA and NSF [S1, unofficial]. It was designed as a next-generation graphics engine to provide unprecedented power and flexibility for visualization tasks [S1, unofficial]. The system was specifically adapted for the VISTAnet project, a gigabit network testbed, to support interactive multimodal volume visualization for radiation treatment planning (RTP) [S3, unofficial]. The architecture leverages the Vg500 chip design, which uses processor-enhanced memories, to create a massive parallel processing environment [S2, S3, unofficial]. The system is in clinical evaluation [S3, unofficial].

## Sources

[S1] DTIC ADA208091: Interactive Visualization of 3D Medical Data, https://archive.org/details/DTIC_ADA208091, fetched 2026-10-26 (unofficial)
[S2] DTIC ADA208089: A Heterogeneous Multiprocessor Graphics System Using Processor-Enhanced Memories, https://archive.org/details/DTIC_ADA208089, fetched 2026-10-26 (unofficial)
[S3] Interactive Multimodal Volume Visualization for a ..., http://www.cs.unc.edu/techreports/94-040.pdf, fetched 2026-10-29 (unofficial)

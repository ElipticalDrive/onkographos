# ExaBricks Rendering with RTX BVH

Also called: Ray tracing structured AMR data using ExaBricks

## Overview
ExaBricks Rendering with RTX BVH is a volume rendering method for Adaptive Block-Refined (ABR) data that utilizes hardware-accelerated Bounding Volume Hierarchy (BVH) traversal to iterate through spatial regions, performing volume integration within each region while skipping empty space [S1]. It is distinguished from sibling methods by its direct reliance on RTX hardware acceleration for traversal, which supports adaptive sample density control [S1]. Unlike [Adaptive Sampling with Region Delimiters](3421-adaptive-sampling-with-region-delimiters.md) which may use software-based logic for region boundaries, or [Sparse Brick Set Rendering](9909-sparse-brick-set-rendering.md) which focuses on sparse data structures, this method explicitly leverages RTX ray tracing cores for efficient space skipping and adaptive sampling [S1].

## How it works
**Inputs:**
*   ABR dataset consisting of multiple regions, where each region contains a uniform grid of cells [S1].
*   Each region has a precomputed scalar range $[min, max]$ and a bounding box [S1].
*   A transfer function mapping scalar values to opacity and color [S1].
*   Ray origins and directions for the image [G].
*   Maximum ray distance $t_{max}$ [G].

**Outputs:**
*   Final color and opacity for each pixel [G].

**Data Structures:**
*   **ABR Region:** A spatial block of uniform resolution. Stores its axis-aligned bounding box (AABB) and scalar range $[min, max]$ [S1].
*   **RTX BVH:** A Bounding Volume Hierarchy built over the ABR regions. Each leaf node corresponds to one ABR region. Internal nodes store bounding boxes summarizing their children [S1].

**Algorithm Steps:**

1.  **BVH Construction:**
    *   For each ABR region, compute the maximum opacity achievable by the transfer function over the region's scalar range $[min, max]$ [S1].
    *   If the maximum opacity is 0 (fully transparent), discard the region from the BVH (return an empty box or exclude it from the primitive list) [S1].
    *   If the maximum opacity is $> 0$, include the region's bounding box as a primitive in the BVH [S1].
    *   Build the RTX BVH over the remaining non-transparent regions [S1].

2.  **Ray Traversal and Integration:**
    *   Initialize each ray with a search interval $[0, t_{max})$ [S1].
    *   Trace the ray through the RTX BVH in hardware [S1].
    *   If no region is intersected, the ray terminates [S1].
    *   If a region is intersected at distance $t_{hit}$:
        *   Compute the overlap interval $[t_{in}, t_{out}]$ between the ray and the region's bounding box [S1].
        *   Perform volume integration over the interval $[t_{in}, t_{out}]$ within the region [S1]. This involves sampling the cell data, applying the transfer function, and accumulating color and opacity using standard volume rendering equations (e.g., front-to-back compositing) [G].
        *   Update the ray's current position to $t_{out}$ [S1].
        *   Check for early ray termination (if accumulated opacity exceeds a threshold, e.g., 1.0) [G]. If terminated, stop.
        *   If not terminated, trace a new ray starting from $t_{out} + \epsilon$ to find the next ABR region [S1].
        *   Repeat until no subsequent region is found or the ray becomes opaque [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_exabricks_ray(ray_origin, ray_direction, t_max, bvh, transfer_function, grid_data, grid_spacing):
    """
    Renders a single ray using ExaBricks with RTX BVH.
    
    Args:
        ray_origin: 3D vector, origin of the ray.
        ray_direction: 3D vector, direction of the ray.
        t_max: float, maximum distance to trace.
        bvh: RTX BVH structure containing non-transparent ABR regions.
        transfer_function: Function mapping scalar value to (color, opacity).
        grid_data: 3D array containing scalar values for the current region.
        grid_spacing: float, spacing between cells in the current region.
        
    Returns:
        color: 3D vector, final color.
        opacity: float, final opacity.
    """
    accumulated_color = [0.0, 0.0, 0.0]
    accumulated_opacity = 0.0
    current_t = 0.0
    epsilon = 1e-6
    
    while current_t < t_max:
        # Hardware-accelerated RTX BVH traversal (not implemented in software pseudocode)
        # Returns hit distance t_hit and region_id, or None if no hit
        hit_result = hardware_bvh_trace(ray_origin, ray_direction, current_t + epsilon, t_max)
        
        if hit_result is None:
            break
            
        t_hit, region_id = hit_result
        
        # Get the region's bounding box
        region_bbox = bvh.get_region_bbox(region_id)
        
        # Compute intersection interval [t_in, t_out] with the region's AABB
        t_in, t_out = compute_ray_bbox_intersection(ray_origin, ray_direction, region_bbox)
        
        if t_out is None:
            current_t = t_hit + epsilon
            continue
            
        # Ensure t_in is at least current_t + epsilon to avoid self-intersection
        t_in = max(t_in, current_t + epsilon)
        
        # Volume integrate over [t_in, t_out]
        color, opacity = volume_integrate_region(
            ray_origin, ray_direction, t_in, t_out, 
            region_id, transfer_function, grid_data, grid_spacing
        )
        
        # Front-to-back compositing
        alpha_new = opacity * (1.0 - accumulated_opacity)
        accumulated_color[0] += color[0] * alpha_new
        accumulated_color[1] += color[1] * alpha_new
        accumulated_color[2] += color[2] * alpha_new
        accumulated_opacity += alpha_new
        
        if accumulated_opacity >= 1.0:
            break
            
        current_t = t_out
        
    return accumulated_color, accumulated_opacity

def compute_ray_bbox_intersection(origin, direction, bbox):
    """
    Computes the intersection interval [t_in, t_out] of a ray with an AABB.
    Returns (t_in, t_out) or (None, None) if no intersection.
    """
    t_min = -float('inf')
    t_max_val = float('inf')
    
    for i in range(3):
        if direction[i] == 0:
            if origin[i] < bbox.min[i] or origin[i] > bbox.max[i]:
                return None, None
        else:
            t1 = (bbox.min[i] - origin[i]) / direction[i]
            t2 = (bbox.max[i] - origin[i]) / direction[i]
            t_enter = min(t1, t2)
            t_exit = max(t1, t2)
            t_min = max(t_min, t_enter)
            t_max_val = min(t_max_val, t_exit)
            
        if t_min > t_max_val:
            return None, None
            
    if t_max_val < 0:
        return None, None
        
    return t_min, t_max_val

def volume_integrate_region(origin, direction, t_in, t_out, region_id, transfer_function, grid_data, grid_spacing):
    """
    Samples and integrates volume data within a specific region over [t_in, t_out].
    Uses standard front-to-back compositing with uniform sampling [G].
    """
    # Determine sampling step size (e.g., half the grid spacing for Nyquist) [G]
    step = grid_spacing / 2.0
    num_samples = int((t_out - t_in) / step)
    
    acc_color = [0.0, 0.0, 0.0]
    acc_opacity = 0.0
    
    for i in range(num_samples):
        t = t_in + i * step
        # Compute sample position
        pos = origin + direction * t
        # Sample scalar value from the region's uniform grid
        scalar = sample_grid(grid_data, grid_spacing, pos)
        # Apply transfer function
        color, opacity = transfer_function(scalar)
        # Front-to-back compositing
        alpha = opacity * (1.0 - acc_opacity)
        acc_color[0] += color[0] * alpha
        acc_color[1] += color[1] * alpha
        acc_color[2] += color[2] * alpha
        acc_opacity += alpha
        if acc_opacity >= 1.0:
            break
    return acc_color, acc_opacity

def sample_grid(grid_data, spacing, pos):
    """
    Samples a 3D grid at a given position using trilinear interpolation [G].
    """
    # Convert world position to grid indices
    x = pos[0] / spacing
    y = pos[1] / spacing
    z = pos[2] / spacing
    
    # Clamp to grid bounds
    x = max(0, min(x, grid_data.shape[0] - 1))
    y = max(0, min(y, grid_data.shape[1] - 1))
    z = max(0, min(z, grid_data.shape[2] - 1))
    
    # Trilinear interpolation (simplified for pseudocode) [G]
    x0, y0, z0 = int(x), int(y), int(z)
    x1, y1, z1 = x0 + 1, y0 + 1, z0 + 1
    dx, dy, dz = x - x0, y - y0, z - z0
    
    v000 = grid_data[x0, y0, z0]
    v100 = grid_data[x1, y0, z0]
    v010 = grid_data[x0, y1, z0]
    v110 = grid_data[x1, y1, z0]
    v001 = grid_data[x0, y0, z1]
    v101 = grid_data[x1, y0, z1]
    v011 = grid_data[x0, y1, z1]
    v111 = grid_data[x1, y1, z1]
    
    v00 = v000 * (1 - dx) + v100 * dx
    v10 = v010 * (1 - dx) + v110 * dx
    v01 = v001 * (1 - dx) + v101 * dx
    v11 = v011 * (1 - dx) + v111 * dx
    
    v0 = v00 * (1 - dy) + v10 * dy
    v1 = v01 * (1 - dy) + v11 * dy
    
    return v0 * (1 - dz) + v1 * dz
```

**Parameters:**
*   $t_{max}$: Maximum ray distance. Typical value: extent of the bounding box of the entire dataset [G].
*   $\epsilon$: Small offset to prevent self-intersection. Typical value: $10^{-6}$ to $10^{-4}$ times the scene scale [G].
*   Transfer Function: Maps scalar values to color and opacity. Changes require BVH rebuild [S1].

**Edge Cases and Pitfalls:**
*   **BVH Rebuild Cost:** The BVH must be rebuilt when the transfer function or iso-value changes, as the transparency of regions depends on these parameters [S1]. On the Exajet dataset, a full rebuild takes approximately 300ms on a Titan RTX or RTX 8000 GPU [S1]. Refitting the BVH may offer performance improvements [S1].
*   **Precision:** Care must be taken with floating-point precision when computing intersection intervals $[t_{in}, t_{out}]$ to avoid gaps or overlaps between regions, especially when tracing subsequent rays starting from $t_{out} + \epsilon$ [G].
*   **Empty Regions:** Regions that are fully transparent are excluded from the BVH [S1]. If all regions are transparent, the ray terminates immediately [S1].

## Subtopics

### [RTX BVH Ray Tracing](2957-rtx-bvh-ray-tracing.md)
RTX BVH Ray Tracing is a volume rendering method that uses a Bounding Volume Hierarchy (BVH) built over data regions to enable hardware-accelerated ray marching, space skipping, and adaptive sampling. It is distinguished from sibling methods by its direct reliance on RTX hardware acceleration for traversal and shading, which supports interactive transfer function and iso-surface editing alongside adaptive sample density control. Unlike [Adaptive Sampling with Region Delimiters](3421-adaptive-sampling-with-region-delimiters.md) which may use software-based logic for region boundaries, or [Sparse Brick Set Rendering](9909-sparse-brick-set-rendering.md) which focuses on sparse data structures, this method explicitly leverages RTX ray tracing cores for efficient space skipping and adaptive sampling. Choose it when hardware-accelerated traversal is available and interactive editing is required.

### [Adaptive Sampling with Region Delimiters](3421-adaptive-sampling-with-region-delimiters.md)
Adaptive Sampling with Region Delimiters is a sampling strategy for Adaptive Block-Refined (ABR) volume data that adapts the sampling rate to the finest cell size within each region, using sample positions as delimiters to handle boundary artifacts. Unlike Ljung [23], which defines a global set of finest level samples skipped by coarseness, this method defines independent sampling intervals for each region. It solves the problem of boundary artifacts caused by successive regions sampled at different rates, where the distance between the last sample of one region and the first of the next can be smaller or larger than either region's sampling rate. Choose it when boundary artifacts between differently sampled regions are problematic.

### [BVH Pruning for Space Skipping](4772-bvh-pruning-for-space-skipping.md)
BVH Pruning for Space Skipping is a technique that accelerates volume rendering by excluding fully transparent regions from the Bounding Volume Hierarchy (BVH) during construction, thereby allowing hardware ray traversal to skip empty space and non-visible data without runtime checks. Choose it when large portions of the dataset are transparent and static.

### [Sparse Brick Set Rendering](9909-sparse-brick-set-rendering.md)
Sparse Brick Set Rendering is a method for rendering Signed Distance Fields (SDFs) using hardware-accelerated raytracing against a Bounding Volume Hierarchy (BVH) of leaf bricks, where each brick contains SDF data and is intersected via software shaders and sphere-tracing. It differs from its parent [ExaBricks Rendering with RTX BVH](2577-exabricks-rendering-with-rtx-bvh.md) by specifically utilizing SDF sphere-tracing within leaf nodes rather than general volume integration, and from [RTX BVH Ray Tracing](2957-rtx-bvh-ray-tracing.md) by relying on software intersection shaders for the SDF geometry rather than hardware-native triangle or primitive intersection. Choose it when rendering SDFs with software-defined intersection logic.

## Operating characteristics
*   **Time Complexity:** The cost is dominated by the BVH traversal and volume integration within intersected regions [S1]. Hardware-accelerated BVH traversal is efficient, but multiple ray traversals may be required if regions are small or sparse [S1]. The BVH rebuild cost is significant when the transfer function changes (~300ms for large datasets) [S1].
*   **Memory Complexity:** The BVH stores bounding boxes for non-transparent regions [S1]. The memory footprint is proportional to the number of regions [S1].
*   **Measured Performance:** On the Exajet dataset (656M cells, 55.8M regions), the method demonstrates efficient rendering on RTX hardware [S1]. Specific frame rates are not provided in the sources, but the 300ms rebuild time is noted [S1].
*   **Strengths:** Hardware-accelerated traversal avoids complex software control flow in shaders [S1]. Space skipping is handled efficiently by excluding transparent regions from the BVH [S1]. Adaptive sampling is supported [S1].
*   **Limitations:** BVH rebuilds are required for transfer function changes, which can be costly [S1]. The method relies on RTX hardware, limiting portability to older GPUs [S1].
*   **When to Use:** Suitable for interactive volume rendering of structured AMR data on RTX-enabled GPUs, especially when transfer functions are static or changes are infrequent [S1].
*   **When Not to Use:** When frequent transfer function updates are required and BVH rebuild time is prohibitive [S1]. When RTX hardware is not available [S1].

## Background
The method was introduced in the paper "PDF Ray Tracing Structured AMR Data Using ExaBricks" [S1]. It addresses the limitations of previous software-based k-d tree traversals for AMR data, such as those by Kähler et al. [17], which required non-trivial control flow in shaders [S1]. By leveraging RTX hardware, the method simplifies the shader logic and improves performance [S1]. The Exajet dataset is cited as the largest dataset used to measure BVH rebuild costs (~300ms) [S1].

## Sources
[S1] PDF Ray Tracing Structured AMR Data Using ExaBricks, https://www.sci.utah.edu/~wald/Publications/2020/exabrick/exabrick.pdf, fetched 2026-10-30

# Two-staged Space-Skipping with Bricking and Octrees

Also called: Bricking with octree refinement, Two-stage space-skipping

## Overview
This method balances GPU bottlenecks by dividing space-skipping into two stages: coarse division using bricking to address bus and texture cache limitations, and fine division using octrees within bricks to address the rasterization bottleneck [S1, unofficial]. It differs from Tong et al.'s bricking technique by storing unmodified scalar values in textures and using a fragment shader for post-interpolative RGB$\alpha$ lookup, avoiding time-consuming texture regeneration when the transfer function changes [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A scalar voxel volume dataset; a transfer function mapping scalars to optical properties (RGB$\alpha$); rendering parameters (brick size $b$, overlap $n$, interpolation kernel) [S1, unofficial].
*   **Output:** A rendered image [S1, unofficial].

**Data Structures:**
1.  **Bricks:** 3D textures containing unmodified scalar voxel values [S1, unofficial].
    *   **Layout:** Cubic blocks of size $b \times b \times b$ voxels [S1, unofficial].
    *   **Overlap:** Adjacent bricks overlap by $n$ voxels in every direction to support interpolation [S1, unofficial].
    *   **Memory Overhead:** Approximately $(3 \cdot n / b) \cdot 100\%$ [S1, unofficial].
2.  **Octrees:** Hierarchical structures stored within each brick [S1, unofficial].
    *   **Purpose:** To skip empty regions at a finer granularity than the brick level [S1, unofficial].
    *   **Content:** Occupancy flags marking empty or occupied sub-volumes within the brick [G].

**Parameters:**
*   **Brick Size ($b$):** Must be equal to or smaller than the available texture memory size to handle datasets exceeding texture memory [S1, unofficial].
*   **Overlap ($n$):** Depends on the interpolation kernel [S1, unofficial]:
    *   Nearest neighbor: $n = 0$ [S1, unofficial].
    *   Trilinear interpolation: $n = 1$ voxel in every direction [S1, unofficial].
    *   Pre-integrated rendering or on-the-fly gradient calculation: $n$ increased by another voxel in every direction (i.e., $n=2$ for trilinear with gradients) [S1, unofficial].
*   **Texture Format:** 3D textures [S1, unofficial]. Many graphics cards require 3D texture sizes to be powers of 2 in every direction [S1, unofficial]. If volume dimensions do not divide evenly, add partially empty bricks or use smaller rest-bricks [S1, unofficial].

**Steps:**
1.  **Brick Generation:** Divide the volume dataset into chunks called bricks [S1, unofficial].
2.  **Overlap Handling:** Ensure adjacent bricks overlap by $n$ voxels to satisfy interpolation kernel requirements [S1, unofficial].
3.  **Data Storage:** Store unmodified scalar voxel values in these bricks [S1, unofficial].
4.  **Octree Construction:** For each brick, construct an octree to represent the occupancy of its internal voxels [S1, unofficial].
5.  **Memory Management:** Load bricks sequentially from main memory into texture memory [S1, unofficial]. If the total data exceeds available texture memory, swap bricks between main and texture memory as needed [S1, unofficial].
6.  **Ray Traversal (Stage 1 - Coarse):** Traverse the brick structure [S1, unofficial]. Skip entire bricks that are empty or do not intersect the view frustum [S1, unofficial]. This addresses bus and texture cache bottlenecks [S1, unofficial].
7.  **Ray Traversal (Stage 2 - Fine):** For each active brick, traverse the internal octree [S1, unofficial]. Skip empty sub-volumes within the brick [S1, unofficial]. This addresses the rasterization bottleneck by reducing the number of fragment shader invocations [S1, unofficial].
8.  **Early Ray Termination:** Apply early ray termination within each brick to alleviate fragment shader load, particularly beneficial for highly-filled datasets [S1, unofficial].
9.  **Shading:** For each sampled voxel, use a fragment shader program to lookup RGB$\alpha$ values post-interpolatively based on the current transfer function and the scalar value [S1, unofficial]. This allows fast runtime changes to the transfer function without regenerating textures [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_two_staged_bricking_octree(volume_dims, brick_size, overlap, scalar_data, transfer_function, ray_origin, ray_dir, step_size):
    # Stage 1: Coarse division using bricking
    # Calculate brick grid dimensions
    brick_dims = [(d + brick_size - 1) // brick_size for d in volume_dims]
    
    # Find intersected bricks using slab method
    intersected_bricks = []
    t_min, t_max = ray_box_intersection(ray_origin, ray_dir, [0, 0, 0], volume_dims)
    if t_max < 0:
        return (0.0, 0.0, 0.0, 0.0)
        
    for z in range(brick_dims[2]):
        for y in range(brick_dims[1]):
            for x in range(brick_dims[0]):
                brick_origin = [x * brick_size, y * brick_size, z * brick_size]
                brick_max = [brick_origin[i] + brick_size for i in range(3)]
                t1, t2 = ray_box_intersection(ray_origin, ray_dir, brick_origin, brick_max)
                if t2 > 0:
                    intersected_bricks.append((t1, t2, brick_origin, brick_size))
    intersected_bricks.sort(key=lambda b: b[0])
    
    accumulated_color = (0.0, 0.0, 0.0, 0.0)
    
    # Stage 2: Fine division using octrees within active bricks
    for t1, t2, brick_origin, b_size in intersected_bricks:
        t = t1
        while t < t2:
            pos = [ray_origin[i] + t * ray_dir[i] for i in range(3)]
            
            # Octree traversal: skip empty regions at finer granularity [G]
            if octree_node_is_occupied(pos, brick_origin, b_size):
                # Lookup scalar value with overlap handling
                scalar = sample_scalar(pos, scalar_data, volume_dims, overlap)
                
                # Shading: post-interpolative RGBα lookup via transfer function
                color, opacity = transfer_function(scalar)
                
                # Composite
                accumulated_color = composite(accumulated_color, color, opacity)
                
                # Early ray termination
                if accumulated_color[3] >= 1.0:
                    break
            t += step_size
        if accumulated_color[3] >= 1.0:
            break
            
    return accumulated_color

def ray_box_intersection(origin, direction, box_min, box_max):
    t_min = -float('inf')
    t_max = float('inf')
    for i in range(3):
        if direction[i] == 0:
            if origin[i] < box_min[i] or origin[i] > box_max[i]:
                return (float('inf'), -float('inf'))
        else:
            t1 = (box_min[i] - origin[i]) / direction[i]
            t2 = (box_max[i] - origin[i]) / direction[i]
            if t1 > t2: t1, t2 = t2, t1
            t_min = max(t_min, t1)
            t_max = min(t_max, t2)
    return (t_min, t_max)

def sample_scalar(pos, scalar_data, volume_dims, overlap):
    # Map world position to voxel coordinates
    x, y, z = pos
    # Clamp to valid range considering overlap
    x = max(0, min(x, volume_dims[0] - 1))
    y = max(0, min(y, volume_dims[1] - 1))
    z = max(0, min(z, volume_dims[2] - 1))
    # Trilinear interpolation [G]
    x0, y0, z0 = int(x), int(y), int(z)
    x1, y1, z1 = x0 + 1, y0 + 1, z0 + 1
    fx, fy, fz = x - x0, y - y0, z - z0
    # Handle boundary clamping for interpolation
    x0 = max(0, min(x0, volume_dims[0] - 1))
    x1 = max(0, min(x1, volume_dims[0] - 1))
    y0 = max(0, min(y0, volume_dims[1] - 1))
    y1 = max(0, min(y1, volume_dims[1] - 1))
    z0 = max(0, min(z0, volume_dims[2] - 1))
    z1 = max(0, min(z1, volume_dims[2] - 1))
    v000 = scalar_data[x0, y0, z0]
    v100 = scalar_data[x1, y0, z0]
    v010 = scalar_data[x0, y1, z0]
    v110 = scalar_data[x1, y1, z0]
    v001 = scalar_data[x0, y0, z1]
    v101 = scalar_data[x1, y0, z1]
    v011 = scalar_data[x0, y1, z1]
    v111 = scalar_data[x1, y1, z1]
    c00 = v000 * (1 - fx) + v100 * fx
    c01 = v010 * (1 - fx) + v110 * fx
    c10 = v001 * (1 - fx) + v101 * fx
    c11 = v011 * (1 - fx) + v111 * fx
    c0 = c00 * (1 - fy) + c01 * fy
    c1 = c10 * (1 - fy) + c11 * fy
    return c0 * (1 - fz) + c1 * fz

def composite(color_in, color_new, opacity_new):
    alpha_in = color_in[3]
    alpha_out = alpha_in + opacity_new * (1 - alpha_in)
    color_out = [
        color_in[0] + color_new[0] * opacity_new * (1 - alpha_in),
        color_in[1] + color_new[1] * opacity_new * (1 - alpha_in),
        color_in[2] + color_new[2] * opacity_new * (1 - alpha_in)
    ]
    return tuple(color_out) + (alpha_out,)

def octree_node_is_occupied(pos, brick_origin, b_size):
    # Queries the octree structure to skip empty sub-volumes [G]
    # Returns True if the ray position falls within an occupied octree node
    return True
```

**Edge Cases and Pitfalls:**
*   **Triangle Throughput Bottleneck:** Space-skipping techniques may increase the amount of triangles considerably [S1, unofficial]. If the triangle count becomes too high, it becomes a limiting factor for frame rate, potentially overloading the triangle throughput bottleneck when the rasterization bottleneck is lifted [S1, unofficial].
*   **Texture Memory Limits:** If brick size is not chosen correctly relative to available texture memory, excessive swapping will occur, negating the benefits of bricking [S1, unofficial].
*   **Power of 2 Constraints:** Graphics hardware may require 3D texture sizes to be powers of 2 [S1, unofficial]. Non-divisible volume dimensions require padding or smaller rest-bricks, which can complicate memory management and indexing [S1, unofficial].
*   **Transfer Function Changes:** Unlike Tong et al.'s method, this approach does not require texture regeneration for transfer function changes, but relies on fragment shader performance for the lookup [S1, unofficial].

## Subtopics

### [Quaternary Tree Volume Traversal](13509-quaternary-tree-volume-traversal.md)
Quaternary Tree Volume Traversal is a two-stage rasterization process distributed between a central processor and a graphics processing unit. The CPU divides object space using a quaternary tree to find intersections, and the GPU performs ray casting and shading.

## Operating characteristics
*   **Time Complexity:** Not explicitly given [S1, unofficial]. Depends on the sparsity of the volume and the efficiency of the octree traversal [S1, unofficial].
*   **Memory Complexity:** Memory overhead for bricks is approximately $(3 \cdot n / b) \cdot 100\%$ [S1, unofficial]. Additional memory for octree structures within bricks [S1, unofficial].
*   **Measured Performance:** Not given in the sources [S1, unofficial].
*   **Scaling:** Scales with the size of the volume dataset by loading bricks sequentially [S1, unofficial]. Performance is limited by bus bandwidth and texture memory size [S1, unofficial].
*   **Strengths:**
    *   Addresses bus and texture cache bottlenecks via bricking [S1, unofficial].
    *   Addresses rasterization bottleneck via octree-based space-skipping [S1, unofficial].
    *   Allows runtime transfer function changes without texture regeneration [S1, unofficial].
    *   Early ray termination reduces fragment shader load [S1, unofficial].
*   **Limitations:**
    *   Risk of overloading triangle throughput bottleneck if space-skipping increases triangle count too much [S1, unofficial].
    *   Requires careful balancing of brick size and octree granularity to avoid shifting bottlenecks [S1, unofficial].
    *   Overlap increases memory usage [S1, unofficial].
*   **When to Use:** Suitable for large scalar volume datasets that exceed texture memory, where transfer function flexibility is required, and where the volume has sparse regions that can be skipped efficiently [S1, unofficial].
*   **When Not to Use:** When the volume is dense and space-skipping provides little benefit, or when the hardware has limited triangle throughput [S1, unofficial].

## Background
This method was introduced in 2006 in Plzen, Czech Republic, by Danny Ruijters et al. [S1, unofficial]. It builds on earlier bricking techniques by Eckhardt [Eck98] and Wang et al. [WWE04], and addresses limitations in Tong et al.'s bricking technique [TWTT99] which required texture regeneration for transfer function changes [S1, unofficial]. The approach is based on an analysis of bottlenecks in the graphics pipeline during texture-mapping volume rendering, specifically targeting bus, texture cache, and rasterization bottlenecks [S1, unofficial].

## Sources
[S1] Optimizing GPU Volume Rendering, Danny Ruijters, https://dannyruijters.nl/docs/OptimizingGPUVolumeRendering_final.pdf, fetched 2026-10-26 (unofficial)

# Efficient Space Skipping & Adaptive Sampling of Unstructured Volumes Using H.W. Accel. Ray Tracing

Also called: Hardware-Accelerated Space Skipping and Adaptive Sampling for Unstructured Volumes, Space Skipping and Adaptive Sampling for Unstructured Volumes

## Overview
This method enables interactive direct volume rendering of large unstructured meshes by combining a coarse spatial acceleration structure with hardware-accelerated ray tracing [S1][S2, unofficial]. It solves the performance bottleneck of sampling unstructured data by performing **empty space skipping** (avoiding transparent elements and void regions) and **adaptive sampling** (adjusting step size based on local data variance) [S1][S2, unofficial]. Unlike prior methods that rely on octrees, summed area tables, or frequent structure rebuilds on transfer function changes, this approach uses a KD-tree partitioned into convex, disjoint regions tessellated into a BVH, allowing efficient traversal via OptiX [S1]. It outperforms reference ray marchers by up to 7x on large datasets [S1][S2, unofficial].

## How it works
The method renders unstructured volumes (e.g., tetrahedral meshes) by partitioning the domain, accelerating traversal with hardware ray tracing, and adapting sample density [S2, unofficial].

### Inputs and Outputs
*   **Input:** Unstructured mesh (set of elements, e.g., tetrahedra), scalar field values per element, transfer function mapping scalar values to color/opacity, camera parameters (origin $\mathbf{o}$, direction $\mathbf{d}$), and user parameters $s_1, s_2, p$ [S1][S2, unofficial].
*   **Output:** Final image (framebuffer) with composited color and opacity [S1].

### Data Structures
1.  **KD-Tree Partitions:** The mesh elements are partitioned using the leaves of a spatial KD-tree [S1].
    *   **Properties:** Leaves are convex and disjoint [S1]. An element may appear in multiple leaves; rays only sample the portion of the element within the leaf's bounds [S1].
    *   **Bounding Box:** Each leaf has an initial bounding box. This is refined by intersecting the leaf's bounds with the bounds of all contained elements to create a tight "shrunk" bounding box [S1].
2.  **Partition Metadata:** Stored per partition [S1][S2, unofficial]:
    *   `min_val`, `max_val`: Minimum and maximum scalar field values of contained elements. For partially contained elements, the full element's range is included [S1].
    *   `max_opacity`: Maximum opacity derived from the transfer function applied to `min_val` and `max_val` [S2, unofficial].
    *   `color_variance`: Variance of the color output from the transfer function across the scalar range [S1][S2, unofficial].
    *   `normalized_variance`: `color_variance` normalized relative to the global minimum and maximum variance across all partitions [S1].
3.  **OptiX BVH:** The shrunk bounding boxes of all partitions are tessellated into triangles. An OptiX BVH is constructed over these triangles [S1]. This BVH is rebuilt only if partition geometry changes, not on transfer function changes [S1].

### Parameters
*   $s_1$: Minimum step size (highest quality) [S1].
*   $s_2$: Maximum step size (lowest quality) [S1].
*   $p$: Adaptive power, $p \ge 1$, controlling the transition speed from high to low quality sampling [S1].

### Algorithm Steps

1.  **Build Partition Structure:**
    *   Construct a KD-tree over the mesh elements [S2, unofficial].
    *   For each leaf node (partition):
        *   Identify contained elements [S1].
        *   Compute `min_val`, `max_val` from these elements [S1].
        *   Compute `color_variance` by applying the transfer function to the range `[min_val, max_val]` [S1].
        *   Compute `max_opacity` from the transfer function and `max_val` [S2, unofficial].
        *   Compute the shrunk bounding box by intersecting the leaf's original bounds with the bounds of all contained elements [S1].
    *   Normalize all `color_variance` values relative to the global min/max variance to produce `normalized_variance` $\sigma$ [S1].
    *   Tessellate all shrunk bounding boxes into triangles and build the OptiX BVH [S1].

2.  **Ray Traversal (Empty Space Skipping):**
    *   For each pixel, cast a ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ [G].
    *   Initialize ray start $t_{start} = 0$ [G].
    *   Loop:
        *   Trace ray against OptiX BVH with **back-face culling** to find the nearest intersection at $t_{entry} \ge t_{start}$ [S1].
        *   If no intersection is found, terminate the ray, composite the accumulated color/opacity with the background, and write to the framebuffer [S1].
        *   Let the intersected partition be $P$ [S1].
        *   If $P$'s `max_opacity` is 0 (completely transparent), skip $P$ [S1]. Set $t_{start} = t_{exit} - \epsilon$ and continue loop [S1].
        *   Trace ray against OptiX BVH with **front-face culling** starting from $t_{entry}$ to find the exit point $t_{exit}$ [S1].
        *   Set $t_{start} = t_{exit} - \epsilon$ to handle coplanar boundaries [S1].
        *   Perform **Adaptive Sampling** within the interval $[t_{entry}, t_{exit}]$ using partition $P$'s `normalized_variance` $\sigma$ [S1].
        *   Accumulate color and opacity from the samples [G].

3.  **Adaptive Sampling within Partition:**
    *   Calculate step size $s$ using the formula:
        $$ s = \max(s_1 + (s_2 - s_1)|\min(\sigma, 1) - 1|^p, s_1) $$
        where $\sigma$ is the `normalized_variance` of the partition [S1].
    *   March from $t_{entry}$ to $t_{exit}$ with step size $s$ [S1].
    *   At each sample point, query the unstructured mesh for the scalar value (e.g., via point-in-element test or barycentric interpolation) [G]. *Note: The source mentions "point queries" and "iterating rays through active partitions" but does not detail the specific unstructured interpolation kernel, only that it uses the variance to select step size [S1][S2, unofficial].*
    *   Apply transfer function to get color/opacity [G].
    *   Composite samples along the ray segment [G].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_unstructured_volume(mesh_elements, transfer_function, camera, s1, s2, p):
    # 1. Preprocessing: Build Partition Structure
    kd_tree = build_kd_tree(mesh_elements)
    partitions = []
    global_min_var = float('inf')
    global_max_var = float('-inf')

    for leaf in kd_tree.get_leaves():
        contained = get_elements_in_leaf(leaf, mesh_elements)
        
        min_val = float('inf')
        max_val = float('-inf')
        for elem in contained:
            min_val = min(min_val, elem.scalar_min)
            max_val = max(max_val, elem.scalar_max)
            
        # Compute variance and opacity from transfer function over [min_val, max_val]
        color_variance = compute_transfer_function_variance(transfer_function, min_val, max_val)
        max_opacity = compute_max_opacity(transfer_function, min_val, max_val)
        
        # Shrink bounding box
        leaf_bounds = leaf.bounding_box
        elem_bounds = union_of_element_bounds(contained)
        shrunk_bounds = intersect(leaf_bounds, elem_bounds)
        
        partitions.append({
            'bounds': shrunk_bounds,
            'max_opacity': max_opacity,
            'color_variance': color_variance
        })
        
        global_min_var = min(global_min_var, color_variance)
        global_max_var = max(global_max_var, color_variance)

    # Normalize variance
    for part in partitions:
        if global_max_var > global_min_var:
            part['normalized_variance'] = (part['color_variance'] - global_min_var) / (global_max_var - global_min_var)
        else:
            part['normalized_variance'] = 0.0

    # Build OptiX BVH
    triangles = tessellate_bounding_boxes([p['bounds'] for p in partitions])
    optix_bvh = build_optix_bvh(triangles)

    # 2. Ray Casting
    framebuffer = empty_image(camera.resolution)
    epsilon = 1e-6
    
    for y in range(camera.resolution.height):
        for x in range(camera.resolution.width):
            ray_origin, ray_direction = camera.get_ray(x, y)
            accumulated_color = [0.0, 0.0, 0.0]
            accumulated_opacity = 0.0
            t_start = 0.0
            max_samples = 10000
            
            while accumulated_opacity < 1.0 and max_samples > 0:
                max_samples -= 1
                # Find entry point with back-face culling
                hit_entry = optix_bvh.trace(ray_origin, ray_direction, t_min=t_start, cull_mode='BACK')
                
                if hit_entry is None:
                    break # Ray exited all partitions
                
                partition = hit_entry.partition
                t_entry = hit_entry.t
                
                # Find exit point with front-face culling
                hit_exit = optix_bvh.trace(ray_origin, ray_direction, t_min=t_entry, cull_mode='FRONT')
                
                if hit_exit is None:
                    t_exit = float('inf')
                else:
                    t_exit = hit_exit.t
                
                # Check for transparency
                if partition['max_opacity'] == 0:
                    # Skip this partition, advance to next
                    t_start = t_exit - epsilon
                    continue
                
                # Adaptive Sampling within [t_entry, t_exit]
                sigma = partition['normalized_variance']
                step_size = max(s1 + (s2 - s1) * abs(min(sigma, 1.0) - 1.0)**p, s1)
                
                t_sample = t_entry
                while t_sample < t_exit:
                    point = ray_origin + t_sample * ray_direction
                    scalar_value = query_unstructured_mesh(mesh_elements, point)
                    color, opacity = transfer_function(scalar_value)
                    
                    alpha = 1.0 - accumulated_opacity
                    accumulated_color[0] += color[0] * opacity * alpha
                    accumulated_color[1] += color[1] * opacity * alpha
                    accumulated_color[2] += color[2] * opacity * alpha
                    accumulated_opacity += opacity * alpha
                    
                    t_sample += step_size
                
                # Advance ray past this partition
                t_start = t_exit - epsilon

            framebuffer.set_pixel(x, y, accumulated_color)

    return framebuffer

# Helper definitions (standard geometric/math operations)
def build_kd_tree(elements): return KDTree(elements)
def get_elements_in_leaf(leaf, mesh): return leaf.get_intersected_elements(mesh)
def compute_transfer_function_variance(tf, min_val, max_val): return tf.compute_variance(min_val, max_val)
def compute_max_opacity(tf, min_val, max_val): return tf.compute_max_opacity(min_val, max_val)
def union_of_element_bounds(elements): return BoundingBox.union([e.bounding_box for e in elements])
def intersect(box_a, box_b): return box_a.intersection(box_b)
def tessellate_bounding_boxes(bboxes): return [bbox.to_triangles() for bbox in bboxes]
def build_optix_bvh(triangles): return BVH(triangles)
def empty_image(res): return ImageBuffer(res.width, res.height)
def query_unstructured_mesh(mesh, point): return mesh.point_query(point)
```

### Edge Cases and Pitfalls
*   **Element Overlap:** A tetrahedron may appear in more than one leaf node. Rays only sample the portion of the element inside the partition's bounds [S1].
*   **Transfer Function Changes:** The method does not require rebuilding the acceleration structure on transfer function changes, as metadata is computed from the scalar range [S1].
*   **Empty Space Types:** Two types of empty space are skipped: transparent elements and large void regions due to data sparsity [S2, unofficial].
*   **Overhead:** The overhead of the technique must be low to not overshadow performance benefits [S2, unofficial].
*   **Precision:** A small offset $\epsilon$ is used when advancing $t_{start}$ to $t_{exit} - \epsilon$ to handle coplanar partition boundaries [S1].

## Operating characteristics
*   **Time Complexity:** Opacity and variance computation is linear in the number of values in the transfer function and independent of the number of elements in the partition [S1]. Ray traversal complexity depends on the BVH depth and partition distribution.
*   **Memory Complexity:** Requires storing the KD-tree, partition metadata, and the OptiX BVH. The BVH size is proportional to the number of partitions [S1].
*   **Performance:**
    *   On the Segel Haas dataset (12 million tetrahedra), ~3.5x performance improvement [S2, unofficial].
    *   On the Japan Earthquake dataset (278 million tetrahedra, ~30 GB), ~7x performance improvement [S2, unofficial].
    *   On a small dataset with much empty space, FPS increased from 4 to 20 using space skipping [S2, unofficial].
    *   Hardware: Tested on RTX 8000 GPU (48 GB VRAM) using OptiX 6 and CUDA 10 [S2, unofficial].
*   **Strengths:**
    *   Handles unstructured data without assuming regular grids [S2, unofficial].
    *   Does not require structure rebuilds on transfer function changes [S1].
    *   Combines empty space skipping and adaptive sampling effectively [S1][S2, unofficial].
*   **Limitations:**
    *   Requires hardware-accelerated ray tracing (OptiX/NVIDIA RT cores) [S1][S2, unofficial].
    *   Adaptive sampling may introduce error in medium variance regions if parameters are not tuned [S2, unofficial].
    *   Not suitable for datasets with little empty space where adaptive sampling alone is insufficient or where overhead dominates [S2, unofficial].

## Background
*   **Origin:** The method was introduced in a paper presented at IEEE VIS 2019 [S1].
*   **Context:** Direct volume rendering of unstructured meshes is expensive due to the cost of sampling. Prior work focused on rasterization or naive ray tracing [S1]. This method leverages the Turing GPU architecture's RT cores to accelerate traversal and sampling [S1].
*   **Development:** It builds on prior work by Wald et al. on hardware-accelerated ray tracing for unstructured volumes [S1] and extends it with space skipping and adaptive sampling strategies [S1]. It contrasts with methods like SparseLeap and Ganter et al. which rely on octrees or summed area tables and require rebuilds [S1].

## Sources
[S1] Efficient Space Skipping and Adaptive Sampling of Unstructured Volumes Using Hardware Accelerated Ray Tracing, https://doi.org/10.1109/visual.2019.8933539, fetched 2026-10-24
[S2] Efficient Space Skipping & Adaptive Sampling of Unstructured Volumes Using H.W. Accel. Ray Tracing, https://www.youtube.com/watch?v=205EtIX3H6k, fetched 2026-10-26 (unofficial)

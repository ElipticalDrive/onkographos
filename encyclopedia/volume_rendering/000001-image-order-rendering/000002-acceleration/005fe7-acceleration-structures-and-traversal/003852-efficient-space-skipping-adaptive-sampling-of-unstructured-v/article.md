# Efficient Space Skipping & Adaptive Sampling of Unstructured Volumes Using H.W. Accel. Ray Tracing

Also called: Hardware-Accelerated Space Skipping and Adaptive Sampling for Unstructured Volumes, Space Skipping and Adaptive Sampling for Unstructured Volumes

## Overview
This method enables interactive direct volume rendering of large unstructured meshes by combining a coarse spatial acceleration structure with hardware-accelerated ray tracing [S1][S2, unofficial]. It solves the performance bottleneck of sampling unstructured data by performing empty space skipping (avoiding transparent elements and void regions) and adaptive sampling (adjusting step size based on local data variance) [S1][S2, unofficial]. Unlike prior methods that rely on octrees, summed area tables, or frequent structure rebuilds on transfer function changes, this approach uses a KD-tree partitioned into convex, disjoint regions tessellated into a BVH, allowing efficient traversal via OptiX [S1]. It outperforms reference ray marchers by up to 7x on large datasets [S1][S2, unofficial].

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
    *   `scalar_range`: Minimum and maximum scalar field values of contained elements. For partially contained elements, the full element's range is included [S1].
    *   `max_opacity`: Maximum opacity derived from the transfer function applied to `scalar_range` [S2, unofficial].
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
        *   Compute and store the scalar field value range for contained elements [S1].
        *   Compute `color_variance` by applying the transfer function to the scalar range [S1].
        *   Compute `max_opacity` from the transfer function and scalar range [S2, unofficial].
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
    # Partition mesh elements using leaves of a spatial KD-tree
    partitions = build_kd_tree_partitions(mesh_elements)
    
    global_min_var = float('inf')
    global_max_var = float('-inf')
    
    for leaf in partitions:
        contained = get_elements_in_leaf(leaf, mesh_elements)
        
        # Compute and store the scalar field value range for contained elements
        # For partially contained elements, include the value range of the entire element
        scalar_range = compute_scalar_range(contained)
        
        # Compute opacity and variance from transfer function over the scalar range
        color_variance = compute_transfer_function_variance(transfer_function, scalar_range)
        max_opacity = compute_transfer_function_max_opacity(transfer_function, scalar_range)
        
        # Shrink bounding box: intersection of leaf bounds and contained element bounds
        leaf_bounds = leaf.bounding_box
        elem_bounds = union_element_bounds(contained)
        shrunk_bounds = intersect_boxes(leaf_bounds, elem_bounds)
        
        leaf.metadata = {
            'bounds': shrunk_bounds,
            'max_opacity': max_opacity,
            'color_variance': color_variance
        }
        
        global_min_var = min(global_min_var, color_variance)
        global_max_var = max(global_max_var, color_variance)

    # Normalize variance relative to global min/max
    for leaf in partitions:
        if global_max_var > global_min_var:
            leaf.metadata['normalized_variance'] = (leaf.metadata['color_variance'] - global_min_var) / (global_max_var - global_min_var)
        else:
            leaf.metadata['normalized_variance'] = 0.0

    # Tessellate shrunk bounding boxes into triangles and build acceleration structure
    triangles = tessellate_boxes([leaf.metadata['bounds'] for leaf in partitions])
    partition_bvh = build_bvh(triangles)

    # 2. Ray Casting
    framebuffer = create_image(camera.resolution.width, camera.resolution.height)
    epsilon = 1e-6
    
    for y in range(camera.resolution.height):
        for x in range(camera.resolution.width):
            ray_origin, ray_direction = camera.get_ray(x, y)
            accumulated_color = [0.0, 0.0, 0.0]
            accumulated_opacity = 0.0
            t_start = 0.0
            
            while accumulated_opacity < 1.0:
                # Find entry point with back-face culling
                hit_entry = trace_ray_against_bvh(partition_bvh, ray_origin, ray_direction, t_min=t_start, cull_mode='BACK')
                
                if hit_entry is None:
                    break # No partition found, terminate ray
                
                partition = hit_entry.partition
                t_entry = hit_entry.t
                
                # Find exit point with front-face culling
                hit_exit = trace_ray_against_bvh(partition_bvh, ray_origin, ray_direction, t_min=t_entry, cull_mode='FRONT')
                
                if hit_exit is None:
                    t_exit = float('inf')
                else:
                    t_exit = hit_exit.t
                
                # Check for transparency
                if partition.metadata['max_opacity'] == 0:
                    # Skip transparent partition, advance ray
                    t_start = t_exit - epsilon
                    continue
                
                # Adaptive Sampling within [t_entry, t_exit]
                sigma = partition.metadata['normalized_variance']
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
def build_kd_tree_partitions(elements):
    # Returns a list of leaf nodes representing convex, disjoint partitions
    return KDTree(elements).leaves

def get_elements_in_leaf(leaf, mesh):
    return [elem for elem in mesh if intersects(leaf.bounding_box, elem.bounding_box)]

def compute_scalar_range(elements):
    min_val = float('inf')
    max_val = float('-inf')
    for elem in elements:
        min_val = min(min_val, elem.scalar_min)
        max_val = max(max_val, elem.scalar_max)
    return (min_val, max_val)

def compute_transfer_function_variance(tf, scalar_range):
    # Computes variance of color output from transfer function across the scalar range
    return tf.compute_variance(scalar_range[0], scalar_range[1])

def compute_transfer_function_max_opacity(tf, scalar_range):
    return tf.compute_max_opacity(scalar_range[0], scalar_range[1])

def union_element_bounds(elements):
    min_x, min_y, min_z = float('inf'), float('inf'), float('inf')
    max_x, max_y, max_z = float('-inf'), float('-inf'), float('-inf')
    for elem in elements:
        b = elem.bounding_box
        min_x, min_y, min_z = min(min_x, b.min_x), min(min_y, b.min_y), min(min_z, b.min_z)
        max_x, max_y, max_z = max(max_x, b.max_x), max(max_y, b.max_y), max(max_z, b.max_z)
    return Box(min_x, min_y, min_z, max_x, max_y, max_z)

def intersect_boxes(box_a, box_b):
    min_x = max(box_a.min_x, box_b.min_x)
    min_y = max(box_a.min_y, box_b.min_y)
    min_z = max(box_a.min_z, box_b.min_z)
    max_x = min(box_a.max_x, box_b.max_x)
    max_y = min(box_a.max_y, box_b.max_y)
    max_z = min(box_a.max_z, box_b.max_z)
    return Box(min_x, min_y, min_z, max_x, max_y, max_z)

def tessellate_boxes(bboxes):
    triangles = []
    for box in bboxes:
        triangles.extend(box.to_triangles())
    return triangles

def build_bvh(triangles):
    # Constructs a Bounding Volume Hierarchy over the triangles
    return BVH(triangles)

def trace_ray_against_bvh(bvh, origin, direction, t_min, cull_mode):
    # Traces ray against BVH with specified culling, returns nearest hit or None
    return bvh.intersect(origin, direction, t_min, cull_mode)

def create_image(width, height):
    return [[None for _ in range(width)] for _ in range(height)]

def query_unstructured_mesh(mesh, point):
    # Performs point-in-element test or barycentric interpolation to find scalar value
    return mesh.point_query(point)

class Box:
    def __init__(self, min_x, min_y, min_z, max_x, max_y, max_z):
        self.min_x, self.min_y, self.min_z = min_x, min_y, min_z
        self.max_x, self.max_y, self.max_z = max_x, max_y, max_z
    def to_triangles(self):
        # Returns list of triangles forming the box surface
        return [] # Placeholder for standard box tessellation logic
```

### Edge Cases and Pitfalls
*   **Element Overlap:** A tetrahedron may appear in more than one leaf node. Rays only sample the portion of the element inside the partition's bounds [S1].
*   **Transfer Function Changes:** The method does not require rebuilding the acceleration structure on transfer function changes, as metadata is computed from the scalar range [S1].
*   **Empty Space Types:** Two types of empty space are skipped: transparent elements and large void regions due to data sparsity [S2, unofficial].
*   **Overhead:** The overhead of the technique must be low to not overshadow performance benefits [S2, unofficial].
*   **Precision:** A small offset $\epsilon$ is used when advancing $t_{start}$ to $t_{exit} - \epsilon$ to handle coplanar partition boundaries [S1].

## Operating characteristics
*   **Time Complexity:** Opacity and variance computation is linear in the number of values in the transfer function and independent of the number of elements in the partition [S1]. Ray traversal complexity depends on the BVH depth and partition distribution.
*   **Memory Complexity:** Requires storing the KD-tree, partition metadata, and the OptiX BVH. Not given in the sources.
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

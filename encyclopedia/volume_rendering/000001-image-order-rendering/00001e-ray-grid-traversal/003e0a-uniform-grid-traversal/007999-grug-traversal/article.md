# GrUG Traversal

Also called: GrUG, Grid Uniform Grid, Group Uniform Grid

## Overview
GrUG is a two-stage hybrid acceleration structure that combines a fixed-hardware uniform grid for coarse ray localization with a user-defined software traversal algorithm for fine-grained intersection testing within grouped cells [S1]. It solves the performance bottleneck of starting software traversal at the root of a large scene by breaking the scene into non-overlapping "GrUG groups" that serve as independent root nodes for the software algorithm [S1]. Unlike standalone uniform grids, which lack geometric adaptability, GrUG groups similar cells to adapt to scene geometry, reducing traversal steps by an average of 32.5X compared to software-only kd-tree traversal [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Ray origin $\mathbf{o}$, ray direction $\mathbf{d}$, scene geometry, and a pre-built GrUG structure [S1].
*   **Output:** Intersection point, normal, material data, or "no hit" [S1].

**Data Structures:**
1.  **Hash Table:** Stores pointers to GrUG group nodes [S1]. The table is indexed by a hash of the ray's position and resides in on-chip cache [S1].
2.  **GrUG Group Node:** Contains the axis-aligned bounding box (AABB) of the uniform grid cells contained in the group [S1]. It points to the root of the user-defined tree (e.g., kd-tree leaf nodes) for that group [S1].
3.  **Uniform Grid:** Implicitly defined by the hash function [S1]. Supports a maximum resolution of $512 \times 512 \times 512$ (9 bits per axis) [S1].

**Parameters:**
*   **Grid Resolution:** Maximum $512^3$. Smaller grids are supported by truncating the least significant bits of the hash output [S1].
*   **Coordinate Range:** All scene coordinates must be scaled to fit within $[-1.0, 1.0]$ [S1].
*   **$t_{min}$:** Start of the valid ray segment inside the current GrUG group. Initialized to $0.0$ for new rays or set to $t_{max}$ from the previous traversal step [S1].
*   **$t_{max}$:** End of the valid ray segment inside the current GrUG group. Computed from the group's bounding box [S1].

**Algorithm Steps:**
1.  **Ray Initialization:** For a new ray, set $t_{min} = 0.0$. For a continuing ray, set $t_{min} = t_{max}$ from the previous iteration [S1].
2.  **Ray Projection:** If continuing a ray, project the ray origin forward by $t_{min}$ to exit the previous GrUG grouping. Create a copy of the ray for this projection to preserve the original ray state [S1].
3.  **Hardware Hash Lookup:**
    *   Compute the hash of the projected ray's position $(x, y, z)$ to determine the uniform grid cell ID [S1].
    *   The hash function hardware uses integer subtraction and shift registers on the floating-point representation of the coordinates [S1].
    *   Read the hash table entry from on-chip cache using the cell ID as the memory address/offset [S1]. This entry points to the GrUG Group Node [S1].
    *   *Pitfall Handling:* The hash function has specific failure cases for floating-point values in ranges $[0.5, 0.503906]$, $[-0.5, -0.503906]$, and near $\pm 0.25$, where fraction bits are zero or exponential values cause a hash of zero. Truncation correction is applied to the $\pm 0.5$ range to ensure unique cell IDs [S1].
4.  **Bounding Box Computation:** Programmable processors read the bounding box of the GrUG Group Node from device memory. Compute $t_{max}$ for the ray within this bounding box [S1].
5.  **User-Defined Traversal:** Perform the software traversal (e.g., kd-tree) and ray-triangle intersection tests within the bounds $[t_{min}, t_{max}]$ using the root node from the GrUG Group Node [S1].
6.  **Loop Condition:**
    *   If a hit is found, break and shade.
    *   If no hit is found, set $t_{min} = t_{max}$ and repeat from Step 2 to traverse the next GrUG group [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def grug_traverse(ray_origin, ray_direction, scene_hash_table, scene_groups, scene_bbox):
    # Initialize t_min for new rays or continuing rays
    t_min = 0.0
    # Compute global exit t from scene bounding box
    t_abs_max = compute_t_max_aabb(scene_bbox, ray_origin, ray_direction)

    while t_min < t_abs_max:
        # 1. Project ray forward by t_min to exit previous group
        projected_origin_x = ray_origin.x + t_min * ray_direction.x
        projected_origin_y = ray_origin.y + t_min * ray_direction.y
        projected_origin_z = ray_origin.z + t_min * ray_direction.z

        # 2. Hardware Hash Lookup
        # Compute cell ID from projected position using fixed hardware
        # Hardware uses integer subtraction and shift registers on FP representation
        # Supports [-1.0, 1.0] with truncation correction for ±0.5 and ±0.25 ranges [S1]
        cell_id = hash_function(projected_origin_x, projected_origin_y, projected_origin_z)

        # Read group node from hash table (on-chip cache)
        group_node = scene_hash_table[cell_id]

        # 3. Compute t_max for the current group
        # Read bounding box from device memory and compute ray exit t
        bbox = group_node.bbox
        t_max = compute_t_max_aabb(bbox, ray_origin, ray_direction)

        # 4. User-Defined Traversal (e.g., kd-tree)
        # Traverse the tree rooted at group_node.tree_root within [t_min, t_max]
        hit = user_defined_traversal(ray_origin, ray_direction, group_node.tree_root, t_min, t_max)

        if hit is not None:
            return hit
        else:
            # No hit in this group; advance t_min to exit this group
            t_min = t_max

    return None

def compute_t_max_aabb(aabb, origin, direction):
    # Standard slab method for ray-AABB intersection exit t [G]
    t_enter = 0.0
    t_exit = float('inf')
    for i in range(3):
        if direction[i] == 0:
            if origin[i] < aabb.min[i] or origin[i] > aabb.max[i]:
                return float('inf')
        else:
            t1 = (aabb.min[i] - origin[i]) / direction[i]
            t2 = (aabb.max[i] - origin[i]) / direction[i]
            t_enter = max(t_enter, min(t1, t2))
            t_exit = min(t_exit, max(t1, t2))
    return t_exit

def hash_function(x, y, z):
    # Hardware-specific hash mapping [-1.0, 1.0] to 9-bit cell IDs per axis [S1]
    # Actual implementation uses integer subtraction and shift registers with
    # truncation correction for floating-point ranges [0.5, 0.503906],
    # [-0.5, -0.503906], and near ±0.25 to avoid zero-hash collisions [S1]
    # Placeholder mapping for software simulation:
    scale = 255.0
    ix = int((x + 1.0) * scale) & 0x1FF
    iy = int((y + 1.0) * scale) & 0x1FF
    iz = int((z + 1.0) * scale) & 0x1FF
    return (ix << 18) | (iy << 9) | iz

def user_defined_traversal(origin, direction, tree_root, t_min, t_max):
    # User-defined software traversal (e.g., kd-tree) with ray-triangle intersection
    # within bounds [t_min, t_max]. Returns hit data or None.
    # Implementation depends on the chosen acceleration structure [S1]
    pass
```

## Operating characteristics
*   **Throughput:** The hardware pipeline supports 1 ray per clock cycle per stage. Stages can be vectorized for higher throughput [S1].
*   **Performance:** Reduces executed instructions for traversal by 2.15X for visible rays compared to software kd-tree [S1]. Reduces memory bandwidth by 1.3X [S1]. Average speedup of 1.6X over Radius-CUDA, with a max of 2.74X on the Robots benchmark [S1].
*   **Scaling:** Performance improves with larger grid sizes (e.g., 512 vs 128) due to fewer software traversal steps, though smaller grids still outperform pure software by 1.9X [S1].
*   **Strengths:** Reduces tree traversal steps by 32.5X on average. Maintains user programmability for the fine-grained traversal stage [S1].
*   **Limitations:** GrUG alone is not effective as a standalone traversal method due to uniform grid resolution limits; it requires grouping [S1]. Hash collisions and specific floating-point ranges require correction logic [S1]. Memory overhead for the hash table is significant [S1].
*   **When to use:** When targeting multi-core graphics processors (GPUs) and using custom acceleration structures like kd-trees where coarse localization can be accelerated by fixed hardware [S1].

## Background
GrUG was designed to accelerate the traversal stage of ray tracing on general-purpose graphics processors (GPGPU) by inserting fixed hardware components into the pipeline [S1]. The method targets the bottleneck of starting software traversal at the root of the entire scene, instead breaking the scene into smaller groups [S1]. It was evaluated using a custom simulator modeling a generic streaming processor architecture [S1]. The implementation targets multi-core graphics processors and was tested using NVIDIA PTX assembly [S1].

## Sources
[S1] A Hardware Pipeline for Accelerating Ray Traversal, https://rcl.ece.iastate.edu/papers/SteZam10A.pdf, fetched 2026-10-25

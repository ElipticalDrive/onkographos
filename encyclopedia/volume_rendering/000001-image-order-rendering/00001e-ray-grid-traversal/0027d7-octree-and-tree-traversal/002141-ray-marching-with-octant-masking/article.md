# Ray Marching with Octant Masking

Also called: Ray march, Ray struct

## Overview
Ray Marching with Octant Masking is a hierarchical volume rendering technique that accelerates ray traversal by using an 8-bit bitmask derived from the ray direction to determine which octants of an octree node are intersected [S1, unofficial][G]. It solves the problem of inefficiently checking all eight children of a node by precomputing visibility based on the ray's direction vector, allowing the renderer to skip empty subtrees immediately [G]. It differs from [Stackless Traversal](5202-stackless-traversal.md) by relying on explicit direction-based masking for child selection, and from [JIT Type Specialization](7740-jit-type-specialization.md) by maintaining a uniform traversal loop structure rather than branching based on node types [G].

## How it works
The method combines a ray data structure with a directional masking strategy to optimize octree descent [G].

**Inputs and Outputs**
*   **Input:** An octree data structure representing the volume; a ray defined by origin $\mathbf{o}$ and direction $\mathbf{d}$ [G].
*   **Output:** A color and opacity value for the pixel, or a traversal status indicating exit from the volume [G].

**Data Structures**
The core data structure is the `Ray` struct [S1, unofficial]. Based on the source implementation [S1, unofficial], it contains:
*   `origin`: A 3D vector representing the current ray position [S1, unofficial].
*   `direction`: A 3D vector representing the ray direction [S1, unofficial].
*   `negdir`: A 3D vector (marked as unused in the reference code [S1, unofficial]).
*   `init_origin`: A private 3D vector storing the original ray origin, used for distance calculations [S1, unofficial].

**Algorithm Steps**

1.  **Ray Initialization and Degeneracy Handling**
    Initialize the ray with the camera origin and direction [G]. To prevent division by zero or degenerate cases during traversal calculations, if any component of the direction vector $\mathbf{d}$ has a magnitude less than a small epsilon $\epsilon$, replace it with $\epsilon$ preserving the sign [S1, unofficial].
    $$
    d_i = \begin{cases} 
    \epsilon \cdot \text{sgn}(d_i) & \text{if } |d_i| < \epsilon \\
    d_i & \text{otherwise} 
    \end{cases}
    $$
    where $i \in \{x, y, z\}$ [S1, unofficial].

2.  **Octant Mask Computation**
    Compute an 8-bit integer mask `octant_mask` that indicates which octants the ray direction enters [S1, unofficial]. The mask is constructed based on the signs of the direction components [S1, unofficial]:
    *   Bit 2 (value 4) is set if $d_x \ge 0$ [S1, unofficial].
    *   Bit 1 (value 2) is set if $d_y \ge 0$ [S1, unofficial].
    *   Bit 0 (value 1) is set if $d_z \ge 0$ [S1, unofficial].
    
    This mask effectively identifies the "entry" octant relative to the node center [G]. For a node with center $\mathbf{c}$, the child index $k$ selected for traversal is determined by comparing the ray's current position $\mathbf{p}$ to $\mathbf{c}$:
    $$
    k = 4 \cdot \mathbb{I}(p_x \ge c_x) + 2 \cdot \mathbb{I}(p_y \ge c_y) + 1 \cdot \mathbb{I}(p_z \ge c_z)
    $$
    where $\mathbb{I}(\cdot)$ is the indicator function [S1, unofficial][S2, unofficial][G]. The `octant_mask` allows the traversal logic to quickly determine if the selected child $k$ is potentially occupied by checking if the corresponding bit is set in the mask [G].

3.  **Traversal Loop**
    *   **Node Check:** At the current node, check if it is empty [G]. If the node is marked as empty, skip the subtree [G].
    *   **Child Selection:** Determine the child index $k$ using the position comparison formula above [G].
    *   **Masking:** If the bit corresponding to child $k$ is not set in the `octant_mask` (indicating the ray direction does not point into that octant), skip this child [G]. Otherwise, descend into child $k$ [G].
    *   **Leaf Handling:** Upon reaching a leaf node, switch to fixed-step ray marching (DDA) within the leaf's voxel grid to sample the volume data [G].
    *   **Backtracking:** If a ray exits a subtree or encounters an empty branch, backtrack to the parent node. This is implemented using an explicit stack (on GPU) or recursion (on CPU) [G].

4.  **Ray Advancement**
    After processing a node or leaf, advance the ray origin by adding `direction * amount` [S1, unofficial]. The squared distance from the initial origin can be computed as `square_distance()` to track traversal progress [S1, unofficial].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_marching_octant_masking(ray, octree, step_size=0.5):
    """
    ray: object with attributes origin, direction, init_origin
    octree: root node of the octree
    step_size: fixed step length for DDA traversal [G]
    """
    # Step 1: Handle degenerate directions
    epsilon = 1e-6
    for axis in ['x', 'y', 'z']:
        if abs(ray.direction[axis]) < epsilon:
            ray.direction[axis] = epsilon if ray.direction[axis] >= 0 else -epsilon

    # Step 2: Compute octant mask based on direction signs
    mask = 0
    if ray.direction.x >= 0: mask |= 4
    if ray.direction.y >= 0: mask |= 2
    if ray.direction.z >= 0: mask |= 1

    # Stack for traversal (backtracking) [G]
    stack = [octree]

    while stack:
        node = stack.pop()

        # Step 3: Child selection based on ray position relative to node center
        cx, cy, cz = node.center
        ox, oy, oz = ray.origin
        k = 0
        if ox >= cx: k += 4
        if oy >= cy: k += 2
        if oz >= cz: k += 1

        # Step 4: Masking check
        # Skip child if ray direction points away from it
        if not (mask & (1 << k)):
            continue

        # Step 5: Empty space skipping
        if node.is_empty:
            continue

        # Step 6: Leaf handling or descent
        if node.is_leaf:
            # Fixed-step DDA within leaf voxel grid [G]
            sample_volume(ray, node, step_size)
        else:
            # Push children onto stack for backtracking [G]
            for i in range(8):
                if mask & (1 << i):
                    stack.append(node.children[i])

        # Step 7: Ray advancement
        ray.origin = ray.origin + ray.direction * step_size

    return ray.square_distance()

def sample_volume(ray, leaf_node, step_size):
    """
    Fixed-step ray marching within a leaf node's voxel grid [G].
    """
    # Convert ray to local coordinates of the leaf node [G]
    # Perform DDA through the voxel grid [G]
    # Accumulate color and opacity [G]
    pass
```

**Parameters and Edge Cases**
*   **Epsilon:** A small value (e.g., $10^{-6}$) is used to prevent division by zero in direction normalization [S1, unofficial].
*   **Precision:** Floating-point precision errors can cause rays to miss thin structures or incorrectly cull octants [G]. The `square_distance()` function tracks traversal progress from the initial origin [S1, unofficial].
*   **Boundaries:** The ray must be clamped to the volume bounds to prevent out-of-bounds memory access [G].

## Subtopics

### [Ray Marching Voxel Textures with Neighbor-Sensitive Masking](4995-ray-marching-voxel-textures-with-neighbor-sensitive-masking.md)
This method renders dense voxel data by combining geometry shader instancing for component-level bounding boxes with ray marching through dense volume textures for the interior. It utilizes a neighbor-sensitive bitmask to determine voxel visibility based on adjacent components, effectively hiding internal faces without storing dense geometry for every voxel. Unlike pure instancing or static vertex buffers, this hybrid approach allows for dynamic updates without recomputing complex meshes while avoiding the high vertex count of instanced cubes. It builds on [Ray Marching with Octant Masking](2488-ray-marching-with-octant-masking.md) by replacing octant-based traversal with uniform grid ray marching through a 2D array texture.

### Thin Octant End Point Definition
This variant defines specific "thin" octant patterns to optimize surface extraction and rendering by minimizing noisy branches while retaining shape characteristics [S2, unofficial]. It uses a compromise between Morgenthaler's 5x5x5 neighborhood check and Lee et al.'s 3x3x3 check [S2, unofficial].

**Definition and Steps:**
1.  **Thin Octant Criteria:** A set $\mathcal{P}$ is defined as $\{ W(P) \mid |W(P)| \le 4 \text{ and } W(P) \neq 11101000 \}$, where $|W(P)|$ is the number of voxels in octant $W(P)$ [S2, unofficial].
2.  **End Point Condition:** A voxel $P$ is an end point if:
    *   All 8 octants $W_i(P)$ are in $\mathcal{P}$ [S2, unofficial].
    *   For all $j \in \{1, \dots, 8\}$, $W_j(P) \in \{\text{wedge or } \mathcal{P}\}$, there exists an $i$ such that $W_i(P) \in \{\text{wedge}\}$, and the number of white components adjacent to $P$ in the 26-neighborhood $N_{26}(P)$ is 2 [S2, unofficial].
3.  **Wedge Patterns:** Specific patterns are classified as "wedge" (thin) even if they contain up to 6 voxels [S2, unofficial].
    *   **6-voxel wedge patterns:** 11011101, 10111011, 10101111, 11110011, 11001111, and 11110101 [S2, unofficial].
    *   **5-voxel wedge patterns:** Obtained from 6-voxel wedge patterns by changing one black voxel (other than $P$) to white [S2, unofficial].
4.  **Thick Octants:** All other patterns are considered thick. A voxel is not a surface point if any of its 8 octants is thick [S2, unofficial].
5.  **Additional Condition:** If any non-thick octant belongs to the 6 wedge classes, an additional condition is used: $P$ is adjacent to two white components in $N_{26}(P)$ [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of nodes visited. The octant masking reduces the number of nodes visited by skipping empty subtrees early [G].
*   **Memory Complexity:** $O(V)$ where $V$ is the number of voxels in the octree. The `Ray` struct uses constant memory [G].
*   **Performance:** The method is efficient for sparse volumes where large empty regions can be skipped. Performance degrades for dense volumes where most octants are occupied [G].
*   **Strengths:** Simple implementation, low memory overhead per ray, effective for sparse data [G].
*   **Limitations:** Requires careful handling of degenerate directions. The mask logic must be consistent with the coordinate system. Not suitable for highly dynamic scenes without rebuilding the octree [G].

## Background
The method originates from practical implementations of ray marching in voxel-based rendering, such as the `zazen` project [S1, unofficial]. The concept of using direction-based masking to optimize octree traversal is a common optimization in volume rendering [G]. The "Thin Octant" definitions are derived from research on surface extraction and visualization of voxel data, specifically in the context of die casting part visualization [S2, unofficial].

## Sources
[S1] gabrielmuller/zazen, https://github.com/gabrielmuller/zazen, fetched 2026-10-26 (unofficial)
[S2] Simple visualization techniques for die casting part and die design. Final report, July 1, 1995--September 30, 1997, https://digital.library.unt.edu/ark:/67531/metadc690873/?q=voxelization triangle mesh, fetched 2026-10-28 (unofficial)

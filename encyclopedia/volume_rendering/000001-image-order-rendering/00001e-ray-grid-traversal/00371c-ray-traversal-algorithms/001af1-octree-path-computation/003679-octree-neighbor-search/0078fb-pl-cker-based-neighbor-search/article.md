# Plücker-based Neighbor Search

Also called: Face Connectivity Traversal, Neighbor Index Calculation via Plücker Coordinates, Octree Traversal using Plücker Coordinates, Plücker-based Octree Traversal, Plücker-based neighbor lookup

## Overview
Plücker-based Neighbor Search is an octree traversal algorithm that moves from cell to cell using leaf connectivity rather than tree hierarchy [S1, unofficial]. It solves the problem of efficient ray traversal in generalized octrees by offering constant-time neighbor access and drastically reduced branching compared to traditional depth-first or breadth-first methods [S1, unofficial]. Unlike [Indirect Neighbor Search](14139-indirect-neighbor-search.md), which may involve indirect lookups or hierarchical navigation, this method relies on direct adjacency lists stored in leaf nodes [S1, unofficial]. The approach is particularly suitable for massively parallel platforms where memory latency and branch divergence are primary bottlenecks [S1, unofficial].

## How it works
The algorithm traverses an octree by stepping from one leaf cell to its adjacent face neighbor [S1, unofficial]. It requires a specific octree regularity constraint where the depth difference between any two adjacent cells cannot exceed one level [S1, unofficial]. This constraint ensures that any face exposes at most zero, one, or four neighbors [S1, unofficial].

### Inputs and Outputs
*   **Input**: A ray $R$ defined by origin $O$ and direction $D$; an octree structure where leaf nodes store connectivity information; a boundary address array mapping world coordinates to the first traversed leaf cell [S1, unofficial].
*   **Output**: A sequence of leaf cell addresses visited by the ray, or termination if the ray exits the octree bounds [S1, unofficial].

### Data Structures
The scene data is stored in four arrays: octree nodes, triangles, bounding boxes pointed to by octree cells, and addresses of boundary cells used for the cube map texture to find the first traversed cell [S1, unofficial]. 

**Leaf Node Memory Layout** (serialized) [S1, unofficial]:
$$tCount | tOffset | i | nCount | N_0^0 | N_0^1 | \dots | N_i^0 | N_i^1 | \dots$$
*   `tCount`: Number of triangles pointed to by this leaf [S1, unofficial].
*   `tOffset`: Memory address of the first triangle [S1, unofficial].
*   `i`: Leaf index, used to retrieve the bounding box [S1, unofficial].
*   `nCount`: Encoded neighbor counts for six directions [S1, unofficial]. Due to the regularity constraint, there are at most four neighbors per direction, fitting in 24 bits (4 bits $\times$ 6 directions) [S1, unofficial].
*   $N_i^j$: Memory address of the $j$-th neighbor in direction $i$ [S1, unofficial].

### Plücker Coordinates
A directed line (ray) $R$ is defined by two points $P$ and $Q$ [S1, unofficial]. Its Plücker coordinates $\pi$ are a 6-tuple [S1, unofficial]:

$$
\begin{aligned}
\pi_0 &= Q_x P_y - P_x Q_y \\
\pi_1 &= Q_x P_z - P_x Q_z \\
\pi_2 &= Q_x - P_x \\
\pi_3 &= Q_y P_z - P_y Q_z \\
\pi_4 &= Q_z - P_z \\
\pi_5 &= P_y - Q_y
\end{aligned}
$$

The orientation operator $\Pi(R, D)$ between ray $R$ (Plücker $\pi$) and an axis-aligned line $D$ (Plücker $\pi'$) is [S1, unofficial]:

$$
\Pi(R, D) = \pi_0 \pi'_4 + \pi_1 \pi'_5 + \pi_2 \pi'_3 + \pi_3 \pi'_2 + \pi_4 \pi'_0 + \pi_5 \pi'_1
$$

A positive sign indicates positive rotation of $R$ around $D$ [S1, unofficial]. If zero, the lines intersect or are parallel [S1, unofficial].

### Simplified Orientation Tests
To determine the exit face, the algorithm evaluates simplified orientation tests against the median axes of the current cell [S1, unofficial]. For an axis-aligned line $D$ oriented positively, we can normalize $P$ and $Q$ such that $Q$ is distant by one unit from $P$ along the axis [S1, unofficial].

For the axis $Ox$ (parallel to x-axis), with $P=(0, P_y, P_z)$ and $Q=(1, P_y, P_z)$ [S1, unofficial]:
$$
\Pi_x^P(R) = \pi_4 P_y + \pi_5 P_z + \pi_3
$$

For the axis $Oy$ (parallel to y-axis) [S1, unofficial]:
$$
\Pi_y^P(R) = \pi_2 P_z - \pi_1 - \pi_4 P_x
$$

For the axis $Oz$ (parallel to z-axis) [S1, unofficial]:
$$
\Pi_z^P(R) = \pi_0 - \pi_2 P_y - \pi_5 P_x
$$

The result of each test is binary: zero or one, based on the sign of the orientation operator [S1, unofficial].

### Algorithm Steps

1.  **Calculate Entry Cell**: Intersect the ray with the root bounding box to find the entry point [S1, unofficial]. Use this point to look up the address of the corresponding leaf cell in the boundary address array (cube map texture) [S1, unofficial].
2.  **Determine Potential Exit Faces**: Based on the signs of the ray direction components $(D_x, D_y, D_z)$, identify the three possible exit faces (fewer for degenerate cases) [S1, unofficial].
3.  **Resolve Exit Face Using Plücker Tests**: Evaluate $\Pi_x^P(R)$, $\Pi_y^P(R)$, and $\Pi_z^P(R)$ using the center point $P$ of the current cell [S1, unofficial]. Use the resulting binary signs to index into a lookup table to determine the specific exit face number (e.g., 2, 3, 5) [S1, unofficial]. The exit face determination table maps the triplet $(\Pi_x^P, \Pi_y^P, \Pi_z^P)$ to the exit face index, restricted by the ray direction signs [S1, unofficial].
4.  **Move to Neighbor**: Use the determined exit face index to look up the neighbor's memory address from the current leaf's $N_i^j$ fields [S1, unofficial]. If the neighbor exists, update the current cell to the neighbor and repeat from Step 2 [S1, unofficial]. If the neighbor does not exist (boundary), terminate traversal [S1, unofficial].

### Neighbor Index Calculation
If a face exposes multiple neighbors (due to subdivision level differences), the specific neighbor index is calculated using Plücker coordinates relative to the face's center $P$ [S1, unofficial]:

$$
\text{neighborIndex}(R, \text{outFace}) = \text{faceToNeighborIndex}[\text{outFace}][\Pi^P(R)]
$$

Where $\Pi^P(R)$ is a combined index derived from the Plücker tests [S1, unofficial]. The `faceToNeighborIndex` table is 6x8, mapping the exit face index (0-7) and the Plücker index (0-7) to the neighbor index (0-3) [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constant lookup tables from source
# Index = (bin_x << 2) | (bin_y << 1) | bin_z
EXIT_FACE_TABLE = [None, 2, 5, 2, 3, 3, 5, 7]

FACE_TO_NEIGHBOR_TABLE = [
    [1, 3, 1, 3, 0, 2, 0, 2],
    [2, 2, 0, 0, 3, 3, 1, 1],
    [2, 0, 2, 0, 3, 1, 3, 1],
    [1, 1, 3, 3, 0, 0, 2, 2],
    [2, 0, 3, 1, 2, 0, 3, 1],
    [1, 3, 0, 2, 1, 3, 0, 2]
]

def plucker_neighbor_search(ray_origin, ray_direction, scene):
    # 1. Calculate Entry Cell
    # [G] Standard slab intersection to find entry point on root bounding box
    entry_point = ray_bbox_intersect(ray_origin, ray_direction, scene['root_bbox'])
    if entry_point is None:
        return []
    # [G] Map entry point to leaf address using boundary address array (cube map texture)
    current_cell_addr = scene['boundary_map'].get(entry_point)
    if current_cell_addr is None:
        return []

    # Precompute Plücker coordinates for ray R defined by P=origin, Q=origin+direction
    P = ray_origin
    Q = (ray_origin[0] + ray_direction[0], ray_origin[1] + ray_direction[1], ray_origin[2] + ray_direction[2])
    pi = (
        Q[0]*P[1] - P[0]*Q[1],
        Q[0]*P[2] - P[0]*Q[2],
        Q[0] - P[0],
        Q[1]*P[2] - P[1]*Q[2],
        Q[2] - P[2],
        P[1] - Q[1]
    )

    visited = []
    while current_cell_addr is not None:
        leaf = scene['nodes'][current_cell_addr]
        bbox = scene['bboxes'][leaf['index']]
        center = ((bbox[0][0]+bbox[1][0])/2.0, (bbox[0][1]+bbox[1][1])/2.0, (bbox[0][2]+bbox[1][2])/2.0)

        # 2. Determine Potential Exit Faces & 3. Resolve Exit Face
        test_x = pi[4]*center[1] + pi[5]*center[2] + pi[3]
        test_y = pi[2]*center[2] - pi[1] - pi[4]*center[0]
        test_z = pi[0] - pi[2]*center[1] - pi[5]*center[0]

        bin_x = 1 if test_x > 0 else 0
        bin_y = 1 if test_y > 0 else 0
        bin_z = 1 if test_z > 0 else 0

        # Lookup table restricted by ray direction signs
        exit_face = EXIT_FACE_TABLE[(bin_x << 2) | (bin_y << 1) | bin_z]
        if exit_face is None:
            break  # Degenerate case

        # 4. Move to Neighbor
        # Neighbor index calculation for faces with multiple neighbors
        pi_index = (bin_x << 2) | (bin_y << 1) | bin_z
        n_idx = FACE_TO_NEIGHBOR_TABLE[exit_face][pi_index]
        
        # Check neighbor count and retrieve address
        n_count = leaf['n_count'][exit_face]
        if n_idx < n_count:
            neighbor_addr = leaf['neighbors'][exit_face][n_idx]
        else:
            neighbor_addr = None

        if neighbor_addr is not None:
            visited.append(current_cell_addr)
            current_cell_addr = neighbor_addr
        else:
            break  # Boundary reached

    return visited

def ray_bbox_intersect(origin, direction, bbox):
    # [G] Standard slab intersection
    t_min = (bbox[0][0] - origin[0]) / direction[0] if direction[0] != 0 else float('inf')
    t_max = (bbox[1][0] - origin[0]) / direction[0] if direction[0] != 0 else float('-inf')
    if t_min > t_max: t_min, t_max = t_max, t_min
    ty_min = (bbox[0][1] - origin[1]) / direction[1] if direction[1] != 0 else float('inf')
    ty_max = (bbox[1][1] - origin[1]) / direction[1] if direction[1] != 0 else float('-inf')
    if ty_min > ty_max: ty_min, ty_max = ty_max, ty_min
    if t_min > ty_max or ty_min > t_max: return None
    if ty_min > t_min: t_min = ty_min
    if ty_max < t_max: t_max = ty_max
    tz_min = (bbox[0][2] - origin[2]) / direction[2] if direction[2] != 0 else float('inf')
    tz_max = (bbox[1][2] - origin[2]) / direction[2] if direction[2] != 0 else float('-inf')
    if tz_min > tz_max: tz_min, tz_max = tz_max, tz_min
    if t_min > tz_max or tz_min > t_max: return None
    if tz_min > t_min: t_min = tz_min
    return (origin[0] + direction[0]*t_min, origin[1] + direction[1]*t_min, origin[2] + direction[2]*t_min)
```

### Edge Cases and Pitfalls
*   **Degenerate Ray Cases**: If the ray is parallel to an axis or aligned with a face, the orientation operator may be zero [S1, unofficial]. The algorithm handles this by restricting exit faces based on ray direction signs and using the Plücker tests to disambiguate [S1, unofficial].
*   **Precision**: Floating-point precision in Plücker coordinate calculations can affect the binary sign results [G].
*   **Boundary Conditions**: The algorithm terminates when a neighbor does not exist [S1, unofficial]. The boundary address array must correctly map all entry points to valid leaf cells [S1, unofficial].

## Operating characteristics
*   **Time Complexity**: Constant-time neighbor access per step [S1, unofficial].
*   **Memory Complexity**: Requires storing connectivity information in leaf nodes ($N_i^j$ fields) [S1, unofficial]. The octree regularity constraint limits neighbor counts, keeping the leaf size small [S1, unofficial].
*   **Strengths**: Drastically reduced branching compared to traditional hierarchical traversal [S1, unofficial]. Constant-time neighbor lookup [S1, unofficial]. Suitable for GPU/parallel execution due to low branch divergence [S1, unofficial].
*   **Limitations**: Requires a regular octree where the depth difference between adjacent cells is at most one level [S1, unofficial]. Uses pre-computed leaf connectivity and boundary maps [S1, unofficial].
*   **When to Use**: High-performance ray tracing where branch divergence is a bottleneck, and the scene can be represented by a regular octree [S1, unofficial].
*   **When Not to Use**: Irregular octrees with large depth differences between neighbors, or when memory bandwidth is extremely constrained and leaf connectivity storage is prohibitive [S1, unofficial].

## Background
The method was proposed by Florent Duguet in 2016 [S1, unofficial]. It builds on the work of J. Mahovsky regarding Plücker coordinates for line intersection [S1, unofficial]. The algorithm aims to combine the benefits of octrees (large empty cells) and regular grids (constant-time neighbor access) [S1, unofficial]. It contrasts with Hana Samet's neighbor search, which uses tree hierarchy and incurs variable complexity [S1, unofficial].

## Sources
[S1] Lancer de rayons dans un octree., https://hal.science/hal-01281450v2, fetched 2026-10-25 (unofficial)

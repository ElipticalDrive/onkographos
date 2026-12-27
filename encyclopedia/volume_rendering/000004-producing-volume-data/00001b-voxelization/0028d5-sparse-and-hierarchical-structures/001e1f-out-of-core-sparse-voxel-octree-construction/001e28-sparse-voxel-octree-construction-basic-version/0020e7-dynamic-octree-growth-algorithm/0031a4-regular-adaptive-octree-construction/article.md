# Regular-Adaptive Octree Construction

Also called: Adaptive Octree Construction

## Overview
Regular-Adaptive Octree Construction builds a sparse voxel octree that is uniformly subdivided up to a user-defined minimal depth (`minLevel`) and adaptively subdivided thereafter up to a maximal depth (`maxLevel`) [S3, unofficial][S4]. It ensures the resulting structure supports the extraction of closed, manifold surfaces without cracks or self-intersections by enforcing topological complexity checks and geometric curvature constraints [S2, unofficial][S4]. It differs from purely regular construction by allowing variable depth to capture local detail, and from purely adaptive construction by guaranteeing manifoldness through specific subdivision rules that prevent complex cell configurations [S2, unofficial][S4].

## How it works
**Inputs:**
*   Root cell $c$ of the octree [S3, unofficial][S4].
*   Minimal subdivision level `minLevel` (typically 2 or 3) [S3, unofficial][S4].
*   Maximal subdivision level `maxLevel` [S3, unofficial][S4].
*   Curvature threshold $\delta \in [0, 1]$ [S4].
*   Coverage threshold (defines acceptable memory waste vs. access efficiency) [S1].
*   Surface boundary $\partial V$ (implicit or polygonal) [S4].

**Outputs:**
*   An octree regular until `minLevel` and adaptive between `minLevel` and `maxLevel` [S3, unofficial][S4].
*   Leaves marked as compact, collapsed, or internal nodes [S3, unofficial][S4].

**Data Structures:**
*   **Processing List (`toProcess`):** A queue or stack containing cells to be evaluated [S3, unofficial][S4].
*   **Cell State:** Each cell tracks its level and is marked as a compact leaf, collapsed leaf, or internal node [S3, unofficial][S4].
*   **Leaf Storage (TileTrees context):**
    *   6-bit vector: Tile presence on each of the 6 faces [S1].
    *   Two 16-bit integers: Top-left tile coordinates in the tile map [S1].
    *   8-bit integer: Tile resolution [S1].

**Definitions:**
*   **Complex Cell:** A cell $C$ is complex if at least one of its faces is complex [S4].
*   **Complex Face:** A face is complex if:
    1.  It intersects $\partial V$ and all its vertices are either strictly inside or strictly outside $V$ [S4].
    2.  At least one of its edges intersects $\partial V$ more than once [S4].
*   **Inhomogeneous Cell:** A cell intersected by $\partial V$ [S4].
*   **High Curvature:** Determined by Rule 2 below [S4].

**Algorithm Steps:**

1.  **Initialization:** Add the root cell $c$ to the `toProcess` list [S3, unofficial][S4].
2.  **Iteration:** While `toProcess` is not empty:
    a.  Retrieve the first element as `currentCell` [S3, unofficial][S4].
    b.  Let $n$ be the level of `currentCell` [S4].
    c.  If $n \ge \text{minLevel}$ and $n \le \text{maxLevel}$:
        i.  Initialize `divide` flag to `no` [S4].
        ii. Check if `currentCell` is **Complex** (Definition 2) [S4].
            *   If yes, set `divide` to `yes` [S4].
        iii. If not complex, check if `currentCell` is **Inhomogeneous** and has **High Curvature** [S4].
            *   To check High Curvature: Let $I_i$ be the intersection points of the cell edges with $\partial V$. Let $n_i$ be the normals at $I_i$. If $\min(n_i \cdot n_j \mid i \neq j) \le \delta$, then curvature is high [S4].
            *   If yes, set `divide` to `yes` [S4].
        iv. If `divide` is `no`, mark `currentCell` as a **compact leaf** [S4].
        v. If `divide` is `yes`:
            *   Subdivide `currentCell` into 8 children $S = \{q_1, \dots, q_8\}$ [S4].
            *   Add each $q_i \in S$ to `toProcess` [S4].
    d.  Cells with $n < \text{minLevel}$ are assumed to have been regularly subdivided beforehand [S4]. Cells with $n > \text{maxLevel}$ become leaves (potentially "collapsed" if they intersect the surface) [S3, unofficial][S4].
3.  **Post-Processing (Coverage & Stacking):**
    *   Enforce coverage constraints on **n-leaves** (leaves projecting to >1 face) and **boundary-leaves** (1-leaves not in a stack and not full) to minimize memory waste [S1].
    *   Split 1-leaves that could form a stack with a neighbor at a deeper level [S1].
    *   Detect leaf-stacks where all members share the same texture tile [S1].
    *   Ensure no leaf contains more than one fold in projection directions to guarantee injective projection [S1].
4.  **Local Refinement (if required):**
    *   If collapsed cells (leaves at `maxLevel` intersecting the surface) are adjacent to higher-resolution cells, topological problems (non-manifold configurations) may arise [S3, unofficial].
    *   Identify affected cells $A$ starting with collapsed cells $T$ [S3, unofficial].
    *   For each cell $c \in A$, apply `BuildOctree` up to refinement level $l$ [S3, unofficial].
    *   Check all 6 faces of $c$. If a face is complex, add the adjacent cell to $A$ [S3, unofficial].
    *   Recursively repeat until no cell presents complex faces [S3, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def regular_adaptive_octree_construction(root_cell, min_level, max_level, delta):
    to_process = [root_cell]
    while to_process:
        current_cell = to_process.pop(0)
        n = current_cell.level
        if min_level <= n <= max_level:
            divide_flag = False
            if is_complex(current_cell):
                divide_flag = True
            elif is_inhomogeneous(current_cell) and has_high_curvature(current_cell, delta):
                divide_flag = True
            if divide_flag:
                children = divide(current_cell)
                to_process.extend(children)
            else:
                current_cell.mark_as_compact_leaf()
        # Cells below min_level are pre-subdivided regularly [S4]
        # Cells above max_level become leaves [S3, unofficial][S4]
    enforce_coverage_and_stacking_constraints()
    local_refinement_algorithm()

def divide(cell):
    # Standard octree subdivision into 8 children [G]
    return [cell.create_child(i) for i in range(8)]

def is_complex(cell):
    return any(is_face_complex(face) for face in cell.faces)

def is_face_complex(face):
    # Condition 1: Intersects surface, all vertices strictly inside or outside [S4]
    intersects = check_face_surface_intersection(face)
    if intersects:
        vertices = face.vertices
        inside = [v for v in vertices if is_inside_surface(v)]
        outside = [v for v in vertices if is_outside_surface(v)]
        if not inside or not outside:
            return True
    # Condition 2: At least one edge intersects surface > 1 time [S4]
    for edge in face.edges:
        if count_edge_surface_intersections(edge) > 1:
            return True
    return False

def is_inhomogeneous(cell):
    # Cell is intersected by the surface boundary [S4]
    return cell.intersects_surface()

def has_high_curvature(cell, delta):
    # Rule 2: Check normals at edge intersections [S4]
    intersections = get_edge_intersections_with_surface(cell)
    if not intersections:
        return False
    normals = [get_normal_at_point(p) for p in intersections]
    min_dot = 1.0
    for i in range(len(normals)):
        for j in range(i + 1, len(normals)):
            dot = dot_product(normals[i], normals[j])
            if dot < min_dot:
                min_dot = dot
    return min_dot <= delta

def check_face_surface_intersection(face):
    # Cast rays or sample face to detect intersection with ∂V [G]
    return face.ray_intersect_surface()

def is_inside_surface(vertex):
    # Point-in-volume test [G]
    return vertex.inside_volume()

def is_outside_surface(vertex):
    return not is_inside_surface(vertex)

def count_edge_surface_intersections(edge):
    # Count intersections of edge with ∂V [G]
    return edge.count_intersections()

def get_edge_intersections_with_surface(cell):
    # Return points where cell edges intersect ∂V [G]
    points = []
    for edge in cell.edges:
        points.extend(edge.intersections_with_surface())
    return points

def get_normal_at_point(point):
    # Return unit normal at intersection point [G]
    return point.surface_normal()

def dot_product(a, b):
    return sum(x * y for x, y in zip(a, b))

def enforce_coverage_and_stacking_constraints():
    # Enforce coverage on n-leaves and boundary-leaves [S1]
    # Split 1-leaves that could form stacks [S1]
    # Detect leaf-stacks sharing texture tiles [S1]
    # Ensure no leaf contains >1 fold in projection directions [S1]
    pass # Standard coverage/stacking logic [G]

def local_refinement_algorithm():
    # Algorithm 2 from [S3, unofficial]
    affected_cells = get_collapsed_cells()
    queue = list(affected_cells)
    while queue:
        cell = queue.pop(0)
        # Re-subdivide affected cells up to refinement level l [S3, unofficial]
        for face in cell.faces:
            if is_face_complex(face):
                neighbor = get_adjacent_cell(cell, face)
                if neighbor not in affected_cells:
                    affected_cells.add(neighbor)
                    queue.append(neighbor)
    # Recursively apply until no complex faces remain [S3, unofficial]
```

## Subtopics

### Local refinement algorithm
A recursive algorithm to fix topological problems (non-manifold configurations) caused by collapsed cells adjacent to higher-resolution cells [S3, unofficial]. It identifies affected cells adjacent to collapsed cells, checks for complex faces, and recursively subdivides them until no complex faces remain [S3, unofficial]. It has linear complexity over the number of affected cells [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** The base construction is iterative top-bottom. Parallelization (e.g., 8 threads, one per meta-cell) significantly reduces time [S2, unofficial].
    *   Serial Regular Construction: Level 6 takes 129s; Level 7 takes 226s [S2, unofficial].
    *   Parallel Regular Construction (8 threads): Level 6 takes ~23s; Level 7 takes 78s [S2, unofficial].
*   **Memory Complexity:** Depends on the coverage threshold and tree depth. Enforcing a maximum tree depth is mandatory for efficient GPU implementation [S1]. Leaf storage is compact (30 bits per leaf in TileTrees implementation) [S1].
*   **Strengths:** Guarantees closed, manifold surfaces without cracks (Regular) or self-intersections (Adaptive with geometric treatment) [S2, unofficial][S4]. Efficient GPU implementation possible due to bounded depth [S1].
*   **Limitations:** Requires high sampling rate for ray-surface intersections to detect folds and normals correctly [S1]. Local refinement can increase processing time if topological complexity is high [S3, unofficial].
*   **When to use:** When manifoldness and watertightness are critical for volume rendering or isosurface extraction, and hardware constraints limit maximum octree depth [S1][S2, unofficial][S4].

## Background
The method originates from work on adaptive surface extraction from volumetric data using generalized octrees [S4]. It builds upon earlier work on TileTrees for efficient GPU-based volume rendering [S1]. The specific regular-adaptive hybrid approach and the local refinement algorithm for handling collapsed cells were detailed in subsequent research on contouring on generalized octrees [S3, unofficial]. The parallel implementation details were explored in studies on massive binary volumes [S2, unofficial].

## Sources
[S1] TileTrees, https://doi.org/10.1145/1230100.1230104, fetched 2026-10-26
[S2] EXTRAÇÃO DE ISOSUPERFÍCIES DE DOMOS DE SAL EM VOLUMES BINÁRIOS MASSIVOS, https://doi.org/10.17771/pucrio.acad.51290, fetched 2026-10-26 (unofficial)
[S3] SCITEPRESS - SCIENCE AND TECHNOLOGY PUBLICATIONS, https://www.scitepress.org/PublishedPapers/2012/38588/, fetched 2026-10-28 (unofficial)
[S4] Adaptive surface extraction from anisotropic volumetric data: contouring on generalized octrees, https://doi.org/10.1007/s12243-013-0369-4, fetched 2026-10-29

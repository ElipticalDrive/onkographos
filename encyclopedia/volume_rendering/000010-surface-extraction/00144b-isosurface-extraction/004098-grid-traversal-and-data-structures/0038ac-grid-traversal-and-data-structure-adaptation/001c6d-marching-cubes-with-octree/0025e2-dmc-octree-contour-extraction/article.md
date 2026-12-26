# DMC Octree Contour Extraction

Also called: Discrete Marching Cubes Octree

## Overview
DMC Octree Contour Extraction is an adaptive isosurface extraction method that generates a manifold triangle mesh from volumetric scalar field data using a dual-contouring approach on an octree structure [S1, unofficial]. It solves the problem of high-fidelity surface reconstruction at varying resolutions by recursively subdividing cells based on field error and solving a Quadratic Error Function (QEF) for each dual vertex [S1, unofficial]. It sets itself apart from its sibling [Linear Hashed Marching Cubes](1294-linear-hashed-marching-cubes.md) by using dual vertices and QEF solving rather than linear interpolation on grid edges, and from [Adaptive Marching Cubes](1351-adaptive-marching-cubes.md) by explicitly managing topological consistency through a recursive face/edge/vertex processing pipeline that ensures shared boundaries between adjacent octree nodes are handled deterministically [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A `ScalarField` providing value and gradient queries; an initial `DMC_Octree` root node; `BuildArgs` configuration [S1, unofficial].
*   **Output:** A `Mesh` containing vertices, normals, and indices; a `VertexMap` for internal bookkeeping [S1, unofficial].

**Data Structures:**
*   `DMC_OctreeNode`:
    *   `is_subdivided()`: bool, indicates if the node has children.
    *   `operator[]`: access to 8 child nodes.
    *   `normal`: `vec3`, the averaged normal for the dual vertex.
    *   `dualVertex`: `vec4`, the position (x,y,z) and potentially w-component for the dual vertex.
    *   `material`: stores material information if `vertex.w <= 0`.
*   `BuildArgs`:
    *   `use_early_split_stop`: bool.
    *   `use_simple_split_policy`: bool.
    *   `use_random_sampling`: bool.
    *   `epsilon`: double, error threshold.
    *   `solver`: `QefSolver4D`, the QEF solver instance.
    *   `field`: `ScalarField`, the volumetric data.
    *   `rng`: random number generator state.
    *   `m_rootSize`: double, the root node size.

**Algorithm Steps:**

1.  **Initialization:** Create an empty `Mesh` and `VertexMap` [S1, unofficial]. Set the global position and scale on the mesh using the octree's stored transformation parameters [S1, unofficial].
2.  **Traversal:** Call `cellProc` on the root node of the `DMC_Octree` [S1, unofficial].
3.  **Cell Processing (`cellProc`):**
    *   If the node is not subdivided, return immediately [S1, unofficial].
    *   Retrieve the 8 child nodes into an array `sub[8]` [S1, unofficial].
    *   **Face Processing:** Iterate `i` from 0 to 3 [S1, unofficial]. For each face, call `faceProcX`, `faceProcY`, and `faceProcZ` with the two child nodes defining that face, determined by `faceTableX/Y/Z[i]` [S1, unofficial].
    *   **Edge Processing:** Iterate `i` from 0 to 1 [S1, unofficial]. For each edge, call `edgeProcX`, `edgeProcY`, and `edgeProcZ` with the four child nodes defining that edge, determined by `edgeTableX/Y/Z[i]` [S1, unofficial].
    *   **Vertex Processing:** Call `vertProc` with all 8 child nodes `sub[0]` through `sub[7]` [S1, unofficial].
4.  **Face Processing (`faceProcX`, `faceProcY`, `faceProcZ`):**
    *   Initialize `subTable` mapping 8 indices to parent nodes and their child index [S1, unofficial]. Iterate `i` from 0 to 7: if the parent node is subdivided, `sub[i]` is its specific child; otherwise `sub[i]` is the parent node itself [S1, unofficial]. Set `has_lesser = true` if any node was subdivided [S1, unofficial].
    *   If `has_lesser` is false, return immediately (no geometry to generate for this face configuration) [S1, unofficial].
    *   **Recursive Face Calls:** Iterate `i` from 0 to 3 [S1, unofficial]. Call the respective `faceProc` function recursively with the two sub-nodes defined by `faceTable[i]` [S1, unofficial].
    *   **Edge Calls:** Iterate `i` from 0 to 1 [S1, unofficial]. Call the respective `edgeProc` function with the four sub-nodes defined by `edgeTable[i]` [S1, unofficial].
    *   **Vertex Call:** Call `vertProc` with all 8 sub-nodes [S1, unofficial].
5.  **Dual Vertex Generation (`buildNode`):**
    *   If `size` is 1, generate a dual vertex and return [S1, unofficial].
    *   If `args.use_early_split_stop` is true and `shouldStopSplitting` returns true, generate a dual vertex and return [S1, unofficial].
    *   If `args.use_simple_split_policy` is true:
        *   If `size` equals `m_rootSize` or `shouldSplit` returns true, subdivide the node, calculate `child_size` as `size/2`, and recursively call `buildNode` for all 8 children with their respective `min_corners` [S1, unofficial].
        *   Otherwise, generate a dual vertex [S1, unofficial].
    *   If `args.use_simple_split_policy` is false:
        *   If `size * 8 < m_rootSize` and `generateDualVertex` returns true, return [S1, unofficial].
        *   Otherwise, subdivide the node, calculate `child_size` as `size/2`, and recursively call `buildNode` for all 8 children [S1, unofficial].
6.  **Generating the Dual Vertex (`generateDualVertex`):**
    *   Reset the QEF solver. Initialize `avg_normal` to zero [S1, unofficial].
    *   **Sampling:**
        *   If `args.use_random_sampling` is true:
            *   Calculate `points_cnt` as `int(6.0 * sqrt(size))` [S1, unofficial].
            *   Create a uniform distribution `odist(0, size)` [S1, unofficial].
            *   For `points_cnt` iterations:
                *   Generate a random offset [S1, unofficial].
                *   Compute local and global points [S1, unofficial].
                *   Get the field value and gradient [S1, unofficial].
                *   Add a plane defined by `point_4d` (local position, local value) and `normal_4d` (gradient, -1.0) to the solver [S1, unofficial].
                *   Accumulate the gradient in `avg_normal` [S1, unofficial].
        *   If `args.use_random_sampling` is false:
            *   Define `min_offset` as `0.25 * size` and `max_offset` as `size - min_offset` [S1, unofficial].
            *   Define 8 sample offsets at these corners [S1, unofficial].
            *   For each of the 8 samples:
                *   Compute local/global points, field value, gradient [S1, unofficial].
                *   Add a plane to the solver [S1, unofficial].
                *   Accumulate the gradient in `avg_normal` [S1, unofficial].
    *   Normalize `avg_normal` and store it in `node->normal` [S1, unofficial].
    *   Define `lower_bound` as `(min_corner, 0)` and `upper_bound` as `(min_corner + size, 0)` [S1, unofficial].
    *   Solve for the vertex using the solver with these bounds [S1, unofficial].
    *   Evaluate the error of the solved vertex. If `error > args.epsilon`, relax bounds to lowest/max float values and re-solve [S1, unofficial].
    *   Store the final vertex in `node->dualVertex` [S1, unofficial].
    *   If `vertex.w <= 0`, compute the global value and material, and store the material in `node->material` [S1, unofficial].
    *   Return true if `error <= args.epsilon`, false otherwise [S1, unofficial].
7.  **Splitting Decision (`shouldSplit`):**
    *   Compute the 8 global corner positions of the cell. Compute the field values at these corners [S1, unofficial].
    *   Initialize `error` to 0 [S1, unofficial].
    *   **Edge Error:** Define `dim1_corners`, `dim1_id_offsets`, and `dim1_offsets` for edge midpoints. For each dimension (0-2) and each of the 4 edges in that dimension:
        *   Compute the midpoint position [S1, unofficial].
        *   Predict the value as the average of the two endpoint values [S1, unofficial].
        *   Get the actual field value and gradient magnitude `k` [S1, unofficial].
        *   Add `abs(predict - actual) / k` to `error` [S1, unofficial].
        *   If `error > epsilon`, return true [S1, unofficial].
    *   **Face Error:** Define `dim2_corners`, `dim2_id_offsets`, and `dim2_offsets` for face midpoints. For each dimension (0-2) and each of the 2 faces in that dimension:
        *   Compute the face center position [S1, unofficial].
        *   Predict the value as the average of the 4 corner values [S1, unofficial].
        *   Get the actual field value and gradient magnitude `k` [S1, unofficial].
        *   Add `abs(predict - actual) / k` to `error` [S1, unofficial].
        *   If `error > epsilon`, return true [S1, unofficial].
    *   **Cell Center Error:**
        *   Compute the cell center position [S1, unofficial].
        *   Predict the value as the average of all 8 corner values [S1, unofficial].
        *   Get the actual field value and gradient magnitude `k` [S1, unofficial].
        *   Add `abs(predict - actual) / k` to `error` [S1, unofficial].
        *   If `error > epsilon`, return true [S1, unofficial].
    *   Return false if the accumulated error did not exceed `epsilon` [S1, unofficial].
8.  **Early Stop Decision (`shouldStopSplitting`):**
    *   Compute the base global point and the cell side length [S1, unofficial].
    *   Compute the diagonal length as `side * sqrt(3)` [S1, unofficial].
    *   For each of the 8 corners:
        *   If the absolute value of the field is less than or equal to the diagonal length, return false (do not stop splitting) [S1, unofficial].
    *   If all 8 corners have field values with absolute value greater than the diagonal, return true (stop splitting) [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Standard octree face/edge tables mapping face/edge index to child node indices
face_table_x = [[0, 4], [1, 5], [2, 6], [3, 7]]
face_table_y = [[0, 2], [1, 3], [4, 6], [5, 7]]
face_table_z = [[0, 1], [2, 3], [4, 5], [6, 7]]
edge_table_x = [[0, 1, 4, 5], [2, 3, 6, 7]]
edge_table_y = [[0, 2, 4, 6], [1, 3, 5, 7]]
edge_table_z = [[0, 1, 2, 3], [4, 5, 6, 7]]

def dmc_octree_contour_extraction(root_node, args):
    mesh = []
    vertex_map = {}
    cell_proc(root_node, args, mesh, vertex_map)
    return mesh

def cell_proc(node, args, mesh, vertex_map):
    if not node.is_subdivided():
        return
    sub = [node[i] for i in range(8)]
    for i in range(4):
        face_proc_x(sub[face_table_x[i][0]], sub[face_table_x[i][1]], args, mesh, vertex_map)
        face_proc_y(sub[face_table_y[i][0]], sub[face_table_y[i][1]], args, mesh, vertex_map)
        face_proc_z(sub[face_table_z[i][0]], sub[face_table_z[i][1]], args, mesh, vertex_map)
    for i in range(2):
        edge_proc_x(sub[edge_table_x[i][0]], sub[edge_table_x[i][1]], sub[edge_table_x[i][2]], sub[edge_table_x[i][3]], args, mesh, vertex_map)
        edge_proc_y(sub[edge_table_y[i][0]], sub[edge_table_y[i][1]], sub[edge_table_y[i][2]], sub[edge_table_y[i][3]], args, mesh, vertex_map)
        edge_proc_z(sub[edge_table_z[i][0]], sub[edge_table_z[i][1]], sub[edge_table_z[i][2]], sub[edge_table_z[i][3]], args, mesh, vertex_map)
    vert_proc(sub, args, mesh, vertex_map)

def face_proc_x(node_a, node_b, args, mesh, vertex_map):
    sub_table = []
    has_lesser = False
    for i in range(8):
        if node_a.is_subdivided():
            sub_table.append(node_a[i])
        else:
            sub_table.append(node_a)
        if node_a.is_subdivided():
            has_lesser = True
    if not has_lesser:
        return
    for i in range(4):
        face_proc_x(sub_table[face_table_x[i][0]], sub_table[face_table_x[i][1]], args, mesh, vertex_map)
    for i in range(2):
        edge_proc_y(sub_table[edge_table_y[i][0]], sub_table[edge_table_y[i][1]], sub_table[edge_table_y[i][2]], sub_table[edge_table_y[i][3]], args, mesh, vertex_map)
    for i in range(2):
        edge_proc_z(sub_table[edge_table_z[i][0]], sub_table[edge_table_z[i][1]], sub_table[edge_table_z[i][2]], sub_table[edge_table_z[i][3]], args, mesh, vertex_map)
    vert_proc(sub_table, args, mesh, vertex_map)

def face_proc_y(node_a, node_b, args, mesh, vertex_map):
    sub_table = []
    has_lesser = False
    for i in range(8):
        if node_a.is_subdivided():
            sub_table.append(node_a[i])
        else:
            sub_table.append(node_a)
        if node_a.is_subdivided():
            has_lesser = True
    if not has_lesser:
        return
    for i in range(4):
        face_proc_y(sub_table[face_table_y[i][0]], sub_table[face_table_y[i][1]], args, mesh, vertex_map)
    for i in range(2):
        edge_proc_x(sub_table[edge_table_x[i][0]], sub_table[edge_table_x[i][1]], sub_table[edge_table_x[i][2]], sub_table[edge_table_x[i][3]], args, mesh, vertex_map)
    for i in range(2):
        edge_proc_z(sub_table[edge_table_z[i][0]], sub_table[edge_table_z[i][1]], sub_table[edge_table_z[i][2]], sub_table[edge_table_z[i][3]], args, mesh, vertex_map)
    vert_proc(sub_table, args, mesh, vertex_map)

def face_proc_z(node_a, node_b, args, mesh, vertex_map):
    sub_table = []
    has_lesser = False
    for i in range(8):
        if node_a.is_subdivided():
            sub_table.append(node_a[i])
        else:
            sub_table.append(node_a)
        if node_a.is_subdivided():
            has_lesser = True
    if not has_lesser:
        return
    for i in range(4):
        face_proc_z(sub_table[face_table_z[i][0]], sub_table[face_table_z[i][1]], args, mesh, vertex_map)
    for i in range(2):
        edge_proc_x(sub_table[edge_table_x[i][0]], sub_table[edge_table_x[i][1]], sub_table[edge_table_x[i][2]], sub_table[edge_table_x[i][3]], args, mesh, vertex_map)
    for i in range(2):
        edge_proc_y(sub_table[edge_table_y[i][0]], sub_table[edge_table_y[i][1]], sub_table[edge_table_y[i][2]], sub_table[edge_table_y[i][3]], args, mesh, vertex_map)
    vert_proc(sub_table, args, mesh, vertex_map)

def edge_proc_x(node_a, node_b, node_c, node_d, args, mesh, vertex_map):
    # Not given in the sources.
    pass

def edge_proc_y(node_a, node_b, node_c, node_d, args, mesh, vertex_map):
    # Not given in the sources.
    pass

def edge_proc_z(node_a, node_b, node_c, node_d, args, mesh, vertex_map):
    # Not given in the sources.
    pass

def vert_proc(nodes, args, mesh, vertex_map):
    # Not given in the sources.
    pass

def build_node(node, args, size, min_corner):
    if size == 1:
        generate_dual_vertex(node, args, size, min_corner)
        return
    if args.use_early_split_stop and should_stop_splitting(node, args, size, min_corner):
        generate_dual_vertex(node, args, size, min_corner)
        return
    if args.use_simple_split_policy:
        if size == args.m_rootSize or should_split(node, args, size, min_corner):
            child_size = size / 2
            for i in range(8):
                child_min_corner = min_corner + vec3(i & 1, (i >> 1) & 1, (i >> 2) & 1) * child_size
                build_node(node[i], args, child_size, child_min_corner)
        else:
            generate_dual_vertex(node, args, size, min_corner)
    else:
        if size * 8 < args.m_rootSize and generate_dual_vertex(node, args, size, min_corner):
            return
        child_size = size / 2
        for i in range(8):
            child_min_corner = min_corner + vec3(i & 1, (i >> 1) & 1, (i >> 2) & 1) * child_size
            build_node(node[i], args, child_size, child_min_corner)

def generate_dual_vertex(node, args, size, min_corner):
    args.solver.reset()
    avg_normal = vec3(0, 0, 0)
    if args.use_random_sampling:
        points_cnt = int(6.0 * (size ** 0.5))
        for _ in range(points_cnt):
            offset = vec3(random.uniform(0, size), random.uniform(0, size), random.uniform(0, size))
            local_point = min_corner + offset
            value = args.field.get_value(local_point)
            gradient = args.field.get_gradient(local_point)
            point_4d = vec4(local_point, value)
            normal_4d = vec4(gradient, -1.0)
            args.solver.add_plane(point_4d, normal_4d)
            avg_normal += gradient
    else:
        min_offset = 0.25 * size
        max_offset = size - min_offset
        offsets = [
            vec3(min_offset, min_offset, min_offset), vec3(max_offset, min_offset, min_offset),
            vec3(min_offset, max_offset, min_offset), vec3(max_offset, max_offset, min_offset),
            vec3(min_offset, min_offset, max_offset), vec3(max_offset, min_offset, max_offset),
            vec3(min_offset, max_offset, max_offset), vec3(max_offset, max_offset, max_offset)
        ]
        for offset in offsets:
            local_point = min_corner + offset
            value = args.field.get_value(local_point)
            gradient = args.field.get_gradient(local_point)
            args.solver.add_plane(vec4(local_point, value), vec4(gradient, -1.0))
            avg_normal += gradient
    avg_normal = normalize(avg_normal)
    node.normal = avg_normal
    lower_bound = vec4(min_corner, 0)
    upper_bound = vec4(min_corner + vec3(size, size, size), 0)
    vertex = args.solver.solve(lower_bound, upper_bound)
    error = args.solver.evaluate_error(vertex)
    if error > args.epsilon:
        lower_bound = vec4(-float('inf'), -float('inf'), -float('inf'), 0)
        upper_bound = vec4(float('inf'), float('inf'), float('inf'), 0)
        vertex = args.solver.solve(lower_bound, upper_bound)
    node.dualVertex = vertex
    if vertex.w <= 0:
        global_value = args.field.get_value(vertex.xyz)
        node.material = compute_material(global_value)
    return error <= args.epsilon

def should_split(node, args, size, min_corner):
    corners = get_8_corners(min_corner, size)
    values = [args.field.get_value(c) for c in corners]
    error = 0.0
    
    # Edge error
    for dim in range(3):
        for edge in range(4):
            c1 = corners[edge * 2]
            c2 = corners[edge * 2 + 1]
            midpoint = (c1 + c2) / 2.0
            predicted = (values[edge * 2] + values[edge * 2 + 1]) / 2.0
            actual = args.field.get_value(midpoint)
            k = length(args.field.get_gradient(midpoint))
            error += abs(predicted - actual) / k
            if error > args.epsilon:
                return True
                
    # Face error
    for dim in range(3):
        for face in range(2):
            face_corners = []
            face_values = []
            for i in range(8):
                if (i >> dim) & 1 == face:
                    face_corners.append(corners[i])
                    face_values.append(values[i])
            center = sum(face_corners) / 4.0
            predicted = sum(face_values) / 4.0
            actual = args.field.get_value(center)
            k = length(args.field.get_gradient(center))
            error += abs(predicted - actual) / k
            if error > args.epsilon:
                return True
                
    # Cell center error
    center = sum(corners) / 8.0
    predicted = sum(values) / 8.0
    actual = args.field.get_value(center)
    k = length(args.field.get_gradient(center))
    error += abs(predicted - actual) / k
    if error > args.epsilon:
        return True
    return False

def should_stop_splitting(node, args, size, min_corner):
    diagonal = size * (3 ** 0.5)
    corners = get_8_corners(min_corner, size)
    for corner in corners:
        if abs(args.field.get_value(corner)) <= diagonal:
            return False
    return True

def get_8_corners(min_corner, size):
    corners = []
    for i in range(8):
        x = (i & 1) * size
        y = ((i >> 1) & 1) * size
        z = ((i >> 2) & 1) * size
        corners.append(min_corner + vec3(x, y, z))
    return corners
```

## Subtopics

### [MDC Octree Isosurface Extraction](3676-mdc-octree-isosurface-extraction.md)
MDC (Multi-Dimensional Cell) Octree Isosurface Extraction is an adaptive surface reconstruction algorithm that uses an octree data structure to recursively subdivide a 3D volume and generate a triangle mesh. It solves the problem of extracting isosurfaces from volumetric data with varying density, handling topology via vertex clustering and collapse logic to ensure manifold connectivity. It sets itself apart from its sibling [DMC Octree Contour Extraction](3661-dmc-octree-contour-extraction.md) by explicitly managing vertex clustering across shared edges and faces to resolve topological ambiguities in complex subdivisions, whereas DMC relies on a different contour extraction logic.

### [Multi-Resolution Dual Marching Cubes with Manifold Preservation](6571-multi-resolution-dual-marching-cubes-with-manifold-preservat.md)
Multi-Resolution Dual Marching Cubes with Manifold Preservation (MR-DMC) is a surface extraction method that generates closed, manifold meshes from segmented volumetric data using a generalized octree. It extends Dual Marching Cubes (DMC) by introducing a cell-based criterion for dual vertex generation to prevent non-manifold configurations, specifically addressing ambiguities where standard DMC cases 17 and 20 share an ambiguous face. Unlike Manifold Dual Contouring (MDC), which uses a bottom-up strategy, MR-DMC employs a top-down refinement strategy suitable for large datasets, and unlike standard DMC, it guarantees manifold surfaces without post-processing.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Not given in the sources.
*   **Strengths:** Not given in the sources.
*   **Limitations:** Not given in the sources.
*   **When to use:** Not given in the sources.
*   **When not:** Not given in the sources.

## Background
DMC Octree Contour Extraction is part of the `isomesh` library by Svenny [S1, unofficial]. The specific implementation details are derived from the `Svenny/isomesh` repository [S1, unofficial].

## Sources
[S1] Svenny/isomesh, https://github.com/Svenny/isomesh, fetched 2026-10-27 (unofficial)
[S2] REPRESENTATION AND STORAGE OF VOXEL TERRAIN FOR DESIGNING VIRTUAL REALITY SYSTEMS, https://doi.org/10.26102/2310-6018/2019.24.1.019, fetched 2026-10-26

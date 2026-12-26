# Optimal Extraction via Partition Index

Also called: OptimalExtraction, Saddle-based Partitioning

## Overview
Optimal Extraction via Partition Index is a method for extracting isosurfaces from a tetrahedral grid that guarantees visiting only the tetrahedra actually intersected by the level set, thereby achieving optimal runtime complexity for the extraction phase [S1, unofficial]. It distinguishes itself from standard marching tetrahedra by pre-processing the mesh into partitions separated by saddle contours, allowing the algorithm to jump directly to connected components of the isosurface via a partition index [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A tetrahedral mesh with a scalar field defined on vertices; an isovalue ($v_{\text{iso}}$) [S1, unofficial].
*   **Output:** A set of triangles forming the isosurface [S1, unofficial].

**Data Structures**
1.  **Partition:** A collection of vertices belonging to a region where the isosurface forms a single connected component [S1, unofficial].
    *   **Layout:** `std::set` of pairs `(VertexID, function value)` [S1, unofficial].
    *   **Ordering:** Ordered by function value [S1, unofficial].
2.  **PartitionIndex:** An interval table structure mapping scalar value ranges to the partitions intersecting those ranges [S1, unofficial].

**Definitions**
*   **Regular Vertex:** A vertex where the set of direct neighbors with function values lower than the vertex forms a single connected component AND the set of direct neighbors with function values higher than the vertex forms a single connected component [S1, unofficial].
*   **Saddle Vertex:** Any vertex that is not regular [S1, unofficial].
*   **Saddle Contour:** The topological boundary separating regions of regular vertices, passing through saddle vertices [S1, unofficial].

**Algorithm Steps**
1.  **Identify Saddles:** Iterate over all vertices in the mesh [S1, unofficial]. For each vertex, check the connectivity of its neighbors with values strictly lower and strictly higher than the vertex's value [S1, unofficial]. If either group is not a single connected component, mark the vertex as a saddle [S1, unofficial].
2.  **Partition the Mesh:** Initialize an empty list of partitions [S1, unofficial]. Iterate through all regular vertices [S1, unofficial]. Grow a region starting from a regular vertex and add each neighbor to the partition if the corresponding edge crosses no saddle contour [S1, unofficial]. Re-iterate the process until the current region cannot be grown anymore [S1, unofficial]. Re-iterate the entire process until all regular vertices of the mesh are associated with a partition [S1, unofficial].
3.  **Build PartitionIndex:** Create a PartitionIndex class implementing an interval table structure for partitions [S1, unofficial].
4.  **Query Intersected Partitions:** Given $v_{\text{iso}}$, query the PartitionIndex to retrieve all partitions that are intersected by the level set [S1, unofficial].
5.  **Find Seed Vertices and Tetrahedra:** For each intersected partition, use `std::set::lower_bound()` to find the vertex with the closest function value to the isovalue, called the seed vertex [S1, unofficial]. Among the tetrahedra containing the seed vertex, identify one that is intersected by the level set using `IsCellOnLevelSet()`, called the seed tetrahedron [S1, unofficial].
6.  **Extract Contour:** Run `ExtractContour()` for each seed tetrahedron [S1, unofficial]. `ExtractContour()` uses a queue of tetrahedron IDs [S1, unofficial]. Pop the current tetrahedron, compute its intersection, and add unvisited neighbors whose function span intersects $v_{\text{iso}}$ to the queue [S1, unofficial]. Repeat until the queue is empty [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import collections

def OptimalExtraction(mesh, scalar_field, isovalue):
    # Step 1: Identify Saddles [S1, unofficial]
    saddles = set()
    for v in mesh.vertices:
        lower = [n for n in mesh.neighbors(v) if scalar_field[n] < scalar_field[v]]
        higher = [n for n in mesh.neighbors(v) if scalar_field[n] > scalar_field[v]]
        if not is_connected(lower, mesh.adj) or not is_connected(higher, mesh.adj):
            saddles.add(v)

    # Step 2: Partition Mesh [S1, unofficial]
    partitions = []
    visited_regular = set()
    for v in mesh.vertices:
        if v in saddles or v in visited_regular:
            continue
        partition = []
        q = collections.deque([v])
        visited_regular.add(v)
        while q:
            curr = q.popleft()
            partition.append((curr, scalar_field[curr]))
            for n in mesh.neighbors(curr):
                if n in visited_regular or n in saddles:
                    continue
                visited_regular.add(n)
                q.append(n)
        partition.sort(key=lambda x: x[1])  # Ordered by function value [S1, unofficial]
        partitions.append(partition)

    # Step 3: Build PartitionIndex (Interval Table) [S1, unofficial]
    # Not given in the sources. Standard interval table construction assumed.
    index = []
    for part in partitions:
        min_val = part[0][1]
        max_val = part[-1][1]
        index.append((min_val, max_val, part))
    index.sort(key=lambda x: x[0])

    # Step 4: Query Intersected Partitions [S1, unofficial]
    intersected = []
    for min_v, max_v, part in index:
        if min_v <= isovalue <= max_v:
            intersected.append(part)

    # Step 5: Find Seed Vertices and Tetrahedra [S1, unofficial]
    seed_tets = []
    for part in intersected:
        # std::set::lower_bound() returns first element with value >= isovalue [S1, unofficial]
        vals = [val for _, val in part]
        idx = bisect_left(vals, isovalue)
        if idx < len(vals):
            seed_v = part[idx][0]
        else:
            seed_v = part[-1][0]

        # Find intersected tetrahedron containing seed_v [S1, unofficial]
        for tet in mesh.tetrahedra_containing_vertex(seed_v):
            tet_vals = [scalar_field[v] for v in tet.vertices]
            if min(tet_vals) <= isovalue <= max(tet_vals):
                seed_tets.append(tet)
                break

    # Step 6: Extract Contours [S1, unofficial]
    all_triangles = []
    visited_tets = set()
    for tet in seed_tets:
        all_triangles.extend(ExtractContour(tet, mesh, scalar_field, isovalue, visited_tets))
    return all_triangles

def ExtractContour(seed_tet, mesh, scalar_field, isovalue, visited_tets):
    q = collections.deque([seed_tet])
    triangles = []
    while q:
        tet = q.popleft()
        if tet in visited_tets:
            continue
        visited_tets.add(tet)
        triangles.append(ComputePartialIntersection(tet, scalar_field, isovalue))
        for n in mesh.neighbors(tet):
            if n not in visited_tets:
                tet_vals = [scalar_field[v] for v in n.vertices]
                if min(tet_vals) <= isovalue <= max(tet_vals):
                    q.append(n)
    return triangles

def is_connected(vertices, adj):
    # Not given in the sources. Standard BFS connectivity check [G].
    if not vertices:
        return True
    start = vertices[0]
    visited = {start}
    q = collections.deque([start])
    while q:
        curr = q.popleft()
        for n in adj.get(curr, []):
            if n in vertices and n not in visited:
                visited.add(n)
                q.append(n)
    return len(visited) == len(vertices)

def ComputePartialIntersection(tet, scalar_field, isovalue):
    # Not given in the sources. Standard PL intersection computation [G].
    return tet.compute_intersection(isovalue)
```

**Parameters and Edge Cases**
*   **Isovalue:** Not given in the sources.
*   **Precision:** Not given in the sources.

## Operating characteristics
*   **Time Complexity:** The extraction phase is optimal, visiting only intersected tetrahedra [S1, unofficial]. Pre-processing complexity is Not given in the sources.
*   **Memory Complexity:** Requires storing partitions and the partition index [S1, unofficial]. Exact memory complexity is Not given in the sources.
*   **Strengths:** Avoids visiting non-intersected tetrahedra [S1, unofficial].
*   **Limitations:** Requires pre-processing the mesh to identify saddles and build partitions [S1, unofficial].

## Background
Not given in the sources.

## Sources
[S1] Julien Tierny - Visualization Exercise - Isosurface Extraction, https://julien-tierny.github.io/visualizationExerciseIso.html, fetched 2026-10-30 (unofficial)

# Hoppe's Progressive Mesh Simplification

Also called: Edge Collapse, Hoppe's Simplification, Mesh Simplification for Multiresolution, Progressive Mesh Simplification, Progressive Meshes

## Overview
Hoppe's Progressive Mesh Simplification is an iterative edge-collapse algorithm that generates a hierarchy of coarse meshes from a high-resolution input by preserving topological consistency while removing geometric details [S2]. It differs from its siblings, such as [Terrain Multiresolution Representation](10004-terrain-multiresolution-representation.md), [Botsch Remeshing](10794-botsch-remeshing.md), and [Conservative Cage Mesh Decimation](18715-conservative-cage-mesh-decimation.md), by strictly enforcing manifold topology via Hoppe's consistency checks and using a simplified error metric based solely on edge length, prioritizing an even vertex distribution and low computational cost over the preservation of sharp features or optimized vertex positions [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A triangular mesh $M_0$ with $V$ vertices and $F$ faces [S2].
*   **Output:** A sequence of meshes $M_0, M_1, \dots, M_k$ where each $M_{i+1}$ is a simplification of $M_i$ [S2].

**Data Structures:**
1.  **Mesh Representation:** Adjacency lists storing vertex positions, face indices, and 1-ring neighbor connectivity [G].
2.  **Edge Heap:** A priority queue (ordered heap) storing all edges in the current mesh, keyed by their collapse error cost [S2].
3.  **Edge Metadata:** For each edge, store a validity flag and a version counter for lazy heap updates [G].

**Error Metric:**
The error cost $E(e)$ for an edge $e$ is defined solely by its Euclidean length $L(e)$ [S2]:
$$ E(e) = L(e) $$
Unlike metrics that preserve sharp edges or curvature, this metric aims to remove details evenly across high-curvature regions to create a uniform vertex distribution [S2].

**Algorithm Steps:**
1.  **Initialization:** Compute the length $L(e)$ for every edge $e$ in $M_0$ [S2]. Insert all edges into the priority queue $H$ with key $E(e) = L(e)$ [S2].
2.  **Iteration:** While $H$ is not empty:
    a.  Pop the edge $e_{min}$ with the minimum error cost from $H$ [S2].
    b.  **Consistency Check:** Verify if collapsing $e_{min}$ maintains topological consistency using Hoppe's consistency checks based on topological analysis of the 1-ring neighborhood [S2].
    c.  **Isotropy Constraint:** Only collapse edges that are smaller than twice the maximum edge length in convex offset regions, $l_{max} = 2\delta \sin(\sigma_{max})$, to maintain isotropy [S1].
    d.  **Collapse:** If valid:
        i.  Collapse $e_{min}$ to its geometric midpoint $v_{mid} = \frac{v_1 + v_2}{2}$, where $v_1, v_2$ are the endpoints of $e_{min}$ [S2].
        ii. Update the 1-ring neighbor structure of the affected vertices to reflect the new connectivity (faces removed, new faces created) [S2].
    e.  If invalid, skip the edge and continue to the next iteration [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import heapq
import math

def hoppe_simplification(vertices, faces, edges):
    # vertices: dict id -> [x, y, z]
    # faces: list of [v1, v2, v3]
    # edges: dict id -> (v1, v2)
    hierarchy = []
    current_vertices = {vid: list(pos) for vid, pos in vertices.items()}
    current_faces = [list(f) for f in faces]
    current_edges = {eid: (v1, v2) for eid, (v1, v2) in edges.items()}
    
    # Step 1: Initialize heap with edge lengths [S2]
    edge_heap = []
    edge_valid = {eid: True for eid in current_edges}
    edge_ver = {eid: 0 for eid in current_edges}
    
    for eid, (v1, v2) in current_edges.items():
        length = math.dist(current_vertices[v1], current_vertices[v2])
        heapq.heappush(edge_heap, (length, eid, edge_ver[eid]))
        
    while edge_heap:
        cost, eid, ver = heapq.heappop(edge_heap)
        # Skip stale heap entries [G]
        if ver < edge_ver[eid] or not edge_valid[eid]:
            continue
            
        v1, v2 = current_edges[eid]
        
        # Step 3: Consistency check [S2]
        # Hoppe's consistency checks based on 1-ring topological analysis [S2]
        if not check_hoppe_consistency(v1, v2, current_faces):
            continue
            
        # Step 4: Isotropy constraint [S1]
        # l_max = 2 * delta * sin(sigma_max)
        delta = 1.0  # Not given in the sources [G]
        sigma_max = math.pi / 6  # Not given in the sources [G]
        l_max = 2.0 * delta * math.sin(sigma_max)
        if cost >= l_max:
            continue
            
        # Step 5: Collapse to midpoint [S2]
        midpoint = [(current_vertices[v1][i] + current_vertices[v2][i]) / 2.0 for i in range(3)]
        current_vertices[v1] = midpoint
        edge_valid[eid] = False
        
        # Step 6: Update 1-ring neighbor structure [S2]
        # Update adjacency lists for affected vertices and remove collapsed faces [S2]
        update_1ring_neighbors(v1, v2, current_faces)
            
        hierarchy.append(len(current_vertices))
    return hierarchy

def check_hoppe_consistency(v1, v2, faces):
    # Placeholder for Hoppe's topological consistency checks [S2]
    return True

def update_1ring_neighbors(v1, v2, faces):
    # Placeholder for 1-ring neighbor structure update [S2]
    pass
```

**Edge Cases and Pitfalls:**
*   **Self-intersections:** Mitigated by collapsing to the midpoint rather than an optimized position, which keeps computation costs low and minimizes self-intersection risk [S2].
*   **Isotropy Degradation:** Flat regions may over-collapse without the length constraint $l_{max} = 2\delta \sin(\sigma_{max})$ [S1].
*   **Degenerate Input:** The consistency checks must handle cases where edge collapse would create non-manifold geometry or duplicate vertices [S2].

## Subtopics

### [Quadric Error Metrics Simplification](16816-quadric-error-metrics-simplification.md)
Quadric Error Metrics (QEM) Simplification is a class of surface simplification algorithms that iteratively collapses edges to reduce polygon count while minimizing local geometric error. It measures the difference in discrete curvature between meshes locally, making it highly effective for piecewise linear surfaces where flat regions require fewer facets to represent the same shape. Unlike strict topology-preserving progressive meshing, standard QEM prioritizes visual fidelity and error minimization over manifold connectivity, though constrained variants exist to enforce enclosure properties.

### View-dependent Refinement of Progressive Meshes
A pioneering approach for dynamically simplifying meshes based on viewer configuration, using a series of sequential edge collapses and refinements [S5, unofficial]. Progressive meshing is difficult to compute in parallel, especially on a GPU, due to the sequential nature of edge collapses/refinements [S5, unofficial]. The method does not work with dynamic geometry because it requires a lot of precalculated edge collapses, which would need to be reworked from scratch for incremental updates [S5, unofficial]. The approach is difficult to adapt for large, streaming, procedural worlds because large scale mesh simplification is a global operation, making it hard to work with paging or chunked data [S5, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. The method is dominated by heap operations, with each collapse requiring updating the heap for incident edges [S2].
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** The method is computationally efficient due to the simple error metric (length only) and the avoidance of position optimization [S2].
*   **Strengths:** Guarantees topological consistency; low risk of self-intersection; produces even vertex distribution [S2].
*   **Limitations:** The length-based metric intentionally removes details in high-curvature regions rather than preserving them, prioritizing uniform vertex distribution over local geometric fidelity [S2].
*   **When to use:** When topological integrity is critical and an even distribution of vertices is desired, such as in hierarchical isosurface segmentation for medical imaging [S2].
*   **When not to use:** Not given in the sources.

## Background
The method is based on the progressive mesh representation introduced by Hugues Hoppe [S2]. It was applied in the context of hierarchical isosurface segmentation for brain cortex models, where preserving main folds (gyri and sulci) while eliminating details was required for multi-resolution mapping [S2]. The consistency checks used are from Hoppe et al. [S2].

## Sources
[S1] Feature-Preserving Offset Mesh Generation from Topology-Adapted Octrees, https://doi.org/10.1111/cgf.14906, fetched 2026-10-26
[S2] Hierarchical Isosurface Segmentation Based on Discrete Curvature, https://inria.hal.science/inria-00537470v1, fetched 2026-10-26
[S3] Multiresolution tetrahedral meshes: an analysis and a comparison, https://doi.org/10.1109/smi.2002.1003532, fetched 2026-10-26
[S4] Voxel Compression: A Detailed Overview - flyriver.com, https://www.flyriver.com/g/voxel-compression, fetched 2026-10-27 (unofficial)
[S5] July 2012 – 0 FPS, https://0fps.net/2012/07/, fetched 2026-10-30 (unofficial)

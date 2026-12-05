# Edge Split
Also called: Vertex Split

## Overview
Edge split (vertex split) is a topological refinement operation that increases mesh density in regions where normal deviation exceeds a user-defined threshold [S1]. It serves as the inverse of edge collapse, expanding a single vertex into an edge to provide additional degrees of freedom for subsequent vertex relocation or geometry adaptation [S2]. Unlike edge collapse, which reduces complexity in smooth regions, edge split is applied when the mesh lacks sufficient resolution to capture curvature or concave creases accurately [S1].

## How it works
**Inputs:**
- A triangular or tetrahedral mesh $M$.
- A maximum normal deviation threshold $\sigma_{max}$ [S1].
- An optional minimum edge length parameter $L_{min}$ [S1].

**Outputs:**
- A modified mesh $M'$ with an increased vertex count in refined regions [S1].

**Data Structures:**
- The mesh is represented as a collection of elements (triangles or tetrahedra) with connectivity information [G].
- For each triangle $t$, the normal deviation $\sigma(t)$ is computed by comparing the triangle normal to offset normals at sample points within the triangle [S1].

**Steps:**
1. **Candidate Identification:** Iterate through all triangles $t$ in the mesh [S1]. Compute $\sigma(t)$. If $\sigma(t) > \sigma_{max}$, identify the longest edge of $t$ as a candidate for splitting [S1].
2. **Length Filtering:** For each candidate edge $e$, check its length $|e|$ [G]. If $|e| < L_{min}$, discard the candidate to avoid refining features smaller than the user's interest [S1].
3. **Vertex Splitting:** For each valid candidate edge, perform the split:
   - **For Triangular Meshes:** The edge is split into two edges meeting at a new vertex $v_{new}$ [G]. The new vertex position is determined by a vertex relocation step (e.g., using Quadratic Error Metrics) to minimize normal deviation [S1].
   - **For Tetrahedral Meshes:** The operation expands a vertex $v$ into an edge $e$ with endpoints $v'$ and $v''$ [S2]. Partition the tetrahedra incident at $v$ into two subsets, which are separated by a fan of triangles incident at $v$ [S2]. Deform the tetrahedra in the first subset to become incident at $v'$, and those in the second subset to become incident at $v''$ [S2]. Transform the triangles belonging to the fan into tetrahedra incident at the new edge $e$ [S2].
4. **Batch Execution:** Perform only a single batch of edge split operations [S1]. Newly created edges are not considered as candidates for recursive splitting in the same pass [S1]. This ensures the operation adds flexibility without immediately triggering further splits, leaving the reduction of normal deviation to subsequent vertex relocation steps [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def edge_split(mesh, sigma_max, L_min=None):
    """Performs a single batch of edge splits on the mesh."""
    candidates = []
    # Step 1 & 2: Identify candidates
    for triangle in mesh.triangles:
        # Compute normal deviation by comparing triangle normal to offset normals at sample points [S1]
        sigma_t = compute_normal_deviation(triangle)
        if sigma_t > sigma_max:
            longest_edge = max(triangle.edges, key=lambda e: e.length)
            if L_min is None or longest_edge.length >= L_min:
                candidates.append(longest_edge)
    # Step 3: Execute splits
    for edge in candidates:
        # Locate new vertex using vertex relocation step (e.g., QEM) [S1]
        new_vertex = relocate_vertex(edge, mesh)
        # Split topology: for triangles, split edge at new_vertex; for tetrahedra, partition incident cells [S2]
        split_edge_topology(edge, new_vertex, mesh)
    return mesh

def compute_normal_deviation(triangle):
    # Projects sample points within the triangle onto the input mesh
    # and compares the triangle normal to offset normals at those points [S1]
    # Uses an acceleration structure (e.g., AABB tree) for projection [S1]
    # Not given in the sources.

def relocate_vertex(edge, mesh):
    # Minimizes normal deviation using Quadratic Error Metrics (QEM) [S1]
    # Not given in the sources.

def split_edge_topology(edge, new_vertex, mesh):
    # For triangles: splits edge, creates new vertex, updates faces
    # For tetrahedra: partitions incident tetrahedra into two subsets,
    # separates them by a fan of triangles incident at v,
    # deforms tetrahedra to be incident at v' and v'',
    # and transforms fan triangles into tetrahedra incident at the new edge [S2]
    # Not given in the sources.
```

**Edge Cases and Pitfalls:**
- **Recursive Splitting:** The method explicitly avoids recursive splitting in the same batch to prevent uncontrolled mesh growth and to allow vertex relocation to stabilize the geometry first [S1].
- **Precision:** Computing exact normal deviation is time-consuming as it requires optimization for local mapping, so an acceleration structure like an AABB tree is used to project sample points onto the input mesh [S1].
- **Boundary Conditions:** The operation must maintain conforming updates, meaning it does not split the simplexes in the combinatorial boundary of the update [S2].

## Subtopics

### Edge Subdivision
Subdivides edges belonging to low-resolution cells and inserts new vertices matching the locations of vertices belonging to adjacent high-resolution cells [S3, unofficial]. Creates a problem if the low-resolution cell is trivial and has no edges to subdivide [S3, unofficial]. When level-of-detail boundaries are not fixed, multiple triangulations must be stored for each low-resolution cell, one for each configuration in which different neighboring cells are triangulated at the same resolution or higher resolutions [S3, unofficial].

## Operating characteristics
- **Time Complexity:** Dominated by the computation of normal deviation for all triangles, which involves geometric queries (e.g., ray casting or projection) [S1]. The splitting itself is linear in the number of candidate edges [S1].
- **Memory Complexity:** Increases linearly with the number of split vertices and edges [S1].
- **Strengths:** Effectively increases mesh flexibility in high-curvature regions, allowing subsequent relocation steps to better approximate the target geometry [S1]. It detects concave creases implicitly [S1].
- **Limitations:** Does not guarantee a reduction in normal deviation on its own; it only adds degrees of freedom [S1]. Requires a subsequent vertex relocation step to realize the geometric improvement [S1].

## Background
Edge split is a fundamental operation in adaptive mesh refinement and multiresolution mesh generation [S1, S2]. It is widely used in feature-preserving offset mesh generation [S1] and multiresolution tetrahedral mesh frameworks [S2]. The concept of vertex splitting as the inverse of edge collapse is central to maintaining mesh quality and adaptivity in both triangular and tetrahedral meshes [S2].

## Sources
[S1] Feature-Preserving Offset Mesh Generation from Topology-Adapted Octrees, https://doi.org/10.1111/cgf.14906, fetched 2026-10-26
[S2] Multiresolution tetrahedral meshes: an analysis and a comparison, https://doi.org/10.1109/smi.2002.1003532, fetched 2026-10-26
[S3] PDF Voxel-Based Terrain for Real-Time Virtual Simulations, https://www.transvoxel.org/Lengyel-VoxelTerrain.pdf, fetched 2026-10-29 (unofficial)

# Recursive Subdivision


## Overview
Recursive Subdivision is a deterministic method for generating a nested, conforming tetrahedral mesh from a regular volumetric grid by recursively bisecting tetrahedra [S1]. It solves the problem of maintaining mesh conformity and element quality during adaptive refinement by enforcing a strict cyclic order of bisection steps based on geometric configuration [S1]. The method guarantees that all generated tetrahedra fall into one of three specific cases, ensuring well-shaped elements without degradation [S1, Parent].

## How it works
**Inputs:** A regular volumetric grid of dimensions $(2N+1) \times (2N+1) \times (2N+1)$, where $N \ge 1$ [S1]. The grid defines an initial set of tetrahedra (typically 12 tetrahedra per unit cube in the initial decomposition, though the exact initial decomposition is assumed to be completed prior to this recursive phase) [S1].

**Outputs:** A hierarchical tetrahedral mesh where each level of recursion adds new vertices (Dividing Points) and splits existing tetrahedra into two [S1].

**Data Structures:**
*   **Vertex Index:** Each vertex in the grid is assigned a unique integer index to determine the bisection edge [S1]. For a vertex at grid coordinates $(i, j, k)$, the index is defined as:
    $$ \text{Index} = i + j(2N+1) + k(2N+1)^2 $$
    [S1]
*   **Dividing Point (DP):** A new vertex created at the midpoint of an edge [S1]. Its index is the average of the indices of the two endpoints of that edge [S1].
*   **Tetrahedron Configuration:** Each tetrahedron is classified into one of three cases (Case 1, Case 2, or Case 3) based on the orientation of its faces relative to the coordinate planes [S1].

**Numbered Steps:**

1.  **Initial State:** Assume the volume has been decomposed into an initial set of tetrahedra [S1]. According to the source, after the initial subdivision, all 12 generated tetrahedra belong to **Case 1** [S1].
2.  **Classification:** For any generated tetrahedron, determine its configuration:
    *   **Case 1:** Exactly one face is parallel to a coordinate plane. On this face, there is exactly one edge $L$ that is NOT parallel to any coordinate axis [S1].
    *   **Case 2:** Exactly one face is parallel to a coordinate plane. On this face, there is exactly one edge $L$ that IS parallel to a coordinate axis [S1].
    *   **Case 3:** Exactly two faces are parallel to coordinate planes. Edge $L$ is the edge that does not belong to either of these two faces [S1].
3.  **Bisection (Step Selection):**
    *   Identify edge $L$ based on the case.
    *   Calculate the midpoint of edge $L$. This midpoint is the Dividing Point (DP) [S1].
    *   Split the tetrahedron into two new tetrahedra using the plane passing through the DP and the edge opposite to $L$ [S1].
    *   The type of subdivision performed is determined by the case:
        *   If Case 1, perform **Step 1** subdivision [S1].
        *   If Case 2, perform **Step 2** subdivision [S1].
        *   If Case 3, perform **Step 3** subdivision [S1].
4.  **Recursion and Cycle:**
    *   After Step 1 subdivision, the newly generated tetrahedra are all in **Case 2** [S1].
    *   After Step 2 subdivision, the newly generated tetrahedra are all in **Case 3** [S1].
    *   After Step 3 subdivision, the newly generated tetrahedra are all in **Case 1** [S1].
    *   The process repeats: if further refinement is needed, Step 1 is performed again on the Case 1 tetrahedra, followed by Step 2, then Step 3, and so on [S1].
5.  **Termination:** The recursion stops when the desired resolution is reached or when all points of the original volume grid have been added to the framework (e.g., for $N=1$, the process ends after Step 2) [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def recursive_subdivision(tetrahedra, max_depth, N):
    """
    Recursively subdivide tetrahedra based on geometric configuration.
    
    Args:
        tetrahedra: List of Tetrahedron objects to be subdivided.
        max_depth: Maximum number of recursive steps to perform.
        N: Grid parameter defining volume size (2N+1)^3.
        
    Returns:
        List of all tetrahedra after subdivision.
    """
    if max_depth == 0 or not tetrahedra:
        return tetrahedra

    next_tetrahedra = []
    
    for tet in tetrahedra:
        tet_case = classify_tetrahedron(tet)
        
        # Find the specific edge L for this tetrahedron
        v_a, v_b = get_edge_L(tet, tet_case)
        
        # Calculate Dividing Point (DP) position
        dp_pos = (v_a.position + v_b.position) / 2.0
        
        # Identify vertices of the opposite edge (C, D)
        v_c, v_d = [v for v in tet.vertices if v not in (v_a, v_b)]
        
        # Split tetrahedron into two: A-C-D-DP and B-C-D-DP
        # The plane passes through DP and the OPPOSITE edge (C-D)
        tet1 = Tetrahedron([v_a, v_c, v_d, dp_pos])
        tet2 = Tetrahedron([v_b, v_c, v_d, dp_pos])
        
        next_tetrahedra.append(tet1)
        next_tetrahedra.append(tet2)

    return recursive_subdivision(next_tetrahedra, max_depth - 1, N)

def classify_tetrahedron(tet):
    """
    Classifies a tetrahedron into Case 1, 2, or 3.
    """
    parallel_faces = [f for f in tet.get_faces() if is_parallel_to_coord_plane(f)]
    count = len(parallel_faces)
    
    if count == 1:
        face = parallel_faces[0]
        non_parallel_edges = [e for e in face.get_edges() if not is_parallel_to_coord_axis(e)]
        # Case 1: one edge L NOT parallel to any coord axis
        # Case 2: one edge L IS parallel to a coord axis
        return 1 if len(non_parallel_edges) == 1 else 2
    elif count == 2:
        return 3 # Case 3: two faces parallel to coord planes
    return 0

def get_edge_L(tet, case):
    """
    Returns the two vertices of edge L for the given case.
    """
    if case == 1:
        for face in tet.get_faces():
            if is_parallel_to_coord_plane(face):
                for edge in face.get_edges():
                    if not is_parallel_to_coord_axis(edge):
                        return edge.vertices
    elif case == 2:
        for face in tet.get_faces():
            if is_parallel_to_coord_plane(face):
                for edge in face.get_edges():
                    if is_parallel_to_coord_axis(edge):
                        return edge.vertices
    elif case == 3:
        parallel_faces = [f for f in tet.get_faces() if is_parallel_to_coord_plane(f)]
        parallel_vertices = set()
        for f in parallel_faces:
            parallel_vertices.update(f.vertices)
        for edge in tet.get_edges():
            if not any(v in parallel_vertices for v in edge.vertices):
                return edge.vertices
    return None

def get_vertex_index(vertex, N):
    """
    Calculates the unique index for a vertex.
    """
    i, j, k = vertex.grid_coords
    return i + j * (2 * N + 1) + k * (2 * N + 1) ** 2

def is_parallel_to_coord_plane(face):
    """
    Checks if the normal of the face is parallel to a coordinate axis.
    """
    normal = face.normal
    return abs(normal.x) > 0.9 or abs(normal.y) > 0.9 or abs(normal.z) > 0.9

def is_parallel_to_coord_axis(edge):
    """
    Checks if the edge vector is parallel to a coordinate axis.
    """
    vec = edge.vector
    return abs(vec.x) > 0.9 or abs(vec.y) > 0.9 or abs(vec.z) > 0.9
```

**Parameters:**
*   $N$: Grid parameter. For $N=1$, the volume is $3 \times 3 \times 3$ [S1]. For $N=2$, it is $5 \times 5 \times 5$ [S1].

**Edge Cases and Pitfalls:**
*   **Precision:** The vertex index calculation relies on integer arithmetic. Floating-point errors in coordinate calculations must be handled to ensure correct classification of parallelism [S1].
*   **Boundary Conditions:** The method assumes a regular grid [S1]. Irregular boundaries may require special handling not described in the core recursive step [S1].

## Subtopics

### [Longest Edge Bisection (LEB) Tetrahedral Hierarchy](2486-longest-edge-bisection-leb-tetrahedral-hierarchy.md)
The Longest Edge Bisection (LEB) Tetrahedral Hierarchy is a recursive mesh subdivision method that generates a nested, conforming tetrahedral mesh from an initial cubic domain. It solves the problem of crack formation at resolution boundaries in adaptive volume rendering by ensuring that neighboring cells of different refinement levels share identical faces. Unlike sibling methods that may rely on stitching or complex connectivity updates, LEB guarantees element quality preservation through cyclic shape repetition, producing only well-shaped tetrahedra without degradation.

### [Slow Growing Subdivision Connectivity](7646-slow-growing-subdivision-connectivity.md)
Slow Growing Subdivision (SGS) is a volumetric subdivision scheme that refines meshes of arbitrary topology and dimension by splitting cells in independent stages, thereby avoiding the exponential vertex proliferation characteristic of tensor-product schemes. It generalizes Catmull-Clark refinement rules into a multi-tier connectivity structure, allowing gradual resolution increase with small stencils while naturally handling sharp features and adaptive refinement without temporary partitions. Unlike [Longest Edge Bisection (LEB) Tetrahedral Hierarchy](2486-longest-edge-bisection-leb-tetrahedral-hierarchy.md), which is restricted to simplicial complexes, SGS operates on general polyhedral cells.

### [fi-subdivision scheme](19089-fi-subdivision-scheme.md)
The fi-subdivision scheme (also known as 1/2-subdivision) is a regular hierarchical data organization for $n$-dimensional grids that doubles the overall number of vertices in each subdivision step. It solves the problem of achieving fine granularity and high adaptivity in multiresolution representations, particularly for time-varying volume data, by requiring fewer vertices than octrees to satisfy approximation bounds. Unlike octree refinement, which grows the vertex count by a factor of $2^n$ in every dimension, fi-subdivision provides a growth factor of 2, making it more efficient for spatial dimensions.

### [Adaptive Subdivision for Unsteady Flows](21515-adaptive-subdivision-for-unsteady-flows.md)
This method extends tetrahedral mesh subdivision to unsteady flow volumes by handling adaptation in both spatial (cross-sectional) and temporal (time-direction) domains. Unlike static flow methods that only subdivide at the flow front, this approach allows subdivision and deletion anywhere in the volume to maintain constant spacing between particle layers. It trades absolute accuracy for real-time performance by avoiding the costly re-interpolation of Shaffer et al..

### Face-Block Finite State Machine
A finite state machine that tracks isosurface topology evolution across a face block containing a face saddle, using sequential vertex sweeps to generate and disambiguate topological cases [S2]. It subdivides the face block into four simple blocks via planes through the face saddle perpendicular to the face [S2]. Vertices on the $x=0$ plane get the isovalue $f$ (face saddle) [S2]. Points on the upper saddle plane get values between $u$ and $l$ [S2]. The sweep starts at case 0 [S2]. Sweeping past vertex $0_{ul}$ or $0_{lu}$ generates case 1 in one sub-block and case 0 in three others, yielding overall case 1 [S2]. Sweeping past the other of $0_{lu}/0_{ul}$ generates Nielson's case 3.0 (two separate surfaces) [S2]. Sweeping past $f$ generates case 5 in two sub-blocks and case 8 in the other two, yielding overall case 3.1 (single tent-like surface) [S2]. Sweeping past $u$ generates cases $1^*C$, $2^*C$, $2^*C$, $5$, yielding overall case $1^*C$ [S2]. The process continues until case $0^*C$ is reached [S2]. This method uses the face saddle to disambiguate between topological cases 3.0 and 3.1, functioning identically to the Asymptotic Decider [S2].

### Progressive Subdivision Refinement
A method employing coarse Bloomenthal polygonization in conjunction with a progressive subdivision-based refinement algorithm to achieve more regular tessellations in faster runtime [S3, unofficial].

### 3D Lifting Scheme for 3^2 Subdivision
Generalization of 2D lifting ideas to 3D for face and edge cases of $3^2$ subdivision, considering only linear B-spline wavelets for high approximation quality [S4, unofficial]. In the face case, analogous versions of masks (8) and (9) are applied theoretically [S4, unofficial]. Values at blue/green vertices vanish due to linear/bilinear interpolation assumptions [S4, unofficial]. The mask for the next s-lift reduces to an analogous mask (7) [S4, unofficial]. In the edge case, which is topologically equivalent to the face case, analogous versions of masks (8) and (9) are applied theoretically [S4, unofficial]. Blue/green vertices vanish [S4, unofficial]. The mask for the final w-lift reduces to an analogous mask (10) [S4, unofficial]. A pitfall is that when green vertex values are available, they should be computed only from black vertices [S4, unofficial].

### Catmull-Clark Subdivision Prolongation
A prolongation operator for voxel simplification that replaces the identity corner weight with Catmull-Clark subdivision weights to approximate B-spline functions of higher order, aiming to smooth details more naturally than trilinear interpolation [S5, unofficial]. For a voxel corner, set $n=8$ [S5, unofficial]. Identify the 3 edge points $E$ (corners connected by edges) and 3 face points $F$ (corners sharing a face but not an edge) [S5, unofficial]. Exclude the diagonal point inside the volume [S5, unofficial]. Calculate $q$ using the formula:
$$ q = \frac{F}{n} + \frac{2E}{n} + \frac{P(n-3)}{n} $$
where $q$ is the new calculated vertex, $n$ is the number of vertices (8 for a voxel corner), $F$ is the average of all adjacent face points, $E$ is the average of all adjacent edge points, and $P$ is the original point [S5, unofficial]. Tests on the dragon dataset showed similar RMSE results to adaptive simplification but worse memory compression rates [S5, unofficial]. Compared to the standard adaptive sampling identity weight, this method yields similar RMSE but worse memory compression rates because the initial function is trilinear while Catmull-Clark approximates higher-order B-splines [S5, unofficial].

### Gradient Subdivision for Super-Resolution
A method to compute gradients for the super-resolution ROI by applying the same B-spline subdivision algorithm used for scalar values to pre-normalized gradient vectors, leveraging the unit summation property to maintain normalization without square roots [S6]. Evaluating gradients via central differences requires a square root operation for normalization, which is slow [S6]. Subdivision avoids this [S6].

## Operating characteristics
*   **Time Complexity:** The method is recursive [S1]. Each step doubles the number of tetrahedra [S1]. If $D$ is the depth of recursion, the number of tetrahedra grows as $O(2^D)$ [S1]. The classification and bisection of each tetrahedron is $O(1)$ [S1]. Total time is $O(2^D)$ [S1].
*   **Memory Complexity:** The mesh size grows exponentially with depth [S1]. The number of vertices also grows, but the index calculation allows for efficient lookup if the grid structure is maintained [S1].
*   **Scaling:** The method scales well with resolution increases defined by $N$. For $N=1$, the process is shallow. For larger $N$, deeper recursion is required [S1].
*   **Strengths:** Guarantees conforming meshes without cracks. Preserves element quality. Deterministic and simple to implement [S1, Parent].
*   **Limitations:** Restricted to regular grids. The cyclic nature of cases may not be optimal for all adaptive criteria (e.g., error-based refinement) [S1].
*   **When to use:** When a regular, conforming tetrahedral hierarchy is needed from a regular grid, particularly for adaptive volume rendering where crack-free boundaries are critical [S1, Parent].
*   **When not to use:** For irregular domains or when non-uniform refinement based on complex error metrics is required without additional logic [S1].

## Background
Recursive Subdivision was introduced in the paper "Multiresolution tetrahedral framework for visualizing regular volume data" [S1]. It is based on Hebert's decomposition for finite element meshes [S1]. The method was developed to provide a structured way to refine tetrahedral meshes while maintaining conformity and quality, addressing issues in adaptive volume rendering where resolution waste in empty regions is a problem [Parent].

## Sources
[S1] Multiresolution tetrahedral framework for visualizing regular volume data, https://doi.org/10.5555/266989.267040, fetched 2026-10-30
[S2] (No) More Marching Cubes, https://doi.org/10.2312/vg/vg07/081-090, fetched 2026-10-26
[S3] RAY TRACING IMPLICIT SURFACES FOR INTERACTIVE ..., https://www.sci.utah.edu/~knolla/thesis.pdf, fetched 2026-10-29 (unofficial)
[S4] Hierarchical Volume Representation with 3{radical}2 Subdivision and Trivariate B-Spline Wavelets, https://digital.library.unt.edu/ark:/67531/metadc1411654/?q=multiresolution volume rendering, fetched 2026-10-28 (unofficial)
[S5] Level-of-Detail Independent Voxel-Based Surface ..., https://studenttheses.uu.nl/items/a8b8233a-d142-43f1-8f6d-c0b0fe43a767, fetched 2026-10-27 (unofficial)
[S6] Real-Time Super Resolution Contextual Close-up of Clinical Volumetric Data, https://doi.org/10.2312/vissym/eurovis06/347-354, fetched 2026-10-26

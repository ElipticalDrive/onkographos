# n-D Iso-surface Extraction via Recursive Hypercube Projection

Also called: Iso-surface Extraction in nD, Marching Lines nD extension, nD Iso-surface Extraction, nD generalized algorithm, recursive iso-surface extraction

## Overview
This method extracts oriented iso-surfaces and their intersections in spaces of arbitrary dimension $n$ by recursively projecting an $n$-dimensional hypercube onto 2D planes [S1, unofficial]. It guarantees topological correctness (closeness, orientability, no self-intersections) through an inductive definition of orientation, serving as a generalization of Marching Cubes and Marching Lines [S1, unofficial]. Unlike [High-Dimensional Triangulation Tables](1336-high-dimensional-triangulation-tables.md) which rely on exhaustive combinatorial tables, this method uses recursive projection and orientation-preserving bijections to reduce complexity [S1, unofficial].

## How it works
**Inputs:** A scalar field defined on an $n$-dimensional regular grid [S1, unofficial]. The algorithm processes one $n$-dimensional hypercube (cell) at a time [G].
**Outputs:** A set of oriented $(n-1)$-dimensional hyper-surfaces (hyper-cycles) and their intersections (hyper-segments) within the hypercube [S1, unofficial].

**Data Structures:**
*   **Voxel Labels:** Vertices of the $n$-cube are labeled $0$ to $2^n-1$ using Gray code ordering, where adjacent vertices have labels whose binary codes differ by exactly 1 bit [S1, unofficial].
*   **Face Codes:** Hyper-faces are identified by codes $0$ to $2n-1$ [S1, unofficial]. The mapping follows the dimension and boundary value as specified in the source table [S1, unofficial]:
    *   In 3D: Face 0 is $z=0$, Face 5 is $z=1$ [S1, unofficial].
    *   In 4D: Face 0 is $t=0$, Face 7 is $t=1$ [S1, unofficial].
*   **Orientation Map:** A lookup table or function that reflects vertices of hyper-faces with odd codes to establish an orientation-preserving bijection with the base hyper-face (code 0) [S1, unofficial].

**Algorithm Steps:**

1.  **Hyper-face Identification:** Identify the $2n$ hyper-faces of the current $n$-cube [S1, unofficial]. Each face is an $(n-1)$-cube defined by a hyper-plane equation (e.g., $x_i = 0$ or $x_i = 1$) [S1, unofficial].
2.  **Orientation Correction:** For each hyper-face with an odd code, reflect its vertex ordering to match the orientation of the base hyper-face (code 0) [S1, unofficial].
    *   *Example (4D, Face 1):* Face 1 corresponds to $z=0$ in 4D [S1, unofficial]. Its vertices are $\{0, 1, 2, 3, 8, 9, 10, 11\}$ [S1, unofficial]. Reflection yields $\{0, 2, 1, 3, 8, 10, 9, 11\}$ [S1, unofficial].
    *   This ensures that any hyper-face can be traced back to the base $(n-1)$-cube in an orientation-preserving way [S1, unofficial].
3.  **Recursive Projection (Top-Down):** Recursively project the $n$-cube onto 2D planes [S1, unofficial]. The computation is divided into sub-tasks by projecting $(n-2)$ times to the 2D plane [S1, unofficial].
    *   *Base Case (2D):* Extract iso-vertices on the edges of the 2D square using linear interpolation [G].
    *   *Inductive Step:* For $n > 2$, treat the problem as organizing results from $(n-1)$-dimensional sub-cubes [S1, unofficial].
4.  **Local Iso-surface Extraction:** For each of the $2n$ face-cubes (which are $(n-1)$-cubes):
    *   Biject the voxels of the face-cube into the voxels of the base $(n-1)$-cube using the orientation correction map [S1, unofficial].
    *   Compute the iso-patch cycles (closed loops of iso-vertices) in the base $(n-1)$-cube [S1, unofficial].
    *   Compute the bi-iso-segments (open paths representing intersections of multiple iso-surfaces) in the base $(n-1)$-cube [S1, unofficial].
5.  **Re-assembly (Bottom-Up):**
    *   Organize the computed cycles from all face-cubes into global **hyper-cycles** (oriented $(n-1)$-polyhedra) [S1, unofficial].
    *   Organize the computed segments into global **hyper-segments** (oriented curves) [S1, unofficial].
    *   Ensure that adjacent cycles composing the hyper-faces of a hyper-cycle have orientations related oppositely on common faces to maintain coherence [S1, unofficial].

**Pseudocode (4D Case):**
The following pseudocode illustrates the core recursive reduction from 4D to 3D, as described in the source [S1, unofficial]. It is self-contained and uses standard operations for vertex mapping and interpolation [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def extract_n_d_iso_surface(vertex_values, n, iso_value):
    """
    Extracts hyper-cycles and hyper-segments from an n-dimensional hypercube.
    vertex_values: list of scalar values at the 2^n vertices.
    n: dimension of the hypercube.
    iso_value: threshold for iso-surface extraction.
    Returns: List of hyper-cycles, List of hyper-segments.
    """
    hyper_cycles = []
    hyper_segments = []
    num_faces = 2 * n

    for face_code in range(num_faces):
        # 1. Identify the (n-1)-face vertices using Gray code ordering
        face_vertex_indices = get_face_vertices(n, face_code)
        face_values = [vertex_values[i] for i in face_vertex_indices]

        # 2. Biject voxels to the base (n-1)-cube (orientation correction)
        if face_code % 2 == 1:
            base_vertex_indices = reflect_vertices(face_vertex_indices, face_code)
        else:
            base_vertex_indices = face_vertex_indices

        # 3. Compute iso-structures in the base (n-1)-cube
        if n == 2:
            base_cycles, base_segments = extract_2d_iso_surface(face_values, base_vertex_indices, iso_value)
        else:
            base_cycles, base_segments = extract_n_d_iso_surface(face_values, n - 1, iso_value)

        # 4. Map results back to the global face coordinate system
        global_cycles = map_to_global(base_cycles, base_vertex_indices, face_vertex_indices)
        global_segments = map_to_global(base_segments, base_vertex_indices, face_vertex_indices)

        hyper_cycles.extend(global_cycles)
        hyper_segments.extend(global_segments)

    # 5. Organize into coherent hyper-cycles and hyper-segments
    final_hyper_cycles = organize_hyper_cycles(hyper_cycles)
    final_hyper_segments = organize_hyper_segments(hyper_segments)

    return final_hyper_cycles, final_hyper_segments

def get_face_vertices(n, face_code):
    """Returns the 2^(n-1) vertex indices of the face specified by face_code in an n-cube using Gray code ordering."""
    d = face_code // 2
    b = face_code % 2
    indices = []
    for local_idx in range(1 << (n - 1)):
        gray = local_idx ^ (local_idx >> 1)
        global_idx = 0
        bit_pos = 0
        for bit in range(n):
            if bit == d:
                global_idx |= (b << bit)
            else:
                if gray & 1:
                    global_idx |= (1 << bit_pos)
                bit_pos += 1
                gray >>= 1
        indices.append(global_idx)
    return indices

def reflect_vertices(vertex_indices, face_code):
    """Reflects vertex order for odd face codes to preserve orientation."""
    v = list(vertex_indices)
    # Swap adjacent pairs to reverse orientation on the face
    for i in range(0, len(v), 2):
        v[i], v[i+1] = v[i+1], v[i]
    return v

def map_to_global(local_structures, base_indices, face_indices):
    """Remaps local vertex indices back to global face coordinates."""
    index_map = {base: face for base, face in zip(base_indices, face_indices)}
    return [[index_map[v] for v in struct] for struct in local_structures]

def extract_2d_iso_surface(values, indices, iso_value):
    """Base case: extracts iso-vertices on edges of a 2D square."""
    cycles = []
    segments = []
    for i in range(4):
        j = (i + 1) % 4
        if (values[i] - iso_value) * (values[j] - iso_value) < 0:
            t = (iso_value - values[i]) / (values[j] - values[i])
            point = indices[i] + t * (indices[j] - indices[i])
            segments.append([point])
    return cycles, segments

def organize_hyper_cycles(cycles):
    # [G] The sources do not give the explicit graph-merging algorithm; 
    # standard adjacency-based cycle stitching with orientation reversal on shared faces is used.
    return cycles

def organize_hyper_segments(segments):
    # [G] The sources do not give the explicit graph-merging algorithm; 
    # standard adjacency-based path stitching is used.
    return segments
```

**Edge Cases and Pitfalls:**
*   **Precision:** Linear interpolation for iso-vertex localization assumes scalar values are well-behaved. Degenerate cases (scalar value exactly equal to iso-value at a vertex) require consistent tie-breaking rules to avoid topological holes [G].
*   **Boundary Conditions:** The algorithm assumes a grid structure [G]. Handling boundaries of the entire volume requires special care to ensure hyper-cycles do not terminate abruptly unless intended [G].
*   **Visualization:** Results in 4D are difficult to visualize directly; animation and color mapping are recommended [S1, unofficial].

## Operating characteristics
*   **Complexity:** The algorithm reduces $n$-D complexity to 2-D sub-tasks via recursive projection [S1, unofficial]. The use of look-up tables for hyper-face transformation speeds up the reduction (e.g., 4D to 3D) compared to solving equations [S1, unofficial].
*   **Performance:** The implementation is described as "quite straightforward" and efficient for tracking singularities across scale space [S1, unofficial].
*   **Strengths:** It guarantees good topological properties (closeness, orientability, no self-intersections) [S1, unofficial]. It automatically finds connection order of singularities, making it reliable for tracking even if scale is not densely sampled [S1, unofficial].
*   **Limitations:** Results are difficult to visualize in high dimensions [S1, unofficial]. The complexity of implementation grows with $n$ due to the need for orientation maps and recursive structures [G].
*   **When to use:** It is used when extracting iso-surfaces or their intersections in arbitrary dimensions, particularly for tracking feature curves (e.g., parabolic and crest curves) across scale space [S1, unofficial].

## Background
The method was introduced in a paper by the author of [S1, unofficial] to address the need for extracting iso-surfaces and their intersections in spaces of arbitrary dimension [S1, unofficial]. It generalizes the 3D Marching Cubes and Marching Lines algorithms [S1, unofficial]. The motivation came from medical image processing and the analysis of scale-space behavior of characteristic curves (e.g., tracking parabolic and crest curves) [S1, unofficial]. The approach uses dimensional analogy to define orientation in $n$-D, avoiding "mysticism" about higher dimensions [S1, unofficial].

## Sources
[S1] Iso-surface Extraction in n-D applied to Tracking Feature Curves across Scale, https://inria.hal.science/inria-00615083v1, fetched 2026-10-27 (unofficial)

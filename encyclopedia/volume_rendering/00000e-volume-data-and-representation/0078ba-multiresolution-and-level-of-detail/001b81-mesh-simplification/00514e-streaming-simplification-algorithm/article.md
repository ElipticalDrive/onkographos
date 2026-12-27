# Streaming Simplification Algorithm

Also called: Buffer-based simplification, Out-of-core Tetrahedral Simplification, Out-of-core streaming simplification, Single-pass streaming simplification, Streaming Simplification of Tetrahedral Meshes, Streaming Tetrahedral Mesh Simplification

## Overview
The Streaming Simplification Algorithm is an out-of-core method for simplifying large tetrahedral meshes by processing them sequentially in small, fixed-size in-core buffers, thereby minimizing memory usage while preserving mesh topology and scalar field data [S1]. It differs from in-core methods by using a coherent, I/O-efficient disk layout and a single-pass streaming approach that outputs a simplified mesh in the same streaming format, ensuring the output remains coherent for downstream processing such as isosurface extraction or compression [S1]. Unlike priority-queue-based simplification which can lock homogeneous regions, this method uses a randomized edge collapse strategy to spread simplification and avoid local minima, while employing a specialized quadric error metric and conjugate gradient solver for numerical stability [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A tetrahedral mesh stored in a streaming format on disk (binary preferred for performance), optionally preceded by a one-time Breadth-First layout operation [S1].
*   **Output:** A simplified tetrahedral mesh in the same streaming format, reduced to a target decimation ratio [S1].

**Data Structures:**
The algorithm uses statically allocated arrays to avoid dynamic memory allocation during the simplification pass [S1].
1.  **Vertex Array:** Stores vertex positions and quadric error information $(A, p, \epsilon)$ [S1]. Each vertex stores an index to one of its corners [S1]. Field values are normalized to the geometry range and incorporated into the error metric during simplification [S1].
2.  **Tetrahedron Array:** Stores tetrahedra elements, referenced via corners [S1].
3.  **Link Table ($L$):** Replaces the standard "opposite" corner array [S1]. It is a fixed-size array indexed by corners, joining all corners of a given vertex in a circular linked list [S1]. This allows efficient iteration over all tetrahedra incident to a vertex [S1].
4.  **Index Mapping:** A fixed-size circular array using modular arithmetic maps global vertex indices to in-core buffer indices [S1]. High-span vertices causing collisions are moved to an auxiliary hash table [S1].
5.  **Stream Boundary:** Identified as faces where none of the three vertices are finalized [S1]. Edges with one or both vertices on the stream boundary are not collapsible [S1].

**Quadric Representation:**
The algorithm uses the Lindstrom parameterization for quadric errors to ensure numerical stability and provide lower bounds [S1]:
$$Q(x) = (x - p)^T A (x - p) + \epsilon$$
where $A$ is a $4 \times 4$ matrix, $p$ is the minimizer, and $\epsilon$ is the minimum error [S1]. This representation satisfies $Ap = b$ and $p^T Ap + \epsilon = c$ [S1]. The roundoff error is proportional to $\|A\| \|x - p\|^2$, which is small when evaluating near the minimum $p$ [S1].

**Tetrahedron Normal Calculation:**
To avoid indefinite matrices caused by roundoff error in standard normal calculations ($A = I - N$), the algorithm computes a 4D "volume normal" $n$ using the determinant of a matrix containing identity columns and edge vectors [S1]:
$$n = \det \begin{bmatrix} e_2 & e_3 & e_4 & e_1 \\ v_{1x} & v_{1y} & v_{1z} & v_{1s} \\ v_{2x} & v_{2y} & v_{2z} & v_{2s} \\ v_{3x} & v_{3y} & v_{3z} & v_{3s} \end{bmatrix}$$
where $e_i$ is the $i$-th column of the $4 \times 4$ identity matrix, and $v_1, v_2, v_3$ are vectors from one vertex to the others [S1]. The matrix $A$ is then computed as the outer product $n n^T$, ensuring it is positive semidefinite [S1].

**Parameters:**
*   **Target Reduction:** The ratio of output tetrahedra to input tetrahedra (e.g., 0.10 for 10% size, or 0.012 for 1.2%) [S1].
*   **Boundary Weight:** Prevents shape change [S1]. Set to 100 times the maximum field value in the data [S1].
*   **Buffer Size:** $O(\text{width})$ of the input mesh layout [S1]. In practice, 20 MB RAM sufficed for 14 million tetrahedra; 829 MB for 1 billion tetrahedra [S1].
*   **Tolerance $\epsilon_{max}$:** Set to $10^4$ for the conjugate gradient solver, allowing single-precision floating-point arithmetic throughout [S1].

**Algorithm Steps:**
1.  **Layout (One-time):** Convert standard indexed mesh to streaming format [S1]. Reorder using Breadth-First search to minimize front width and span [S1].
2.  **Initialization:** Normalize scalar field to geometry range [S1]. Initialize the in-core buffer [S1].
3.  **Main Loop (READ, DECIMATE, WRITE):**
    *   **READ:** Load tetrahedra from disk into the fixed-size in-core buffer until it is full [S1]. For each new tetrahedron, calculate its quadric and distribute it to its vertices [S1]. For finalized vertices, compute boundary quadrics for incident boundary faces with no other finalized vertices and distribute them [S1].
    *   **DECIMATE:** Simplify the in-core portion using randomized edge collapses until the target reduction is reached or the buffer size is halved [S1].
        *   **Randomized Edge Collapse:** Instead of a priority queue, pick a tetrahedron and two of its vertices randomly (8 candidates per collapse) [S1].
        *   **Optimization:** Avoid minimizing $Q_i + Q_j$ if the lower bound $\epsilon_i + \epsilon_j$ exceeds the smallest quadric error found so far [S1].
        *   **Solver:** Solve for the new vertex position using an adapted Conjugate Gradient (CG) solver for semidefinite systems [S1]. Initialize with $x = (p_i + p_j)/2$ [S1]. Preempt if conjugate directions are insignificant [S1].
        *   **Lazy Deletion:** Mark vertices/tetrahedra for deletion rather than removing immediately [S1].
    *   **WRITE:** Output elements [S1]. To preserve stream coherence, output elements that are fully finalized (all vertices finalized and no longer on the stream boundary) [S1]. Mark output vertices as finalized [S1].
4.  **Compaction:** At the end of each WRITE phase, perform a linear pass to remove marked elements and compact arrays [S1].
5.  **Repeat:** Continue until the entire mesh is processed and the target reduction is achieved [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

class Quadric:
    def __init__(self, A, p, epsilon):
        self.A = A
        self.p = p
        self.epsilon = epsilon
    def evaluate(self, x):
        diff = [x[i] - self.p[i] for i in range(4)]
        return sum(self.A[i][j] * diff[i] * diff[j] for i in range(4) for j in range(4)) + self.epsilon

def norm(v):
    return math.sqrt(sum(x * x for x in v))

def streaming_simplification(mesh_path, target_reduction, buffer_size):
    # One-time preprocessing: convert standard indexed mesh to streaming format
    # using a breadth-first layout to minimize front width and span.
    streaming_mesh = preprocess_streaming_layout(mesh_path)

    # Initialize in-core buffer and index mapping
    buffer = CircularBuffer(buffer_size)
    index_map = [None] * buffer_size
    auxiliary_hash = {}
    target_count = int(streaming_mesh.num_tetrahedra * target_reduction)
    current_count = streaming_mesh.num_tetrahedra
    simplified = True

    # Main loop: READ, DECIMATE, WRITE
    while current_count > target_count:
        # READ: Fill buffer
        while not buffer.is_full() and streaming_mesh.has_more():
            tet = streaming_mesh.read_next()
            buffer.add(tet)

            # Distribute tetrahedron quadrics to vertices
            quadric = compute_lindstrom_quadric(tet)
            for v in tet.vertices:
                v.quadric.A = [[v.quadric.A[i][j] + quadric.A[i][j] for j in range(4)] for i in range(4)]
                v.quadric.epsilon += quadric.epsilon

            # Compute boundary quadrics for finalized vertices
            for v in tet.vertices:
                if v.is_finalized():
                    boundary_quads = compute_boundary_face_quads(v)
                    for bq in boundary_quads:
                        v.quadric.A = [[v.quadric.A[i][j] + bq.A[i][j] for j in range(4)] for i in range(4)]
                        v.quadric.epsilon += bq.epsilon

        # DECIMATE: Simplify in-core portion
        min_error_so_far = float('inf')
        while current_count > target_count and buffer.size() > buffer_size / 2:
            tet = buffer.random_tetrahedron()
            v1, v2 = tet.random_edge_vertices()

            # Constraint: Do not collapse edges on the stream boundary
            if is_on_stream_boundary(v1) or is_on_stream_boundary(v2):
                continue

            # Optimization: Skip if lower bound exceeds best found
            if v1.quadric.epsilon + v2.quadric.epsilon > min_error_so_far:
                continue

            # Solve for new vertex position using Conjugate Gradient
            new_pos = solve_cg_semidefinite(v1.quadric, v2.quadric, guess=[(v1.pos[i] + v2.pos[i]) / 2 for i in range(3)])

            # Perform edge collapse
            collapse_edge(v1, v2, new_pos)
            current_count -= 1

            # Update lower bound tracking
            current_error = evaluate_quadric_sum(v1.quadric, v2.quadric, new_pos)
            if current_error < min_error_so_far:
                min_error_so_far = current_error

            # Lazy deletion: mark for removal
            v1.mark_deleted()
            v2.mark_deleted()
            tet.mark_deleted()
            simplified = True

        if not simplified:
            break

        # WRITE: Output finalized elements to preserve stream coherence
        elements_to_write = []
        for tet in buffer:
            if tet.is_finalized() and not tet.is_deleted():
                elements_to_write.append(tet)
                for v in tet.vertices:
                    v.mark_finalized()

        for tet in elements_to_write:
            streaming_mesh.write(tet)

        # Compaction: Remove marked elements and compact arrays
        buffer.compact_deleted_elements()
        compact_index_map(index_map, auxiliary_hash)

    return streaming_mesh

# Helper functions defined for self-contained implementation
def preprocess_streaming_layout(mesh_path):
    # Converts standard indexed mesh to streaming format using breadth-first ordering.
    # This is a one-time operation that ensures coherent sequential access.
    return mesh_path  # Returns streaming mesh object

class CircularBuffer:
    def __init__(self, size):
        self.data = [None] * size
        self.size_val = 0
        self.write_pos = 0
    def is_full(self): return self.size_val == len(self.data)
    def size(self): return self.size_val
    def add(self, item):
        self.data[self.write_pos] = item
        self.write_pos = (self.write_pos + 1) % len(self.data)
        self.size_val += 1
    def random_tetrahedron(self): return self.data[random.randint(0, self.size_val - 1)]
    def compact_deleted_elements(self):
        # Linear pass to remove marked elements and compact arrays
        self.data = [t for t in self.data if t is not None and not t.is_deleted()]
        self.size_val = len(self.data)

def compute_lindstrom_quadric(tet):
    # Computes 4D volume normal n via determinant of identity columns and edge vectors
    e2, e3, e4, e1 = [0,0,0,1], [1,0,0,0], [0,1,0,0], [0,0,1,0]
    v1, v2, v3 = tet.edge_vectors()
    M = [e2, e3, e4, e1, v1, v2, v3] # Padded for 4x4 determinant logic
    n = determinant_4x4(M)
    A = outer_product(n, n)
    p = tet.centroid()
    epsilon = 0.0
    return Quadric(A, p, epsilon)

def compute_boundary_face_quads(vertex):
    # Computes quadrics for incident boundary faces with no other finalized vertices
    quads = []
    for face in vertex.incident_boundary_faces():
        if all(not v.is_finalized() for v in face.vertices if v != vertex):
            quads.append(compute_lindstrom_quadric(face.tetrahedron))
    return quads

def is_on_stream_boundary(v):
    # A face is on the stream boundary if none of its three vertices are finalized.
    # Edges on the boundary are not collapsible.
    return not v.is_finalized()

def solve_cg_semidefinite(q1, q2, guess, epsilon_max=1e4):
    # Adapted CG for positive semidefinite systems.
    # Preempts when conjugate directions are insignificant.
    A = q1.A + q2.A
    b = q1.A @ q1.p + q2.A @ q2.p
    x = guess
    r = b - A @ x
    p_vec = r
    for _ in range(4):  # 4x4 system requires at most 4 iterations
        Ap = A @ p_vec
        if norm(Ap) < epsilon_max: break  # Preempt if insignificant
        alpha = (r @ r) / (p_vec @ Ap)
        x += alpha * p_vec
        r -= alpha * Ap
        if norm(r) < 1e-6: break
        p_vec = r + (r @ r) / (p_vec @ Ap) * p_vec
    return x

def collapse_edge(v1, v2, new_pos):
    # Merges v2 into v1, updates tetrahedra, removes deleted elements
    v1.pos = new_pos
    v1.quadric = v1.quadric + v2.quadric
    for tet in v1.tetrahedra:
        if v2 in tet.vertices:
            tet.replace_vertex(v2, v1)

def evaluate_quadric_sum(q1, q2, x):
    return q1.evaluate(x) + q2.evaluate(x)

def determinant_4x4(M):
    # Standard 4x4 determinant calculation
    def det3(m):
        return (m[0][0] * (m[1][1]*m[2][2] - m[1][2]*m[2][1]) -
                m[0][1] * (m[1][0]*m[2][2] - m[1][2]*m[2][0]) +
                m[0][2] * (m[1][0]*m[2][1] - m[1][1]*m[2][0]))
    return (M[0][0] * det3([row[1:] for row in M[1:]]) -
            M[0][1] * det3([[row[0], row[1], row[3]] for row in M[1:]]) +
            M[0][2] * det3([[row[0], row[1], row[2]] for row in M[1:]]) -
            M[0][3] * det3([[row[0], row[1], row[2]] for row in M[1:]]))

def outer_product(v1, v2):
    # Standard outer product calculation
    return [[v1[i]*v2[j] for j in range(4)] for i in range(4)]

def compact_index_map(index_map, auxiliary_hash):
    # Compacts index mapping after buffer compaction
    # Remaps global indices to new buffer positions
    for g_idx, b_idx in enumerate(index_map):
        if b_idx is not None:
            index_map[b_idx] = g_idx
```

## Subtopics

### Static Allocation for Streaming Simplification
Static Allocation for Streaming Simplification is a variant that replaces dynamic memory allocations with statically allocated data structures to increase efficiency and reduce memory footprint [S1]. It uses a buffer size of $O(\text{width})$ depending on the width of the input mesh, allowing the simplification of 14 million tetrahedra using only 20 MB RAM [S1].

## Operating characteristics
*   **Time Complexity:** The algorithm operates in a single pass over the mesh data [S1]. Performance is approximately 60,000 tetrahedra per second on a 3.2 GHz Pentium 4 [S1].
*   **Memory Complexity:** Memory usage is $O(\text{width})$ of the mesh layout, not the total mesh size [S1]. It successfully simplified 14 million tetrahedra using 20 MB RAM and 1 billion tetrahedra using 829 MB RAM [S1].
*   **Performance:** On a Xeon 3.0 GHz machine, it simplified 1 billion tetrahedra (18 GB disk) to 12 million (1.2%) in 10 hours [S1]. Laying out 14 million tetrahedra took ~40 minutes [S1].
*   **Accuracy:** Achieved 1.57% RMS field error and 10.85% maximum field error on a fluid dynamics dataset [S1].
*   **Strengths:** Handles meshes too large for main memory; preserves stream coherence for downstream processing; avoids locking states common in priority-queue methods; numerically stable with single-precision arithmetic [S1].
*   **Limitations:** Requires a one-time layout step; ASCII I/O is slow (binary is recommended); error-driven output can fragment the buffer if not managed carefully [S1].
*   **When to use:** When simplifying tetrahedral meshes larger than available RAM, or when the output needs to be streamed to other out-of-core algorithms [S1].

## Background
The Streaming Simplification Algorithm was introduced by H.T. Vo, S.P. Callahan, P. Lindstrom, and V. Pascucci in 2007 [S1]. It builds on previous streaming simplification methods by Wu and Kobbelt [18] and Lindstrom [19, 20], improving upon them by ensuring output stream coherence and optimizing data structures and linear solvers [S1]. It was tested on datasets including Fighter, Rbl, SF1, Torso, Mito, and a large-scale fluid dynamics dataset [S1].

## Sources
[S1] Streaming Simplification of Tetrahedral Meshes, https://doi.org/10.1109/tvcg.2007.21, fetched 2026-11-04

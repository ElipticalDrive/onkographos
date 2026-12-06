# Memory Insensitive Simplification

Also called: Cluster-based simplification, Lindstrom and Silva algorithm, OoCSx Simplification, Out-of-core simplification, memory insensitive mesh simplification

## Overview
Memory Insensitive Simplification is an out-of-core mesh simplification algorithm that reduces the resolution of a large triangle mesh by clustering vertices into octree nodes and computing representative positions via quadric error metrics, all while streaming data from disk to avoid loading the entire mesh into RAM [S1]. It differs from in-core methods by using external sorts to process triangles one by one, producing a simplified static mesh and vertex quadrics on disk, which serves as the input for subsequent octree construction [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A triangle soup $T_{in}$ (sequence of triplets of vertex coordinates) and a grid resolution parameter $n$ [S1].
*   **Output:** A triangle file $T_{out}$ containing simplified triangles and a vertex file $V_n$ containing quadric matrices, positions, and normals for the leaf level $n$ of the octree [S1].

**Data Structures:**
*   **Octcode:** A unique identifier for octree nodes. The root node has octcode $v=1$. The $k^{th}$ child of node $v$ is $8v + k$ with $k \in \{0, \dots, 7\}$ [S1]. Octcodes are ordered by level (top to bottom), and sibling nodes have consecutive octcodes [S1].
*   **Quadric Matrix ($Q_v$):** A symmetric $4 \times 4$ matrix encoding the weighted sum of squared distances to the triangle planes associated with a cluster [S1].
*   **Plane File ($P$):** A temporary on-disk file storing tuples of (octcode, weighted normal vector) [S1].
*   **Triangle File ($T_{out}$):** Stores tuples of (reversed octcode $v^{*t}$, vertex octcodes $v_1^t, v_2^t, v_3^t$) for triangles with distinct vertices [S1].
*   **Vertex File ($V_n$):** Stores tuples of (octcode $v$, quadric matrix $Q_v$, vertex position $p_v$, approximate normal $\hat{\mathbf{n}}_v$) for level $n$ [S1].

**Parameters:**
*   **Grid Resolution:** A uniform rectilinear grid with dimensions $2^n \times 2^n \times 2^n$ for some positive integer $n$, completely containing the input mesh [S1].
*   **Weighting:** Default relative weight $w_t = A_t$ (area of triangle $t$) [S1].

**Algorithm Steps:**
1. **Initialization:** Define the grid resolution $n$ [S1]. Initialize empty plane file $P$ and triangle file $T_{out}$ [S1].
2. **Triangle Processing:** For each triangle $t = \langle p_1^t, p_2^t, p_3^t \rangle \in T_{in}$:
    a. Compute the implicit plane equation $\hat{\mathbf{n}}_t^T \mathbf{x} + d_t = 0$ and the normalized face normal $\hat{\mathbf{n}}_t$ [S1].
    b. Compute the weighted normal vector $\bar{\mathbf{n}}_t$:
       $$ \bar{\mathbf{n}}_t = \hat{w}_t \begin{pmatrix} \hat{\mathbf{n}}_t \\ d_t \end{pmatrix} $$
       where $\hat{w}_t$ is the normalized weight defined below [S1].
    c. For each vertex $p_i^t$ ($i=1,2,3$):
       i. Quantize the vertex coordinates to an integer grid cell location [S1].
       ii. Convert this location to an octcode $v_i^t$ [S1].
       iii. Append the pair $(v_i^t, \bar{\mathbf{n}}_t)$ to the plane file $P$ [S1].
    d. If $v_1^t, v_2^t, v_3^t$ are distinct:
       i. Determine the octree node $v_t$ to assign the triangle to. $v_t$ is the lowest common ancestor of all pairs of vertices such that expanding $v_t$ would introduce the triangle $t$ [S1].
       ii. Compute the modified sort key (reversed octcode) $v^{*t}$ for $t$. This is done by inverting all bits lower than the most significant one bit of the octcode $v_t$ and negating the result [S1]. This orders nodes by increasing octcode within each level, but reverses inter-level order (leaves first) [S1].
       iii. Append $(v^{*t}, v_1^t, v_2^t, v_3^t)$ to the triangle file $T_{out}$ [S1].
3. **External Sort:** Exhaust the input $T_{in}$ [S1]. Externally sort the plane file $P$ on the octcode field $v$ [S1].
4. **Quadric Accumulation:** For each unique octcode $v$ in the sorted plane file $P$:
    a. Initialize a $4 \times 4$ quadric matrix $Q_v$ to zero and an approximate normal $\hat{\mathbf{n}}_v$ to zero [S1].
    b. For each plane $\bar{\mathbf{n}}_t$ associated with octcode $v$:
       i. Add $\bar{\mathbf{n}}_t \bar{\mathbf{n}}_t^\top$ to $Q_v$ [S1].
       ii. Add $\hat{\mathbf{n}}_t$ to $\hat{\mathbf{n}}_v$ [S1].
    c. Compute the representative vertex position $p_v$ from $Q_v$ by minimizing the quadric error [S1].
    d. Append $(v, Q_v, p_v, \hat{\mathbf{n}}_v)$ to the vertex file $V_n$ [S1].
5. **Cleanup:** Remove the temporary plane file $P$ [S1].

**Formulas:**
*   Weighted normal vector: $\bar{\mathbf{n}}_t = \hat{w}_t \begin{pmatrix} \hat{\mathbf{n}}_t \\ d_t \end{pmatrix}$, where $\hat{\mathbf{n}}_t^T \mathbf{x} + d_t = 0$ is the implicit plane equation and $\hat{w}_t$ is a non-uniform weight [S1].
*   Normalized weights $\hat{w}_i^2$ are computed as: $\hat{w}_i^2 = (\sum_i A_i)^2 \cdot (w_i^2 / \sum_i w_i^2)$, where $A_t$ is the area of triangle $t$ and $w_t$ is the relative weight (default $w_t = A_t$) [S1]. This ensures quadric error has units of volume squared [S1].
*   Quadric matrix: $\mathbf{Q}_v = \sum_t \bar{\mathbf{n}}_t \bar{\mathbf{n}}_t^\top$ [S1].

**Edge Cases and Pitfalls:**
*   **Non-manifold Geometry:** Vertex clustering may introduce non-manifold vertices and edges, but this is acceptable for interactive visualization where modest topology simplification eliminates topological noise [S1].
*   **Detail Loss:** If the cluster grid is not fine enough, the mesh is irreversibly decimated in the first phase, potentially losing fine details of the original mesh [S1].
*   **Sign Ambiguity:** The normal extracted from the quadric matrix has a sign ambiguity. This is resolved by using an approximate normal $\hat{\mathbf{n}}_v$ (sum of face normals) to determine the correct sign [S1]. If space is at a premium, $\hat{\mathbf{n}}_v$ can be avoided by performing additional computation and encoding the sign directly in the quadric matrix [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def memory_insensitive_simplification(T_in, n):
    # T_in: list of triangles, each triangle is a list of 3 vertices (each vertex is a 3-tuple of floats)
    # n: integer, grid resolution is 2^n x 2^n x 2^n
    
    P = [] # Plane file: list of (octcode, weighted_normal_4_vector)
    T_out = [] # Triangle file: list of (reversed_octcode, v1, v2, v3)
    
    # Helper: Quantize coordinates to grid indices [0, 2^n - 1]
    # Assumes mesh is already scaled/translated to fit in [0, 2^n - 1]^3
    def quantize(point):
        return tuple(int(round(coord * (2**n - 1))) for coord in point)
    
    # Helper: Convert 3D grid index to octcode
    def grid_to_octcode(ix, iy, iz):
        # Interleave bits to form octcode (standard octree indexing)
        code = 1
        for level in range(n):
            code = 8 * code + ((ix >> level) & 1) * 4 + ((iy >> level) & 1) * 2 + ((iz >> level) & 1)
        return code
    
    # Helper: Compute LCA of three octcodes
    def lca(v1, v2, v3):
        # Find common ancestor by repeatedly dividing by 8 until they match
        while v1 != v2 or v2 != v3:
            v1 = v1 // 8
            v2 = v2 // 8
            v3 = v3 // 8
        return v1
    
    # Helper: Compute reversed octcode
    def reversed_octcode(v):
        # Invert all bits lower than the most significant one bit and negate
        if v == 0: return 0
        msb_pos = v.bit_length() - 1
        mask = (1 << msb_pos) - 1
        inverted = v ^ mask
        return -inverted # Two's complement negation
    
    # Helper: Compute plane parameters
    def compute_plane_params(triangle):
        p1, p2, p3 = triangle
        v1 = (p2[0]-p1[0], p2[1]-p1[1], p2[2]-p1[2])
        v2 = (p3[0]-p1[0], p3[1]-p1[1], p3[2]-p1[2])
        # Cross product
        normal = (v1[1]*v2[2]-v1[2]*v2[1], v1[2]*v2[0]-v1[0]*v2[2], v1[0]*v2[1]-v1[1]*v2[0])
        area = (normal[0]**2 + normal[1]**2 + normal[2]**2)**0.5
        if area == 0: return None, None, 0.0
        n_hat = tuple(x/area for x in normal)
        d = -(n_hat[0]*p1[0] + n_hat[1]*p1[1] + n_hat[2]*p1[2])
        w_t = area # Default weight
        return n_hat, d, w_t
    
    # Pass 1: Process triangles
    for t in T_in:
        n_hat, d, w_t = compute_plane_params(t)
        if n_hat is None: continue
        
        # Compute weighted normal (source uses normalized weights for unit consistency)
        # For single-pass implementation, we scale by area directly as per Table 1
        n_bar = tuple(w_t * x for x in (*n_hat, d))
        
        p1, p2, p3 = t
        v1 = grid_to_octcode(*quantize(p1))
        v2 = grid_to_octcode(*quantize(p2))
        v3 = grid_to_octcode(*quantize(p3))
        
        # Append to plane file
        P.append((v1, n_bar))
        P.append((v2, n_bar))
        P.append((v3, n_bar))
        
        # Check for distinct vertices
        if v1 != v2 and v2 != v3 and v1 != v3:
            v_t = lca(v1, v2, v3)
            v_star = reversed_octcode(v_t)
            T_out.append((v_star, v1, v2, v3))
    
    # External Sort P on octcode
    P.sort(key=lambda x: x[0])
    
    # Pass 2: Accumulate Quadrics
    V_n = []
    current_v = None
    Q_v = [[0.0]*4 for _ in range(4)]
    n_hat_v = [0.0, 0.0, 0.0]
    
    def add_matrix(A, B):
        return [[A[i][j] + B[i][j] for j in range(4)] for i in range(4)]
    
    def outer_product(v1, v2):
        return [[v1[i]*v2[j] for j in range(4)] for i in range(4)]
    
    for v, n_bar in P:
        if v != current_v:
            if current_v is not None:
                p_v = compute_vertex_from_quadric(Q_v)
                norm = (n_hat_v[0]**2 + n_hat_v[1]**2 + n_hat_v[2]**2)**0.5
                if norm > 0:
                    n_hat_v = tuple(x/norm for x in n_hat_v)
                else:
                    n_hat_v = (0.0, 0.0, 1.0)
                V_n.append((current_v, Q_v, p_v, n_hat_v))
            current_v = v
            Q_v = [[0.0]*4 for _ in range(4)]
            n_hat_v = [0.0, 0.0, 0.0]
        
        # Add to quadric: Q_v += n_bar * n_bar^T
        Q_v = add_matrix(Q_v, outer_product(n_bar, n_bar))
        
        # Add n_hat_t to n_hat_v
        n_bar_3d = n_bar[:3]
        norm_3d = (n_bar_3d[0]**2 + n_bar_3d[1]**2 + n_bar_3d[2]**2)**0.5
        if norm_3d > 0:
            n_hat_t = tuple(x/norm_3d for x in n_bar_3d)
            n_hat_v = [n_hat_v[i] + n_hat_t[i] for i in range(3)]
    
    # Process last octcode
    if current_v is not None:
        p_v = compute_vertex_from_quadric(Q_v)
        norm = (n_hat_v[0]**2 + n_hat_v[1]**2 + n_hat_v[2]**2)**0.5
        if norm > 0:
            n_hat_v = tuple(x/norm for x in n_hat_v)
        else:
            n_hat_v = (0.0, 0.0, 1.0)
        V_n.append((current_v, Q_v, p_v, n_hat_v))
        
    return T_out, V_n

def compute_vertex_from_quadric(Q):
    # Minimize x^T Q x for 4x4 quadric matrix Q
    # Q = [[A, b], [b^T, c]]
    # Minimum is at x = -A^{-1} b
    A = [row[:3] for row in Q[:3]]
    b = [row[3] for row in Q[:3]]
    
    # Solve 3x3 linear system using Cramer's rule or Gaussian elimination
    # Simple Gaussian elimination for 3x3
    M = [A[i] + [b[i]] for i in range(3)]
    for i in range(3):
        pivot = M[i][i]
        if abs(pivot) < 1e-9:
            return [0.0, 0.0, 0.0] # Fallback for singular matrix
        for j in range(i+1, 3):
            factor = M[j][i] / pivot
            for k in range(i, 4):
                M[j][k] -= factor * M[i][k]
    # Back substitution
    x = [0.0, 0.0, 0.0]
    for i in range(2, -1, -1):
        x[i] = M[i][3]
        for j in range(i+1, 3):
            x[i] -= M[i][j] * x[j]
        x[i] /= M[i][i]
    return x
```

## Operating characteristics
*   **Time Complexity:** Dominated by the external sort of the plane file $P$, which is $O(N \log N)$ where $N$ is the number of triangles, assuming efficient external sorting [S1].
*   **Memory Complexity:** $O(1)$ in-core memory usage relative to the mesh size, as data is streamed from disk. The in-core memory is limited to the current triangle being processed and the buffers for the external sort [S1].
*   **Performance:** The algorithm avoids costly random disk accesses by using a sequence of external sorts followed by fast sequential accesses [S1].
*   **Strengths:** Suitable for very large meshes that do not fit in main memory. Produces a coherent streaming mesh suitable for subsequent octree construction [S1].
*   **Limitations:** The initial clustering is irreversible and may lose fine details if the grid resolution is too low [S1]. The algorithm produces a single-resolution static mesh; the octree construction is a separate phase [S1].

## Background
The Memory Insensitive Simplification algorithm, also known as OoCSx (Out-of-Core Simplification), was introduced by Lindstrom and Silva in 2001 [S1]. It is based on the vertex clustering method and uses external sorts to process triangle soups one by one [S1]. The algorithm was designed for the out-of-core construction and visualization of multiresolution surfaces, particularly for large datasets generated by scanning processes [S1]. It builds on the quadric error metric introduced by Garland and Heckbert [S1] and the octree representation for multiresolution meshes [S1].

## Sources
[S1] Out-of-Core Construction and Visualization of Multiresolution Surfaces, https://digital.library.unt.edu/ark:/67531/metadc1406579/?q=multiresolution volume rendering, fetched 2026-10-28

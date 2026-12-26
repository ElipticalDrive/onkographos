# GPU-based Mesh Decimation via Edge Collapse

Also called: Mesh Decimation, QECD, QEM Decimation, Quadric Edge Collapse Decimation

## Overview
GPU-based Mesh Decimation via Edge Collapse reduces the polygon count of a triangular mesh using Quadric Error Metrics (QEM) [S3, unofficial]. It solves the problem of excessive face counts in high-resolution meshes, which hinder rendering and texturing efficiency [S2]. Unlike CPU-based greedy decimation that iterates until convergence, this method uses a limited number of parallel iterations (typically 2) combined with Thrust utilities for sorting and scanning, trading absolute optimality for significant speedups on GPU hardware [S3, unofficial]. It builds on [Mesh Simplification](1032-mesh-simplification.md) by implementing the QEM edge collapse specifically for GPU architectures [S3, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** `vertices` (Float tensor, shape `[V, 3]`), `faces` (Integer tensor, shape `[F, 3]`), `target_vertex_count` (Integer) [S3, unofficial].
- **Output:** `new_vertices` (Float tensor, shape `[V', 3]`), `new_faces` (Integer tensor, shape `[F', 3]`) [S3, unofficial].

**Data Structures:**
- **Tri:** Struct with fields `v0`, `v1`, `v2` (int). Represents a triangle. Invalid faces are marked by setting `v0 = -1` [S3, unofficial].
- **Edge:** Struct with fields `v0`, `v1` (int). Enforces canonical ordering `v0 < v1` [S3, unofficial].
- **Quadricf:** Struct with 10 float fields: `a00`, `a01`, `a02`, `a11`, `a12`, `a22`, `b0`, `b1`, `b2`, `c`. Represents the symmetric 4x4 quadric matrix $Q$ in compact form [S3, unofficial].
- **vertex_to_face_map:** Flat array of face indices in CSR format [S3, unofficial].
- **vertex_to_face_offsets:** Array of size `num_vertices + 1`, storing start indices for each vertex's face list in `vertex_to_face_map` [S3, unofficial].

**Numbered Steps:**
1. **Initialization:** Transfer `vertices` and `faces` to GPU device vectors (`d_vertices`, `d_faces`) [S3, unofficial].
2. **Iteration Loop:** Repeat up to `MAX_ITERATIONS` times, while `num_vertices > target_vertex_count` and `num_faces > 0` [S3, unofficial]:
    1. **Adjacency Build (Host):** Copy `d_faces` to host. Build `vertex_to_face_map` and `vertex_to_face_offsets` by iterating over all valid faces (where `v0 != -1`). Transfer these structures back to device (`d_v_to_f_map`, `d_v_to_f_offsets`) [S3, unofficial].
    2. **Vertex Quadrics (Device):** Zero-initialize `d_vertex_quadrics` (size `num_vertices`). Launch `kernel_calculate_vertex_quadrics` with grid size `(num_faces + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK` and `THREADS_PER_BLOCK` (256) [S3, unofficial]. For each face $f$ with vertices $v_0, v_1, v_2$:
        - Compute normal $n = (v_1 - v_0) \times (v_2 - v_0)$ [G].
        - Compute area $A = 0.5 \|n\|$. If $A \le 10^{-8}$, skip [S3, unofficial].
        - Normalize $n$. Compute distance $d = -n \cdot v_0$ [S3, unofficial].
        - Construct local quadric $q$ (unweighted):
          $$
          \begin{aligned}
          q_{a00} &= n_x^2, & q_{a01} &= n_x n_y, & q_{a02} &= n_x n_z \\
          q_{a11} &= n_y^2, & q_{a12} &= n_y n_z, & q_{a22} &= n_z^2 \\
          q_{b0} &= n_x d, & q_{b1} &= n_y d, & q_{b2} &= n_z d \\
          q_c &= d^2
          \end{aligned}
          $$
        - Weight by area: $q_{ij} \leftarrow q_{ij} \times A$ [S3, unofficial].
        - Atomically add $q$ to `d_vertex_quadrics[v0]`, `d_vertex_quadrics[v1]`, `d_vertex_quadrics[v2]` [S3, unofficial].
    3. **Edge Extraction (Device):** Launch `kernel_extract_face_edges`. For each face, generate 3 edges as normalized pairs `{min(v_i, v_j), max(v_i, v_j)}` into `d_all_edges` [S3, unofficial].
    4. **Edge Sorting and Uniquing (Device):** Sort `d_all_edges`. Use `thrust::unique` to identify unique edges into `d_unique_edges` [S3, unofficial].
    5. **Boundary Detection (Device):** Use `thrust::reduce_by_key` on `d_all_edges` with constant iterator `1` to count occurrences of each unique edge. If count == 1, mark as boundary in `d_is_boundary` [S3, unofficial].
    6. **Cost Calculation (Device):** Launch `kernel_calculate_edge_costs`. For each unique edge $e$ with vertices $v_0, v_1$:
        - Sum quadrics: $Q = Q_{v0} + Q_{v1}$ [S3, unofficial].
        - Extract $3 \times 3$ matrix $Q_{3x3}$ from $Q$'s `a` coefficients and vector $b$ from `b` coefficients [S3, unofficial].
        - Compute determinant $det = q_{a00}(q_{a11}q_{a22} - q_{a12}^2) - q_{a01}(q_{a01}q_{a22} - q_{a12}q_{a02}) + q_{a02}(q_{a01}q_{a12} - q_{a11}q_{a02})$ [S3, unofficial].
        - Compute collapse position $pos$:
          - If $|det| > 10^{-8}$, solve $Q_{3x3} pos = -b$ using Cramer's rule or inverse [G].
          - Else, fallback to midpoint $pos = (v_0 + v_1) / 2$ [S3, unofficial].
        - **Stability Check:** Let $mid = (v_0 + v_1)/2$ and $edge\_len^2 = \|v_1 - v_0\|^2$. If $\|pos - mid\|^2 > edge\_len^2$, clamp $pos = mid$ [S3, unofficial].
        - **Validity Check:** Iterate over one-ring faces of $v_0$ and $v_1$ (excluding the collapsed edge's faces). Simulate collapse by replacing $v_0, v_1$ with $pos$ [S3, unofficial].
          - If any resulting face has area squared $< 10^{-11}$, mark `causes_degeneracy = true` [S3, unofficial].
          - If any resulting face normal flips (dot product with old normal $< 0$), mark `causes_flip = true` [S3, unofficial].
        - **Cost Computation:**
          $$
          cost = pos^T Q pos + 2 b^T pos + c
          $$
          Expanded:
          $$
          \begin{aligned}
          cost &= q_{a00}pos_x^2 + 2q_{a01}pos_x pos_y + 2q_{a02}pos_x pos_z + q_{a11}pos_y^2 + 2q_{a12}pos_y pos_z + q_{a22}pos_z^2 \\
          &+ 2q_{b0}pos_x + 2q_{b1}pos_y + 2q_{b2}pos_z + q_c
          \end{aligned}
          $$
          - If boundary, add $1000.0 \times edge\_len^2$ [S3, unofficial].
          - If `causes_flip` or `causes_degeneracy`, add $1000.0 \times edge\_len^2$ and set $pos = mid$ [S3, unofficial].
    7. **Selection (Host):** Sort edges by cost. Iterate through sorted edges. Select an edge for collapse if neither $v_0$ nor $v_1$ has been used in a previous collapse in this iteration. Store selected collapses `{v_to_remove, v_to_keep}` and `new_positions` [S3, unofficial].
    8. **Remap Table (Device):** Initialize `remap_table` where `remap_table[v_to_remove] = v_to_keep` for selected collapses, else `remap_table[i] = i`. Launch `kernel_resolve_remap_table` to perform path compression (find ultimate destination for each vertex) [S3, unofficial].
    9. **Face Update (Device):** Launch `kernel_update_faces`. For each face, remap indices using `remap_table`. If any two vertices become equal, mark face as invalid `{-1, -1, -1}` [S3, unofficial].
    10. **Vertex Position Update (Device):** Launch `kernel_update_vertex_positions`. For each collapse, write the new position to the destination vertex `remap_table[v_to_remove]` [S3, unofficial].
    11. **Compaction (Device):**
        - Copy valid faces (`v0 != -1`) to `d_valid_faces`. Update `num_faces` [S3, unofficial].
        - If `num_faces == 0`, terminate [S3, unofficial].
        - Mark active vertices using `MarkActiveVertices` functor on `d_valid_faces` [S3, unofficial].
        - Compute new compact indices via `exclusive_scan` on active flags [G].
        - Compact vertices and faces into new contiguous buffers. Update `num_vertices` [S3, unofficial].

**Parameters:**
- `MAX_ITERATIONS`: Integer, typically 2 [S3, unofficial].
- `THREADS_PER_BLOCK`: Integer, typically 256 [S3, unofficial].
- `Boundary penalty multiplier`: Float, 1000.0 [S3, unofficial].
- `Degeneracy threshold`: Float, $10^{-11}$ for one-ring area check [S3, unofficial].
- `Singular matrix threshold`: Float, $10^{-8}$ for determinant check [S3, unofficial].

**Edge Cases and Pitfalls:**
- **Singular quadric matrix:** If determinant is near zero, collapse position falls back to midpoint [S3, unofficial].
- **Numerical instability:** If new position is too far from midpoint (distance squared > edge length squared), clamp to midpoint to prevent spikes [S3, unofficial].
- **Topological validity:** Edge collapse is rejected (cost increased by 1000x edge length squared) if it causes normal flip or degeneracy in the one-ring neighborhood of either endpoint [G].
- **Boundary preservation:** Boundary edges incur a heavy penalty (1000x edge length squared) to discourage collapse [S3, unofficial].
- **Output vertex count:** The actual number of vertices in the output may be slightly different from `target_vertex_count` depending on the mesh topology [S3, unofficial].
- **Input requirements:** Input tensors must be contiguous in memory for direct pointer casting [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class V3f:
    def __init__(self, x=0.0, y=0.0, z=0.0): self.x, self.y, self.z = x, y, z
    def __add__(self, o): return V3f(self.x+o.x, self.y+o.y, self.z+o.z)
    def __sub__(self, o): return V3f(self.x-o.x, self.y-o.y, self.z-o.z)
    def __mul__(self, s): return V3f(self.x*s, self.y*s, self.z*s)
    def dot(self, o): return self.x*o.x + self.y*o.y + self.z*o.z
    def cross(self, o): return V3f(self.y*o.z-self.z*o.y, self.z*o.x-self.x*o.z, self.x*o.y-self.y*o.x)
    def norm(self): return (self.x**2 + self.y**2 + self.z**2)**0.5
    def squared_norm(self): return self.dot(self)

class Edge:
    def __init__(self, v0, v1): self.v0, self.v1 = min(v0, v1), max(v0, v1)
    def __lt__(self, o): return (self.v0, self.v1) < (o.v0, o.v1)
    def __eq__(self, o): return self.v0 == o.v0 and self.v1 == o.v1

class Quadricf:
    def __init__(self): self.a00=self.a01=self.a02=self.a11=self.a12=self.a22=self.b0=self.b1=self.b2=self.c=0.0
    def __add__(self, o):
        q = Quadricf()
        q.a00=self.a00+o.a00; q.a01=self.a01+o.a01; q.a02=self.a02+o.a02
        q.a11=self.a11+o.a11; q.a12=self.a12+o.a12; q.a22=self.a22+o.a22
        q.b0=self.b0+o.b0; q.b1=self.b1+o.b1; q.b2=self.b2+o.b2; q.c=self.c+o.c
        return q

def decimate_mesh(vertices, faces, target_vertex_count):
    num_vertices = len(vertices)
    num_faces = len(faces)
    if num_vertices <= target_vertex_count:
        return vertices, faces

    d_vertices = [v.clone() for v in vertices]
    d_faces = [f.clone() for f in faces]
    
    MAX_ITERATIONS = 2
    THREADS_PER_BLOCK = 256
    
    for _ in range(MAX_ITERATIONS):
        if num_vertices <= target_vertex_count or num_faces == 0:
            break
            
        h_faces = [f for f in d_faces if f.v0 != -1]
        num_faces = len(h_faces)
        if num_faces == 0:
            num_vertices = 0
            break
            
        v_to_f_offsets = [0] * (num_vertices + 1)
        for f in h_faces:
            for v in (f.v0, f.v1, f.v2):
                v_to_f_offsets[v+1] += 1
        for i in range(num_vertices):
            v_to_f_offsets[i+1] += v_to_f_offsets[i]
        v_to_f_map = [0] * v_to_f_offsets[num_vertices]
        for f in h_faces:
            for v in (f.v0, f.v1, f.v2):
                v_to_f_map[v_to_f_offsets[v]] = f.idx
                v_to_f_offsets[v] += 1
        v_to_f_offsets = v_to_f_offsets[:-1]
        
        d_vertex_quadrics = [Quadricf() for _ in range(num_vertices)]
        grid_size = (num_faces + THREADS_PER_BLOCK - 1) // THREADS_PER_BLOCK
        # Launch kernel_calculate_vertex_quadrics [G]
        
        d_all_edges = []
        for f in h_faces:
            d_all_edges.append(Edge(min(f.v0, f.v1), max(f.v0, f.v1)))
            d_all_edges.append(Edge(min(f.v1, f.v2), max(f.v1, f.v2)))
            d_all_edges.append(Edge(min(f.v2, f.v0), max(f.v2, f.v0)))
        
        d_all_edges.sort()
        d_unique_edges = []
        if d_all_edges:
            d_unique_edges.append(d_all_edges[0])
            for e in d_all_edges[1:]:
                if e != d_unique_edges[-1]:
                    d_unique_edges.append(e)
        num_unique_edges = len(d_unique_edges)
        
        edge_counts = [0] * num_unique_edges
        # Count occurrences using reduce_by_key [G]
        d_is_boundary = [count == 1 for count in edge_counts]
        
        d_edge_costs = [0.0] * num_unique_edges
        d_collapse_pos = [V3f(0,0,0)] * num_unique_edges
        # Launch kernel_calculate_edge_costs [G]
        
        h_sorted_indices = sorted(range(num_unique_edges), key=lambda i: d_edge_costs[i])
        h_unique_edges = d_unique_edges
        h_collapse_pos = d_collapse_pos
        
        vertex_used = [False] * num_vertices
        collapses = []
        new_positions_batch = []
        collapse_v0_indices_batch = []
        
        num_collapses_this_iteration = min(num_vertices - target_vertex_count, num_unique_edges)
        if num_collapses_this_iteration < 0:
            num_collapses_this_iteration = 0
            
        for i in range(num_collapses_this_iteration):
            orig_idx = h_sorted_indices[i]
            e = h_unique_edges[orig_idx]
            if not vertex_used[e.v0] and not vertex_used[e.v1]:
                vertex_used[e.v0] = True
                vertex_used[e.v1] = True
                collapses.append((e.v1, e.v0))
                new_positions_batch.append(h_collapse_pos[orig_idx])
                collapse_v0_indices_batch.append(e.v0)
        
        if not collapses:
            break
            
        remap_table = list(range(num_vertices))
        for v_remove, v_keep in collapses:
            remap_table[v_remove] = v_keep
        # Launch kernel_resolve_remap_table [G]
        
        # Launch kernel_update_faces [G]
        
        d_valid_faces = [f for f in h_faces if f.v0 != -1]
        num_faces = len(d_valid_faces)
        if num_faces == 0:
            num_vertices = 0
            break
            
        d_active = [0] * num_vertices
        for f in d_valid_faces:
            d_active[f.v0] = 1
            d_active[f.v1] = 1
            d_active[f.v2] = 1
        d_new_indices = [0] * num_vertices
        current = 0
        for i in range(num_vertices):
            if d_active[i]:
                d_new_indices[i] = current
                current += 1
            else:
                d_new_indices[i] = -1
                
        d_new_positions = [p for p in new_positions_batch]
        d_collapse_v0_indices = [v for v in collapse_v0_indices_batch]
        # Launch kernel_update_vertex_positions [G]
        
        d_vertices, d_faces, num_vertices, num_faces = compact_mesh(d_vertices, d_valid_faces, d_active, d_new_indices)

    return copy_to_device(vertices), copy_to_device(faces)
```

## Subtopics

### [Quadric Error Metric Tetrahedral Simplification](8981-quadric-error-metric-tetrahedral-simplification.md)
Extends QEM to tetrahedral meshes for volumetric data, adding positional correction for stability.

### [Rapid Decimation for Direct Volume Rendering](15015-rapid-decimation-for-direct-volume-rendering.md)
Uses data-value heuristics on hex/tet grids for volume rendering, rather than geometric QEM on triangles.

## Operating characteristics
- **Time Complexity:** Dominated by sorting edges ($O(E \log E)$) and adjacency building ($O(F)$) per iteration. With `MAX_ITERATIONS=2`, it trades absolute optimality for significant speedups on GPU hardware [S3, unofficial].
- **Memory Complexity:** Requires storage for vertices, faces, quadrics ($O(V)$), edges ($O(F)$), and adjacency structures ($O(F)$).
- **Performance:** Optimized for GPU memory bandwidth and parallelism using Thrust and CUDA kernels [S3, unofficial]. Typical usage targets 10,000 vertices, but performance scales with mesh size [S3, unofficial].
- **Strengths:** Fast, preserves sharp features via QEM, handles boundary preservation and topological validity checks on-device [S3, unofficial].
- **Limitations:** The actual vertex count may differ slightly from the target due to topology constraints [S3, unofficial]. Limited iterations (2) may not reach the exact target count for complex meshes [S3, unofficial]. Input tensors must be contiguous [S3, unofficial].

## Background
The method is based on Quadric Edge Collapse Decimation (QECD), originally proposed by Garland and Heckbert [S2]. It was implemented on GPU using Thrust and CUDA kernels [S3, unofficial]. It is used as a postprocessing step in the AnalyticMesh package to simplify meshes generated by analytic marching for efficient rendering and texturing [S2].

## Sources
[S1] ashawkey/stable-dreamfusion, https://github.com/ashawkey/stable-dreamfusion, fetched 2026-10-26 (unofficial)
[S2] Learning and Meshing From Deep Implicit Surface Networks Using an Efficient Implementation of Analytic Marching, https://doi.org/10.1109/tpami.2021.3135007, fetched 2026-10-26
[S3] hwanhuh/spcumc, https://github.com/hwanhuh/spcumc, fetched 2026-10-27 (unofficial)
[S4] Level-of-Detail Independent Voxel-Based Surface ..., https://studenttheses.uu.nl/items/a8b8233a-d142-43f1-8f6d-c0b0fe43a767, fetched 2026-10-27 (unofficial)

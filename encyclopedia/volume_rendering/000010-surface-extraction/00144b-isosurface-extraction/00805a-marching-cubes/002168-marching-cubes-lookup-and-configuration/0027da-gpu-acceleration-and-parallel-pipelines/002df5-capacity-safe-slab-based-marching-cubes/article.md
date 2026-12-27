# Capacity-safe slab-based Marching Cubes

Also called: Capacity-safe slab-based isosurface extraction, Capacity-safe slab-based isosurface extraction pipeline, Capacity-safe tiled Marching Cubes, Two-pass tiled Marching Cubes, inclusive slab partitioning with exact allocation, slab-based two-pass GPU isosurface extraction

## Overview
A GPU-accelerated isosurface extraction pipeline that partitions the z-axis into slabs and uses a two-pass counting/exact allocation strategy to prevent slab-boundary omissions and output-buffer overflow for large scalar grids [S1]. It differs from standard Marching Cubes by resolving topological discontinuities and holes via boundary-consistent slab processing, and differs from HistoPyramids/Flying Edges by specializing counting/compaction for tightly coupled extraction, rendering, and engine integration [S1].

## How it works
**Inputs and Outputs**
*   **Input:** A 3D scalar volume $V$ defined on a grid of dimensions $N_x \times N_y \times N_z$, and an isovalue $\tau$ [S1].
*   **Output:** A Vertex Buffer Object (VBO) containing positions and normals for the extracted isosurface mesh [S1].

**Data Structures**
*   **Volume Grid:** $V[i, j, k]$ for $0 \le i < N_x, 0 \le j < N_y, 0 \le k < N_z$ [S1].
*   **Marching Cubes Lookup Tables:** 
    *   `edgeTable`: 256 entries, 12-bit bitmask per entry. Bit $k$ is 1 if the isosurface intersects edge $k$ [G].
    *   `triTable`: $256 \times 16$ integer array. Rows indexed by case $C$. Columns store edge indices grouped in triplets $(a, b, c)$ terminated by `-1` [G].
*   **Slab Configuration:** The z-axis is partitioned into slabs of thickness $S$. The valid cells for slab $s$ are defined by the inclusive interval $\mathcal{K}_s = \{k \mid k_{\text{begin}}(s) \le k \le k_{\text{end}}(s)\}$ [S1].
*   **Intermediate Arrays (Per Slab):** 
    *   `countss`: Array storing the vertex count $n_{ijk}$ for each cell in $\mathcal{K}_s$ [S1].
    *   `offsets`: Exclusive prefix-sum of `countss` [S1].
*   **Output Buffers:** 
    *   `pos`: Array of 3D vectors (float3) [S1].
    *   `nrm`: Array of 3D vectors (float3) [S1].
    *   Total capacity $N$ is determined dynamically in Pass 1 [S1].

**Parameters**
*   **Slab Thickness ($S$):** Recommended range $[48, 96]$ for a $512^3$ grid [S1].
*   **Isovalue ($\tau$):** Scalar threshold for extraction [S1].
*   **Grid Dimensions:** $N_x, N_y, N_z$ [S1].

**Algorithm Steps**

1.  **Partitioning:** Divide the z-axis into slabs. For the final slab, if $N_z - 1$ is not divisible by $S$, process it as a partial slab without padding, clamping the upper cell index to $N_z - 2$ [S1].
2.  **Pass 1 (Classify/Scan):** 
    *   Initialize global vertex count $N \leftarrow 0$ [S1].
    *   For each slab $s$:
        *   Initialize `countss` array for cells in $\mathcal{K}_s$ [S1].
        *   For each cell $(i, j, k)$ where $k \in \mathcal{K}_s$:
            *   Compute case index $c = \text{caseIndex}(V, i, j, k, \tau)$ [S1].
            *   Retrieve vertex count $n_{ijk} = \text{numVerts}[c]$ [S1].
            *   Store $n_{ijk}$ in `countss` at linear index $\text{lin}(i, j, k)$ [S1].
        *   Compute exclusive prefix-sum (scan) on `countss` to generate `offsets` [S1].
        *   Calculate slab vertex count $N_s = \text{offsets}[\text{last}] + \text{countss}[\text{last}]$ [S1].
        *   Set slab base offset $\text{base}[s] \leftarrow N$ [S1].
        *   Update global count $N \leftarrow N + N_s$ [S1].
    *   Allocate VBOs (`pos`, `nrm`) with capacity $N$ vertices [S1].
3.  **Pass 2 (Generate):** 
    *   For each slab $s$:
        *   For each cell $(i, j, k)$ where $k \in \mathcal{K}_s$:
            *   Compute case index $c = \text{caseIndex}(V, i, j, k, \tau)$ [S1].
            *   If $\text{numVerts}[c] \neq 0$:
                *   Compute edge intersections: $\text{edgeVerts}[0..11] \leftarrow \text{edge\_lerp}(V, i, j, k, \tau)$ [S1].
                *   Calculate destination address: $\text{dst} \leftarrow \text{base}[s] + \text{offsets}[\text{lin}(i, j, k)]$ [S1].
                *   Iterate through triangle edges in `triTable[c]` with step 3:
                    *   Let $(e_0, e_1, e_2)$ be the current triplet [S1].
                    *   If any index $< 0$, break loop [S1].
                    *   Retrieve vertices $\mathbf{p}_0, \mathbf{p}_1, \mathbf{p}_2$ from $\text{edgeVerts}$ [S1].
                    *   Compute face normal $\mathbf{n} = \text{normalize}((\mathbf{p}_1 - \mathbf{p}_0) \times (\mathbf{p}_2 - \mathbf{p}_0))$ [S1].
                    *   Write positions $\{\mathbf{p}_0, \mathbf{p}_1, \mathbf{p}_2\}$ to `pos[dst:dst+2]` [S1].
                    *   Write normals $\{\mathbf{n}, \mathbf{n}, \mathbf{n}\}$ to `nrm[dst:dst+2]` [S1].
                    *   Increment $\text{dst} \leftarrow \text{dst} + 3$ [S1].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def linear_index(x, y, z, nx, ny):
    return (z * ny + y) * nx + x

def case_index(values, isovalue):
    idx = 0
    for i in range(8):
        if values[i] < isovalue:
            idx |= (1 << i)
    return idx

def edge_lerp(values, isovalue):
    """Compute intersection points on the 12 edges of the cube [G]."""
    # Standard MC edge numbering: 
    # Bottom (z=0): e0=(0,1), e1=(1,2), e2=(2,3), e3=(3,0)
    # Top (z=1):    e4=(4,5), e5=(5,6), e6=(6,7), e7=(7,4)
    # Vertical:     e8=(0,4), e9=(1,5), e10=(2,6), e11=(3,7)
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7)
    ]
    verts = []
    for v0_idx, v1_idx in edges:
        v0, v1 = values[v0_idx], values[v1_idx]
        if abs(v1 - v0) < 1e-9:
            t = 0.0
        else:
            t = (isovalue - v0) / (v1 - v0)
        # Interpolate corner coordinates (assumes unit cube for simplicity)
        p0 = [i for i in range(2) for j in range(2) for k in range(2) if (i<<2 | j<<1 | k) == v0_idx]
        p1 = [i for i in range(2) for j in range(2) for k in range(2) if (i<<2 | j<<1 | k) == v1_idx]
        p = [p0[d] + t * (p1[d] - p0[d]) for d in range(3)]
        verts.append(p)
    return verts

def get_num_verts(tri_table, case_idx):
    """Count vertices for a case by iterating triplets until -1 [G]."""
    count = 0
    row = tri_table[case_idx]
    for i in range(0, 16, 3):
        if row[i] < 0:
            break
        count += 3
    return count

def capacity_safe_marching_cubes(volume, nx, ny, nz, isovalue, slab_thickness, tri_table):
    """
    Capacity-safe slab-based Marching Cubes.
    volume: 3D array [nx, ny, nz]
    tri_table: 256x16 array of edge indices
    """
    # 1. Determine Slab Ranges
    slabs = []
    k_start = 0
    while k_start < nz - 1:
        k_end = min(k_start + slab_thickness - 1, nz - 2)
        slabs.append((k_start, k_end))
        k_start = k_end + 1

    # 2. Pass 1: Classify and Scan
    global_vertex_count = 0
    slab_bases = []
    cell_offsets = {} 

    for k_begin, k_end in slabs:
        slab_counts = []
        slab_cells = []
        
        for k in range(k_begin, k_end + 1):
            for j in range(ny - 1):
                for i in range(nx - 1):
                    v = [
                        volume[i, j, k], volume[i+1, j, k],
                        volume[i+1, j+1, k], volume[i, j+1, k],
                        volume[i, j, k+1], volume[i+1, j, k+1],
                        volume[i+1, j+1, k+1], volume[i, j+1, k+1]
                    ]
                    
                    c = case_index(v, isovalue)
                    n_verts = get_num_verts(tri_table, c)
                    
                    lin = linear_index(i, j, k, nx, ny)
                    slab_counts.append(n_verts)
                    slab_cells.append((i, j, k, lin))
        
        # Exclusive Scan
        offsets = exclusive_scan(slab_counts)
        
        # Slab total
        if slab_counts:
            n_slab = offsets[-1] + slab_counts[-1]
        else:
            n_slab = 0
            
        slab_bases.append(global_vertex_count)
        global_vertex_count += n_slab
        
        # Store offsets for Pass 2
        for idx, (i, j, k, lin) in enumerate(slab_cells):
            cell_offsets[lin] = offsets[idx]

    # 3. Allocate VBO
    pos = [None] * global_vertex_count
    nrm = [None] * global_vertex_count

    # 4. Pass 2: Generate
    for s_idx, (k_begin, k_end) in enumerate(slabs):
        base = slab_bases[s_idx]
        
        for k in range(k_begin, k_end + 1):
            for j in range(ny - 1):
                for i in range(nx - 1):
                    v = [
                        volume[i, j, k], volume[i+1, j, k],
                        volume[i+1, j+1, k], volume[i, j+1, k],
                        volume[i, j, k+1], volume[i+1, j, k+1],
                        volume[i+1, j+1, k+1], volume[i, j+1, k+1]
                    ]
                    
                    c = case_index(v, isovalue)
                    n_verts = get_num_verts(tri_table, c)
                    
                    if n_verts == 0:
                        continue
                        
                    edge_verts = edge_lerp(v, isovalue)
                    lin = linear_index(i, j, k, nx, ny)
                    dst = base + cell_offsets[lin]
                    
                    # Iterate triangles
                    tri_list = tri_table[c]
                    t = 0
                    while t < 16:
                        e0 = tri_list[t]
                        e1 = tri_list[t+1]
                        e2 = tri_list[t+2]
                        
                        if e0 < 0 or e1 < 0 or e2 < 0:
                            break
                            
                        p0 = edge_verts[e0]
                        p1 = edge_verts[e1]
                        p2 = edge_verts[e2]
                        
                        # Compute normal
                        v1 = [p1[d] - p0[d] for d in range(3)]
                        v2 = [p2[d] - p0[d] for d in range(3)]
                        normal = normalize(cross(v1, v2))
                        
                        # Write
                        pos[dst] = p0
                        pos[dst+1] = p1
                        pos[dst+2] = p2
                        
                        nrm[dst] = normal
                        nrm[dst+1] = normal
                        nrm[dst+2] = normal
                        
                        dst += 3
                        t += 3

    return pos, nrm

def exclusive_scan(arr):
    if not arr:
        return []
    result = [0] * len(arr)
    current = 0
    for i in range(len(arr)):
        result[i] = current
        current += arr[i]
    return result

def normalize(v):
    mag = (v[0]**2 + v[1]**2 + v[2]**2) ** 0.5
    if mag == 0: return v
    return [x/mag for x in v]

def cross(v1, v2):
    return [
        v1[1]*v2[2] - v1[2]*v2[1],
        v1[2]*v2[0] - v1[0]*v2[2],
        v1[0]*v2[1] - v1[1]*v2[0]
    ]
```

**Edge Cases and Pitfalls**
*   **Boundary Cracks:** Using inclusive slab indexing ($\mathcal{K}_s$ includes $k_{\text{end}}(s)$) ensures that the $k+1$ corner access required by MC is valid at slab boundaries, eliminating omissions/duplications and cracks caused by off-by-one inconsistencies [S1].
*   **Empty Triangles:** The algorithm checks if edge indices $e_0, e_1, e_2$ are $< 0$. If so, it breaks the triangle loop, handling cases where the triangle table entry indicates no triangle for that specific triplet [S1].
*   **Partial Slabs:** If $N_z - 1$ is not divisible by $S$, the final slab is processed as a partial slab without padding, with its upper cell index clamped to $N_z - 2$ [S1].

## Operating characteristics
*   **Time Complexity:** $O(M)$ for both passes, where $M = (N_x-1)(N_y-1)(N_z-1)$ is the number of cells [S1].
*   **Memory Complexity:** The additional storage consists of the slab-local count and offset arrays. The output buffers are allocated according to the exact number of generated vertices $N$ [S1].
*   **Performance:** On electromagnetic-potential fields with resolutions up to $512^3$, the method generates approximately 42.81 million vertices in 44.7 ms, uses less than 11 GB of GPU memory, and renders the resulting geometry at 28.6 FPS [S1].
*   **Strengths:** Prevents buffer overruns, guarantees crack-free surfaces at slab boundaries, and enables zero-copy streaming to OpenGL buffers [S1].
*   **Limitations:** Less suitable for sharp-feature preservation than methods such as Dual Contouring or MC33 [S1].

## Background
The method was introduced in a paper presenting a GPU-accelerated visualization framework for interactive exploration of fusion-plasma simulation data [S1]. It addresses the challenges of large-scale electromagnetic fields where data volumes reach hundreds of gigabytes to several terabytes [S1]. The pipeline is integrated into a standalone renderer and Unreal Engine for volume rendering, explicit-isosurface inspection, particle-trajectory visualization, clipping, and VR-based spatial exploration [S1].

## Sources
[S1] Visual tools for 3D plasma simulation: GPU-based isosurface extraction ..., https://pmc.ncbi.nlm.nih.gov/articles/PMC13674866/, fetched 2026-10-30

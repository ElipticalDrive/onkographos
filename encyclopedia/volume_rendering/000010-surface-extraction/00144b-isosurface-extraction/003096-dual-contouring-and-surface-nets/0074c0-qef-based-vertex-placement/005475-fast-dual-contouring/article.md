# Fast Dual Contouring

Also called: DC Mesh Extraction, Dual Contouring Plugin, Dual Contouring with Finite Difference Gradients, Fast DC

## Overview
Fast Dual Contouring is a mesh extraction technique that uses voxel-wise Signed Distance Function (SDF) gradients to produce meshes with improved edge sharpness compared to Marching Cubes [S1]. It generates a mesh from a fixed-size cell grid by finding intersections on edges, computing vertex positions via Quadratic Error Function (QEF) minimization, and optionally simplifying the resulting mesh [S2, unofficial]. It is used as an alternative to Marching Cubes for surface extraction from SuperSDF outputs, particularly when edge sharpness is prioritized over GPU implementation availability [S1].

## How it works
**Inputs:**
- A voxel grid of scalar values (density/SDF) with dimension $N \times N \times N$ (e.g., 128) [S2, unofficial].
- A grid offset and world origin for coordinate transformation [S2, unofficial].
- Cell size (typically 1m) [S2, unofficial].

**Outputs:**
- A vertex buffer stored as a flat float array: indices 0-2 are position $(x,y,z)$, indices 3-5 are normal $(n_x, n_y, n_z)$ [S2, unofficial].

**Data Structures:**
- **EdgeInfo**: Contains `pos` (vec4), `normal` (vec4), and `winding` (bool). The `winding` field indicates if the starting density was $\ge 0$. The `winding` bit can be packed into the unused $w$ component of the normal vec4 [S2, unofficial].
- **Voxel ID Encoding**: 32-bit integer. Bits 0-9: $x$, Bits 10-19: $y$, Bits 20-29: $z$. Supports 10-bit coordinates (0-1023) [S2, unofficial].
- **Axis Edge ID Encoding**: 32-bit integer. Bits 0-9: $x$, Bits 10-19: $y$, Bits 20-29: $z$, Bits 30-31: axis (0, 1, or 2) [S2, unofficial].
- **Active Edges Map**: Maps Axis Edge ID to a list of EdgeInfo [S2, unofficial].
- **Active Voxels Set**: Set of Voxel IDs sharing an edge [S2, unofficial].

**Steps:**
1. Iterate through all voxels in the grid $(x, y, z)$ from $0$ to $N-1$ [S2, unofficial].
2. For each voxel, iterate through 3 axes ($0, 1, 2$) [S2, unofficial].
3. Calculate position $p$ in world space:
   $$ p = \text{vec4}(x - \text{gridOffset} + \text{worldX}, y - \text{gridOffset} + \text{worldY}, z - \text{gridOffset} + \text{worldZ}, 1.f) $$
   [S2, unofficial]
4. Calculate neighbor position $q$ by adding axis offset:
   $$ q = p + \text{AXIS\_OFFSET}[\text{axis}] $$
   [S2, unofficial]
5. Sample density at $p$ and $q$. Check for zero crossing:
   $$ (\text{pDensity} \ge 0 \land \text{qDensity} < 0) \lor (\text{pDensity} < 0 \land \text{qDensity} \ge 0) $$
   If no zero crossing, continue to next axis [S2, unofficial].
6. Find intersection parameter $t$ along the edge between $p$ and $q$. A coarse search of 16 steps is used, where $t$ increments by $1/16$. The parameter $t$ is the value where $|\text{Density}(\text{mix}(p, q, t))|$ is minimized [S2, unofficial].
7. Calculate intersection position:
   $$ \text{pos} = \text{mix}(p, q, t) $$
   [S2, unofficial]
8. Calculate normal at $\text{pos}$ using central differences with step $H=0.001$:
   $$ \text{Normal} = \text{normalize} \left( \begin{bmatrix} \text{Density}(\text{pos} + H\hat{x}) - \text{Density}(\text{pos} - H\hat{x}) \\ \text{Density}(\text{pos} + H\hat{y}) - \text{Density}(\text{pos} - H\hat{y}) \\ \text{Density}(\text{pos} + H\hat{z}) - \text{Density}(\text{pos} - H\hat{z}) \end{bmatrix} \right) $$
   [S2, unofficial]
9. Store edge info: $\text{pos}$, $\text{normal}$, and $\text{winding}$ ($\text{pDensity} \ge 0$). Encode edge ID using axis and voxel coordinates. Store in `activeEdges` map [S2, unofficial].
10. Identify the 4 voxels (nodes) sharing this edge using predefined offsets (e.g., for axis 0: $[0,0,0], [0,0,-1], [0,-1,-1], [0,-1,0]$). Encode their unique IDs and add to `activeVoxels` set [S2, unofficial].
11. After processing all edges, for each active voxel, collect all incident edges from `activeEdges` [S2, unofficial].
12. Solve the QEF for each voxel to place the vertex (see [QEF-based vertex placement](23090-qef-based-vertex-placement.md)) [S2, unofficial].
13. Generate mesh buffer by connecting vertices based on shared faces. Faces are identified by the set of 4 cells sharing an edge. To prevent duplicates, faces are stored in a dictionary keyed by sorted voxel IDs [S2, unofficial].
14. (Optional) Simplify the mesh using parameters: `targetPolygonPercent`, `maxSimplifyIterations`, `edgeFraction`, `maxEdgeSize`, `maxError`, `minAngleCosine`. Note that `targetPolygonPercent` is noted as non-functional in the Unity wrapper [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def fast_dual_contouring(grid_size, density_func, grid_offset, world_origin, cell_size=1.0):
    """
    grid_size: int, dimension of the cubic voxel grid (e.g., 128)
    density_func: callable, returns density at (x, y, z)
    grid_offset: float, offset for grid alignment
    world_origin: vec3, world space origin
    cell_size: float, size of each cell
    Returns: vertices (list of vec3), normals (list of vec3), indices (list of int)
    """
    active_edges = {}  # Map: axis_edge_id -> list of EdgeInfo
    active_voxels = {} # Map: voxel_id -> set of axis_edge_ids

    def encode_voxel_id(x, y, z):
        return (x & 0x3FF) | ((y & 0x3FF) << 10) | ((z & 0x3FF) << 20)

    def encode_axis_edge_id(x, y, z, axis):
        return (x & 0x3FF) | ((y & 0x3FF) << 10) | ((z & 0x3FF) << 20) | (axis << 30)

    axis_offsets = [
        vec3(cell_size, 0, 0),
        vec3(0, cell_size, 0),
        vec3(0, 0, cell_size)
    ]

    # Offsets for the 4 cells sharing an edge, in winding order around the edge
    axis_cell_offsets = [
        [(0, 0, 0), (0, 0, -1), (0, -1, -1), (0, -1, 0)],
        [(0, 0, -1), (0, 0, 0), (-1, 0, 0), (-1, 0, -1)],
        [(0, 0, 0), (0, -1, 0), (-1, -1, 0), (-1, 0, 0)]
    ]

    for x in range(grid_size):
        for y in range(grid_size):
            for z in range(grid_size):
                for axis in range(3):
                    p_world = vec3(x - grid_offset + world_origin.x, y - grid_offset + world_origin.y, z - grid_offset + world_origin.z)
                    q_world = p_world + axis_offsets[axis]
                    p_density = density_func(p_world)
                    q_density = density_func(q_world)

                    if (p_density >= 0 and q_density < 0) or (p_density < 0 and q_density >= 0):
                        t = 0.0
                        min_val = abs(p_density)
                        for step in range(1, 17):
                            t_step = step / 16.0
                            pos_step = mix(p_world, q_world, t_step)
                            val = abs(density_func(pos_step))
                            if val < min_val:
                                min_val = val
                                t = t_step
                        
                        pos = mix(p_world, q_world, t)
                        H = 0.001
                        normal = normalize(vec3(
                            density_func(pos + vec3(H, 0, 0)) - density_func(pos - vec3(H, 0, 0)),
                            density_func(pos + vec3(0, H, 0)) - density_func(pos - vec3(0, H, 0)),
                            density_func(pos + vec3(0, 0, H)) - density_func(pos - vec3(0, 0, H))
                        ))

                        winding = p_density >= 0
                        edge_id = encode_axis_edge_id(x, y, z, axis)
                        
                        edge_info = {'pos': pos, 'normal': normal, 'winding': winding}
                        
                        if edge_id not in active_edges:
                            active_edges[edge_id] = []
                        active_edges[edge_id].append(edge_info)

                        offsets = axis_cell_offsets[axis]
                        for ox, oy, oz in offsets:
                            voxel_id = encode_voxel_id(x + ox, y + oy, z + oz)
                            if voxel_id not in active_voxels:
                                active_voxels[voxel_id] = set()
                            active_voxels[voxel_id].add(edge_id)

    vertices = []
    normals = []
    indices = []
    vertex_map = {}
    faces = {} # Maps sorted tuple of 4 voxel IDs to list of 4 vertex indices in winding order

    for voxel_id, edge_ids in active_voxels.items():
        vx = voxel_id & 0x3FF
        vy = (voxel_id >> 10) & 0x3FF
        vz = (voxel_id >> 20) & 0x3FF
        
        intersections = []
        for edge_id in edge_ids:
            for edge_info in active_edges[edge_id]:
                intersections.append((edge_info['pos'], edge_info['normal']))
                
        cell_min = vec3(vx, vy, vz) * cell_size
        cell_max = vec3(vx + 1, vy + 1, vz + 1) * cell_size
        
        # Inline QEF solver (matches parent article)
        A = [[0.0]*3 for _ in range(3)]
        b = [0.0, 0.0, 0.0]
        for p, n in intersections:
            A[0][0] += n[0]*n[0]; A[0][1] += n[0]*n[1]; A[0][2] += n[0]*n[2]
            A[1][1] += n[1]*n[1]; A[1][2] += n[1]*n[2]
            A[2][2] += n[2]*n[2]
            dot_np = n[0]*p[0] + n[1]*p[1] + n[2]*p[2]
            b[0] += dot_np * n[0]; b[1] += dot_np * n[1]; b[2] += dot_np * n[2]
            
        M = [[0.0]*3 for _ in range(3)]
        rhs = [0.0, 0.0, 0.0]
        for i in range(3):
            for j in range(3):
                M[i][j] = A[i][0]*A[j][0] + A[i][1]*A[j][1] + A[i][2]*A[j][2]
            rhs[i] = A[i][0]*b[0] + A[i][1]*b[1] + A[i][2]*b[2]
            
        aug = [M[i][:] + [rhs[i]] for i in range(3)]
        for i in range(3):
            pivot_idx = i + max(range(i, 3), key=lambda k: abs(aug[k][i]))
            aug[i], aug[pivot_idx] = aug[pivot_idx], aug[i]
            pivot = aug[i][i]
            if abs(pivot) < 1e-12:
                v = [(cell_min[i] + cell_max[i]) / 2.0 for i in range(3)]
            else:
                for j in range(i, 4):
                    aug[i][j] /= pivot
                for k in range(3):
                    if k != i:
                        factor = aug[k][i]
                        for j in range(i, 4):
                            aug[k][j] -= factor * aug[i][j]
                v = [aug[i][3] for i in range(3)]
                
        v = [max(cell_min[i], min(cell_max[i], v[i])) for i in range(3)]
        vertex = vec3(v[0], v[1], v[2])
        
        if voxel_id not in vertex_map:
            vertex_map[voxel_id] = len(vertices)
            vertices.append(vertex)
            normals.append(normalize(sum(n for _, n in intersections) / len(intersections) if intersections else vec3(0,0,1)))

    for edge_id, edge_infos in active_edges.items():
        ex = edge_id & 0x3FF
        ey = (edge_id >> 10) & 0x3FF
        ez = (edge_id >> 20) & 0x3FF
        axis = (edge_id >> 30) & 0x3
        
        offsets = axis_cell_offsets[axis]
        voxel_ids_ordered = []
        voxel_ids_sorted = []
        for ox, oy, oz in offsets:
            vid = encode_voxel_id(ex + ox, ey + oy, ez + oz)
            voxel_ids_ordered.append(vid)
            voxel_ids_sorted.append(vid)
        voxel_ids_sorted.sort()
        key = tuple(voxel_ids_sorted)
        
        if key not in faces:
            faces[key] = []
            
        cell_data = []
        for vid in voxel_ids_ordered:
            if vid in vertex_map:
                cell_data.append(vertex_map[vid])
            else:
                cell_data.append(-1)
        faces[key].append(cell_data)

    for key, cell_list in faces.items():
        for cell_data in cell_list:
            if all(v != -1 for v in cell_data):
                indices.append(cell_data[0])
                indices.append(cell_data[1])
                indices.append(cell_data[2])
                indices.append(cell_data[0])
                indices.append(cell_data[2])
                indices.append(cell_data[3])

    return vertices, normals, indices
```

## Operating characteristics
- **Time Complexity**: $O(N^3)$ for grid traversal and edge processing, where $N$ is the grid dimension [S2, unofficial]. QEF solving is constant time per cell ($3 \times 3$ system) [S2, unofficial].
- **Memory Complexity**: $O(N^3)$ for storing the grid and active edges/voxels [S2, unofficial].
- **Performance**: On a 128^3 grid, the C++ plugin implementation is moderately faster than a C# port (e.g., 12ms vs 62ms for a sphere test) [S2, unofficial].
- **Strengths**: Improved edge sharpness compared to Marching Cubes [S1]. Can be used with SuperSDF outputs [S1].
- **Limitations**: Mesh simplification parameters may not work correctly in some wrappers (e.g., Unity wrapper) [S2, unofficial]. Memory leaks possible in C++ plugins if not managed manually [S2, unofficial]. Not as GPU-friendly as Marching Cubes [S1].

## Background
Fast Dual Contouring is an implementation of the Dual Contouring algorithm optimized for speed, often used in conjunction with SuperSDF [S1]. It was implemented as a C++ plugin for Unity by DMeville, based on code by nickgildea [S2, unofficial]. The method is cited in the context of SuperSDF for surface extraction from sparse SDF super-resolution [S1].

## Sources
[S1] SuperSDF: Sparse SDF Super-Resolution for Surface Extraction, https://doi.org/10.1145/3799902.3811176, fetched 2026-10-26
[S2] DMeville/Unity-Fast-Dual-Contouring, https://github.com/DMeville/Unity-Fast-Dual-Contouring, fetched 2026-10-26 (unofficial)

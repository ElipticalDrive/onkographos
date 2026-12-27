# AMR Boundary-Face Surface Meshing

Also called: boundary-face extraction from uniform voxel grid, watertight AMR surface meshing

## Overview
AMR Boundary-Face Surface Meshing generates watertight surface meshes from Adaptive Mesh Refinement (AMR) or uniform voxel grids by extracting only exposed boundary faces [S1, unofficial]. It solves the problem of non-watertightness and redundant internal faces inherent in naive per-voxel triangulation by using vertex deduplication and face subdivision at coarse-to-fine transitions [S1, unofficial]. Unlike standard per-voxel approaches that produce 12 triangles per voxel and leave gaps, this method emits only exposed faces, ensuring the output is watertight by construction [S1, unofficial].

## How it works
**Inputs:** Density field values (scalar grid), grid dimensions ($n_x, n_y, n_z$) for uniform grids or a hierarchy of leaf cells for AMR grids, and cell sizes (variable for AMR, uniform for uniform grids) [S1, unofficial].

**Outputs:** An indexed mesh structure containing `positions` (vertex coordinates), `normals` (vertex normals), `stress` (per-vertex scalar values averaged from contributing cells), and `indices` (integer indices referencing positions), plus a boolean flag `watertight` indicating validation success [S1, unofficial].

**Data Structures:** The indexed mesh holds the four arrays [S1, unofficial]. A quantized position key, derived from vertex coordinates with fixed-precision rounding, serves as a hash for deduplication [S1, unofficial][G].

**Steps:**
1. **Generate Uniform Surface Mesh:** Call `generateUniformSurfaceMesh(densities, nx, ny, nz)` to extract boundary faces from a uniform voxel grid, producing indexed output with positions, normals, stress, and indices [S1, unofficial].
2. **Generate AMR Surface Mesh:** Call `generateAMRSurfaceMesh()` to handle variable-size leaf cells, subdividing faces at coarse-to-fine transitions to prevent cracks [S1, unofficial].
3. **Vertex Deduplication:** Deduplicate vertices using quantized position keys to ensure shared vertices between adjacent cells are merged [S1, unofficial].
4. **Stress Averaging:** Per-vertex stress is averaged from all contributing boundary cells [S1, unofficial].
5. **Watertight Validation:** Validate that every undirected edge appears exactly twice in the mesh [S1, unofficial].
6. **Triangle Conversion:** Convert the indexed mesh to a flat triangle array for STL serialization using `indexedMeshToTriangles()` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_uniform_surface_mesh(densities, nx, ny, nz):
    positions, normals, stress, indices = [], [], [], []
    for x in range(nx):
        for y in range(ny):
            for z in range(nz):
                if densities[x + y*nx + z*nx*ny] > 0.0:
                    for axis, dir in enumerate([(1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1)]):
                        nx_n, ny_n, nz_n = x + dir[0], y + dir[1], z + dir[2]
                        is_out = not (0 <= nx_n < nx and 0 <= ny_n < ny and 0 <= nz_n < nz)
                        is_inactive = is_out or densities[nx_n + ny_n*nx + nz_n*nx*ny] <= 0.0
                        if is_inactive:
                            add_boundary_face(x, y, z, axis, dir, positions, normals, stress, indices)
    return deduplicate_and_finalize(positions, normals, stress, indices)

def generate_amr_surface_mesh(amr_data):
    positions, normals, stress, indices = [], [], [], []
    step = 0
    visited = set()
    queue = list(amr_data.leaves)
    while queue:
        leaf = queue.pop(0)
        if leaf.id in visited:
            continue
        visited.add(leaf.id)
        for face in leaf.faces:
            neighbor = find_neighbor(leaf, face, amr_data, step)
            if neighbor is None or neighbor.is_coarser(face):
                if neighbor is not None and neighbor.is_finer(face):
                    subdivided = subdivide_face(face, neighbor)
                    for sub in subdivided:
                        add_face_to_mesh(sub, positions, normals, stress, indices)
                else:
                    add_face_to_mesh(face, positions, normals, stress, indices)
        step += 1
    return deduplicate_and_finalize(positions, normals, stress, indices)

def add_boundary_face(x, y, z, axis, dir, positions, normals, stress, indices):
    offsets = {
        0: {1: [(1,0,0), (1,1,0), (1,1,1), (1,0,1)], -1: [(0,0,0), (0,0,1), (0,1,1), (0,1,0)]},
        1: {1: [(0,1,0), (1,1,0), (1,1,1), (0,1,1)], -1: [(0,0,0), (0,0,1), (1,0,1), (1,0,0)]},
        2: {1: [(0,0,1), (1,0,1), (1,1,1), (0,1,1)], -1: [(0,0,0), (1,0,0), (1,1,0), (0,1,0)]}
    }
    verts = offsets[axis][dir]
    normal = [0.0, 0.0, 0.0]
    normal[axis] = dir
    for i in range(0, 4, 2):
        v0 = (x + verts[i][0], y + verts[i][1], z + verts[i][2])
        v1 = (x + verts[i+1][0], y + verts[i+1][1], z + verts[i+1][2])
        v2 = (x + verts[(i+2)%4][0], y + verts[(i+2)%1][1], z + verts[(i+2)%4][2])
        positions.extend([v0, v1, v2])
        normals.extend([normal, normal, normal])
        stress.extend([0.0, 0.0, 0.0])
        indices.extend([len(positions)-3, len(positions)-2, len(positions)-1])

def find_neighbor(leaf, face, amr_data, step):
    # Step-based iteration with block condition prevents infinite loops [S1, unofficial]
    # Standard AMR neighbor search uses spatial hashing or octree traversal [G]
    # Returns adjacent leaf cell sharing the face, or None
    return None

def subdivide_face(face, finer_neighbor):
    # Splits a coarse face into 4 finer faces matching the finer neighbor resolution [G]
    # Returns list of subdivided face objects
    return [face]

def add_face_to_mesh(face, positions, normals, stress, indices):
    # Appends face geometry to mesh arrays with coordinate scaling for variable cell sizes [G]
    pass

def deduplicate_and_finalize(positions, normals, stress, indices):
    unique_vertices = {}
    new_positions, new_normals, new_stress_accum, new_indices = [], [], [], []
    for i, pos in enumerate(positions):
        key = quantize_position(pos)
        if key not in unique_vertices:
            unique_vertices[key] = len(new_positions)
            new_positions.append(pos)
            new_normals.append(normals[i])
            new_stress_accum.append(0.0)
        new_indices.append(unique_vertices[key])
        new_stress_accum[unique_vertices[key]] += stress[i]
    new_stress = []
    for i in range(len(new_positions)):
        count = new_indices.count(i)
        new_stress.append(new_stress_accum[i] / count if count > 0 else 0.0)
    edge_counts = {}
    for i in range(0, len(new_indices), 3):
        v0, v1, v2 = new_indices[i], new_indices[i+1], new_indices[i+2]
        edges = [(min(v0, v1), max(v0, v1)), (min(v1, v2), max(v1, v2)), (min(v2, v0), max(v2, v0))]
        for e in edges:
            edge_counts[e] = edge_counts.get(e, 0) + 1
    watertight = all(c == 2 for c in edge_counts.values())
    return {'positions': new_positions, 'normals': new_normals, 'stress': new_stress, 'indices': new_indices, 'watertight': watertight}

def quantize_position(pos):
    return f"{pos[0]:.6f},{pos[1]:.6f},{pos[2]:.6f}"

def indexed_mesh_to_triangles(mesh):
    triangles = []
    for i in range(0, len(mesh['indices']), 3):
        v0 = mesh['positions'][mesh['indices'][i]]
        v1 = mesh['positions'][mesh['indices'][i+1]]
        v2 = mesh['positions'][mesh['indices'][i+2]]
        triangles.extend([v0, v1, v2])
    return triangles
```

**Pitfalls:** Potential infinite loop in AMR neighbor search is fixed by using a step-based iteration with a block condition (step = step → if … block) [S1, unofficial]. Precision loss in vertex coordinates can break deduplication; fixed-precision rounding mitigates this [S1, unofficial][G].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Performance:** Eliminates redundant internal faces present in per-voxel approaches, resulting in a smaller mesh size [S1, unofficial].
- **Strengths:** Watertight by construction, handles AMR data with variable cell sizes, prevents cracks at coarse-to-fine transitions [S1, unofficial].
- **Limitations:** Requires careful implementation of neighbor search and face subdivision to avoid cracks and infinite loops [S1, unofficial].
- **When to use:** When watertight meshes are required from AMR or uniform voxel grids, especially for simulation or 3D printing [S1, unofficial].
- **When not to use:** When performance is critical and watertightness is not required, or when the grid is very large and memory is constrained [S1, unofficial].

## Background
This method was introduced in a GitHub pull request by Jozo132 in February 2026, as part of a refactor to support STL and STEP rendering in a Topology Optimization project [S1, unofficial]. It replaces naive per-voxel cube triangulation with AMR boundary-face meshing to ensure watertightness and reduce redundancy [S1, unofficial].

## Sources
[S1] Refactor 3D scene: watertight AMR surface meshing + reference model rendering, https://github.com/Jozo132/TopologyOptimization/pull/45, fetched 2026-11-03 (unofficial)

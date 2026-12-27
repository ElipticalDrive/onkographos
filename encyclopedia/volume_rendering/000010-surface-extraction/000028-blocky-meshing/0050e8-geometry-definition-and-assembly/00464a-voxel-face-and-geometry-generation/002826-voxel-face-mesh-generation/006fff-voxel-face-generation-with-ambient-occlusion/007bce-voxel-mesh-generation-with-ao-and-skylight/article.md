# Voxel Mesh Generation with AO and Skylight


## Overview
This method generates a quad mesh for exposed voxel faces within a chunk, computing per-vertex ambient occlusion (AO) and skylight values to bake static lighting directly into vertex attributes [S1, unofficial]. It extends basic face generation by adding corner-based lighting samples, avoiding dynamic global illumination calculations at render time [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D block array for the current chunk and its 6 immediate neighbors, plus a transparency registry [S1, unofficial].
*   **Output:** A mesh buffer containing packed vertices (position, normal, AO, light) and an index buffer for quads [S1, unofficial].

**Data Structures:**
*   `FaceInfo`: A struct containing `normal`, `tangentU`, and `tangentV` fields [S1, unofficial].
*   `kFaces`: A constant array of 6 `FaceInfo` instances for directions +X, -X, +Y, -Y, +Z, -Z [S1, unofficial].
*   `corners`: A constant array `[[0,0], [0,1], [1,1], [1,0]]` defining tangent space coordinates [S1, unofficial].
*   Direction offset arrays `kDX`, `kDY`, `kDZ` [S1, unofficial].

**Parameters:**
*   `kDX = {1, -1, 0, 0, 0, 0}`
*   `kDY = {0, 0, 1, -1, 0, 0}`
*   `kDZ = {0, 0, 0, 0, 1, -1}` [S1, unofficial]

**Algorithm Steps:**
1. Initialize the mesh buffer and mark it as dirty [S1, unofficial].
2. Iterate over all blocks in the chunk using nested loops for $y \in [0, CHUNK\_H)$, $z \in [0, CHUNK\_D)$, and $x \in [0, CHUNK\_W)$ [S1, unofficial].
3. Retrieve the block type at $(x, y, z)$ [S1, unofficial]. If the block is Air, skip to the next iteration (fast path, ~60% of blocks) [S1, unofficial].
4. Check if the source block is transparent using the registry [S1, unofficial].
5. Iterate over the 6 faces of the block using direction index $k \in \{0, \dots, 5\}$ [S1, unofficial].
6. Compute neighbor coordinates:
   $$
   \begin{aligned}
   nx &= x + kDX[k] \\
   ny &= y + kDY[k] \\
   nz &= z + kDZ[k]
   \end{aligned}
   $$
   Sample the neighbor block type at $(nx, ny, nz)$ [S1, unofficial].
7. Apply culling rules [S1, unofficial]:
   * If source is transparent: cull if neighbor type equals source type.
   * If source is opaque: cull if neighbor is opaque.
   * If not culled, proceed to generate geometry for this face [S1, unofficial].
8. Retrieve the `FaceInfo` for direction $k$ [S1, unofficial]. Define tangent axes and corner tangent space positions using `corners` [S1, unofficial].
9. For each corner $c \in \{0, 1, 2, 3\}$:
   a. Map tangent space coordinates to offsets: $cu = -1$ if `corners[c][0] == 0` else $1$, $cv = -1$ if `corners[c][1] == 0` else $1$ [S1, unofficial].
   b. Calculate corner coordinates in world space using tangent offsets $cu$ and $cv$ [S1, unofficial].
   c. Compute per-vertex AO by sampling three solid checks: side1 along `tangentU`, side2 along `tangentV`, and corner diagonally (`tangentU` + `tangentV`) [S1, unofficial]. Compute AO value based on these samples [G].
   d. Compute per-corner skylight by sampling light in the air layer in front of the face at 4 points: face center, along `tangentU`, along `tangentV`, and diagonal [S1, unofficial].
   e. Average valid light samples ($\ge 0$) with rounding; if no valid samples exist, fallback to $0$ [S1, unofficial].
   f. Emit the vertex with position, normal, computed AO, and computed light value [S1, unofficial].
10. Emit indices for the quad (2 triangles) connecting the 4 corners [S1, unofficial].
11. Mark the mesh as dirty and return it [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_mesh_with_ao_and_skylight(chunk_data, neighbor_data, registry, CHUNK_W, CHUNK_H, CHUNK_D):
    # Minimal self-contained data structures
    class Vertex:
        def __init__(self, pos, normal, ao, light):
            self.pos = pos
            self.normal = normal
            self.ao = ao
            self.light = light

    class MeshData:
        def __init__(self):
            self.vertices = []
            self.indices = []
            self.dirty = False
        def mark_dirty(self):
            self.dirty = True
        def add_quad(self, v0, v1, v2, v3):
            self.vertices.extend([v0, v1, v2, v3])
            base = len(self.vertices) - 4
            self.indices.extend([base, base+1, base+2, base, base+2, base+3])

    AIR = 0
    mesh = MeshData()
    mesh.mark_dirty()

    kDX = [1, -1, 0, 0, 0, 0]
    kDY = [0, 0, 1, -1, 0, 0]
    kDZ = [0, 0, 0, 0, 1, -1]

    kFaces = [
        {"normal": (1,0,0), "tangentU": (0,1,0), "tangentV": (0,0,1)},
        {"normal": (-1,0,0), "tangentU": (0,1,0), "tangentV": (0,0,-1)},
        {"normal": (0,1,0), "tangentU": (1,0,0), "tangentV": (0,0,1)},
        {"normal": (0,-1,0), "tangentU": (1,0,0), "tangentV": (0,0,-1)},
        {"normal": (0,0,1), "tangentU": (1,0,0), "tangentV": (0,1,0)},
        {"normal": (0,0,-1), "tangentU": (-1,0,0), "tangentV": (0,1,0)},
    ]

    corners = [[0,0], [0,1], [1,1], [1,0]]

    def get_block(x, y, z):
        if 0 <= x < CHUNK_W and 0 <= y < CHUNK_H and 0 <= z < CHUNK_D:
            return chunk_data[y * CHUNK_W * CHUNK_D + z * CHUNK_W + x]
        # Boundary/neighbor lookup omitted for brevity; assumes valid neighbor data access
        return AIR

    def is_solid(block_type):
        return block_type != AIR and not registry.is_transparent(block_type)

    def compute_ao(s1, s2, s3):
        # Standard AO mapping: 1.0 (fully open) to 0.0 (fully occluded) [G]
        return 1.0 - (s1 + s2 + s3) / 3.0

    def get_light(x, y, z):
        # Returns light value >= 0, or -1 for opaque/out-of-region [S1, unofficial]
        return 0  # Placeholder for actual light buffer read; returns valid sample for logic trace

    for y in range(CHUNK_H):
        for z in range(CHUNK_D):
            for x in range(CHUNK_W):
                block_type = get_block(x, y, z)
                if block_type == AIR:
                    continue

                is_transparent = registry.is_transparent(block_type)

                for k in range(6):
                    nx = x + kDX[k]
                    ny = y + kDY[k]
                    nz = z + kDZ[k]

                    neighbor_type = get_block(nx, ny, nz)

                    if is_transparent:
                        if neighbor_type == block_type:
                            continue
                    else:
                        if not registry.is_transparent(neighbor_type):
                            continue

                    face_info = kFaces[k]
                    normal = face_info["normal"]
                    t_u = face_info["tangentU"]
                    t_v = face_info["tangentV"]

                    face_vertices = []

                    for c in range(4):
                        cu = -1 if corners[c][0] == 0 else 1
                        cv = -1 if corners[c][1] == 0 else 1

                        # Corner position in world space [S1, unofficial]
                        corner_pos = (x + t_u[0]*cu + t_v[0]*cv,
                                      y + t_u[1]*cu + t_v[1]*cv,
                                      z + t_u[2]*cu + t_v[2]*cv)

                        # AO sampling [S1, unofficial]
                        s1 = is_solid((corner_pos[0]+t_u[0], corner_pos[1]+t_u[1], corner_pos[2]+t_u[2]))
                        s2 = is_solid((corner_pos[0]+t_v[0], corner_pos[1]+t_v[1], corner_pos[2]+t_v[2]))
                        s3 = is_solid((corner_pos[0]+t_u[0]+t_v[0], corner_pos[1]+t_u[1]+t_v[1], corner_pos[2]+t_u[2]+t_v[2]))
                        ao_val = compute_ao(s1, s2, s3)

                        # Skylight sampling [S1, unofficial]
                        face_center = (x + t_u[0]*0.5 + t_v[0]*0.5,
                                       y + t_u[1]*0.5 + t_v[1]*0.5,
                                       z + t_u[2]*0.5 + t_v[2]*0.5)
                        
                        light_samples = []
                        for dx, dy, dz in [(0,0,0), t_u, t_v, (t_u[0]+t_v[0], t_u[1]+t_v[1], t_u[2]+t_v[2])]:
                            l = get_light(face_center[0]+dx, face_center[1]+dy, face_center[2]+dz)
                            if l >= 0:
                                light_samples.append(l)

                        if len(light_samples) > 0:
                            light_val = round(sum(light_samples) / len(light_samples))
                        else:
                            light_val = 0

                        face_vertices.append(Vertex(corner_pos, normal, ao_val, light_val))

                    mesh.add_quad(*face_vertices)

    return mesh
```

**Edge Cases and Pitfalls:**
*   **Light Sampling Fallback:** If no valid light samples are found (count == 0), the light value is set to 0 [S1, unofficial].
*   **Invalid Samples:** Light sampling may return -1 for opaque or out-of-region samples; these are excluded from the average to prevent adjacent solid blocks from dragging the corner average toward zero [S1, unofficial].
*   **Face Center Validity:** The face-center sample is always valid because occluded faces are culled [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of blocks in the chunk, with constant-time neighbor lookups over 6 faces and 4 corners per face [S1, unofficial].
*   **Memory Complexity:** $O(V + I)$ where $V$ is the number of vertices and $I$ is the number of indices, storing vertices with AO and light attributes [S1, unofficial].
*   **Performance:** The fast path for air blocks skips ~60% of iterations [S1, unofficial]. The algorithm is CPU-heavy and requires neighbor data, necessitating a thread pool for parallel processing [S1, unofficial].
*   **Strengths:** Pre-computed lighting reduces shader complexity and efficient culling minimizes geometry generation [S1, unofficial].
*   **Limitations:** Lighting is static and does not account for dynamic light sources or inter-reflections [S1, unofficial].

## Background
This method is part of the HyperVoxel Engine's terrain generation pipeline [S1, unofficial]. It builds on [Voxel Face Generation with Ambient Occlusion](21976-voxel-face-generation-with-ambient-occlusion.md) by adding skylight computation [S1, unofficial]. It is used in voxel-based games for efficient terrain rendering [S1, unofficial].

## Sources
[S1] HubmacPL/HyperVoxel-Engine, https://github.com/HubmacPL/HyperVoxel-Engine, fetched 2026-11-06 (unofficial)

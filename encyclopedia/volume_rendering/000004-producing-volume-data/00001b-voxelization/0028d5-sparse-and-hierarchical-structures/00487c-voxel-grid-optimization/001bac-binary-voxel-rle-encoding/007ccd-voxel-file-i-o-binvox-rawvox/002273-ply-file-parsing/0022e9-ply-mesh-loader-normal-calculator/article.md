# PLY Mesh Loader & Normal Calculator

Also called: PLY Header & Face Parser, Voxel Generation: PLY Loading, loadPLY

## Overview
This method parses ASCII PLY files to extract vertex coordinates and triangle face indices, normalizes the mesh geometry into a canonical $[0,1]^3$ bounding box, and computes face normals via cross products [S2, unofficial]. It differs from its sibling [OBJ Mesh Loader & Triangulator](12664-obj-mesh-loader-triangulator.md) by targeting the PLY format specifically and lacking built-in triangulation for non-triangular faces, whereas the OBJ loader explicitly handles polygon-to-triangle conversion [S1, unofficial][G].

## How it works
**Inputs:** Path to an ASCII PLY file.
**Outputs:** 
- `vertex_arr`: Flat array of floats, size $3 \times N_v$, containing normalized $(x, y, z)$ coordinates.
- `faces_arr`: Flat array of integers, size $3 \times N_f$, containing 0-based vertex indices for each triangle.
- `normal_arr`: Flat array of floats, size $3 \times N_v$, initialized to zero (accumulated normals).

**Data Structures:**
- `Vertex_Buffer`: Temporary storage for raw vertex coordinates during parsing.
- `Faces_Triangles`: Temporary storage for raw face indices.
- Bounds: `min_x, min_y, min_z` and `max_x, max_y, max_z` initialized to extreme values.

**Steps:**

1. **Open and Parse Header:**
   Open the file. Read lines until the token `end_header` is encountered. Extract vertex count $N_v$ and face count $N_f$ from the header metadata [S1, unofficial].

2. **Read Vertices and Compute Bounds:**
   Loop $i$ from $0$ to $N_v - 1$:
   - Read three floats $x, y, z$ from the current line.
   - Store in `Vertex_Buffer[i*3]`, `Vertex_Buffer[i*3+1]`, `Vertex_Buffer[i*3+2]` [S2, unofficial].
   - Update bounds:
     $$
     \begin{aligned}
     min\_x &= \min(min\_x, x), & max\_x &= \max(max\_x, x) \\
     min\_y &= \min(min\_y, y), & max\_y &= \max(max\_y, y) \\
     min\_z &= \min(min\_z, z), & max\_z &= \max(max\_z, z)
     \end{aligned}
     $$
     [S1, unofficial].

3. **Normalize Vertices:**
   Compute scale factor $S$ as the maximum dimension of the bounding box:
   $$
   S = \max(max\_x - min\_x, \ max\_y - min\_y, \ max\_z - min\_z)
   $$
   [S1, unofficial].
   For each vertex $i$ with raw coordinates $(x_i, y_i, z_i)$, compute normalized coordinates $(x'_i, y'_i, z'_i)$:
   $$
   \begin{aligned}
   x'_i &= \frac{x_i - min\_x}{S} \\
   y'_i &= 1.0 - \frac{y_i - min\_y}{S} \\
   z'_i &= \frac{z_i - min\_z}{S}
   \end{aligned}
   $$
   [S1, unofficial]. Store results in `vertex_arr`.

4. **Read Faces:**
   Loop $j$ from $0$ to $N_f - 1$:
   - Read the face line. Parse the first integer $n$ (number of vertices in the face) followed by vertex indices [S1, unofficial].
   - **Pitfall:** The reference implementation assumes $n=3$ (triangles). If $n=4$ (quads), the face is skipped or left unprocessed in the provided snippet [S2, unofficial].
   - For triangles ($n=3$), parse indices $v_1, v_2, v_3$. These are treated as 0-based directly from the file [S2, unofficial].
   - Store $v_1, v_2, v_3$ in `faces_arr` [S1, unofficial].

5. **Compute Face Normals:**
   Initialize `normal_arr` of size $3 \times N_v$ to zeros [S1, unofficial].
   For each triangle $j$ with vertices $p_1, p_2, p_3$ (from `vertex_arr`):
   - Compute edge vectors:
     $$
     \vec{d_1} = p_2 - p_1, \quad \vec{d_2} = p_3 - p_1
     $$
     [S1, unofficial].
   - Compute unnormalized normal via cross product:
     $$
     \vec{v_r} = \vec{d_1} \times \vec{d_2}
     $$
     [S2, unofficial].
   - Compute magnitude:
     $$
     val = \sqrt{v_{r,x}^2 + v_{r,y}^2 + v_{r,z}^2}
     $$
     [S2, unofficial].
   - Normalize:
     $$
     \vec{n} = \frac{\vec{v_r}}{val}
     $$
     [S2, unofficial].
   - Accumulate $\vec{n}$ into the `normal_arr` entries corresponding to $p_1, p_2, p_3$ [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def load_ply_mesh(filepath):
    file = open(filepath, 'r')
    lines = []
    while True:
        line = file.readline().strip()
        lines.append(line)
        if line == 'end_header':
            break
            
    total_vertices = 0
    total_faces = 0
    for line in lines:
        if line.startswith('element vertex'):
            total_vertices = int(line.split()[2])
        elif line.startswith('element face'):
            total_faces = int(line.split()[2])
            
    vertex_buffer = [0.0] * (3 * total_vertices)
    min_x, min_y, min_z = float('inf'), float('inf'), float('inf')
    max_x, max_y, max_z = float('-inf'), float('-inf'), float('-inf')
    
    for i in range(total_vertices):
        line = file.readline().strip()
        parts = line.split()
        x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
        vertex_buffer[i*3] = x
        vertex_buffer[i*3+1] = y
        vertex_buffer[i*3+2] = z
        min_x = min(min_x, x); max_x = max(max_x, x)
        min_y = min(min_y, y); max_y = max(max_y, y)
        min_z = min(min_z, z); max_z = max(max_z, z)
        
    scale = max(max_x - min_x, max_y - min_y, max_z - min_z)
    vertex_arr = [0.0] * (3 * total_vertices)
    for i in range(total_vertices):
        x, y, z = vertex_buffer[i*3], vertex_buffer[i*3+1], vertex_buffer[i*3+2]
        vertex_arr[i*3]   = (x - min_x) / scale
        vertex_arr[i*3+1] = 1.0 - (y - min_y) / scale
        vertex_arr[i*3+2] = (z - min_z) / scale
        
    faces_arr = []
    for j in range(total_faces):
        line = file.readline().strip()
        parts = list(map(int, line.split()))
        if len(parts) < 4:
            continue
        n_verts = parts[0]
        if n_verts == 3:
            v1, v2, v3 = parts[1], parts[2], parts[3]
            faces_arr.extend([v1, v2, v3])
            
    normal_arr = [0.0] * (3 * total_vertices)
    for j in range(0, len(faces_arr), 3):
        v1, v2, v3 = faces_arr[j], faces_arr[j+1], faces_arr[j+2]
        p1 = vertex_arr[v1*3:v1*3+3]
        p2 = vertex_arr[v2*3:v2*3+3]
        p3 = vertex_arr[v3*3:v3*3+3]
        
        d1 = [p2[k] - p1[k] for k in range(3)]
        d2 = [p3[k] - p1[k] for k in range(3)]
        cross = [
            d1[1]*d2[2] - d1[2]*d2[1],
            d1[2]*d2[0] - d1[0]*d2[2],
            d1[0]*d2[1] - d1[1]*d2[0]
        ]
        val = (cross[0]**2 + cross[1]**2 + cross[2]**2)**0.5
        if val > 0:
            norm = [c / val for c in cross]
            normal_arr[v1*3]   += norm[0]
            normal_arr[v1*3+1] += norm[1]
            normal_arr[v1*3+2] += norm[2]
            normal_arr[v2*3]   += norm[0]
            normal_arr[v2*3+1] += norm[1]
            normal_arr[v2*3+2] += norm[2]
            normal_arr[v3*3]   += norm[0]
            normal_arr[v3*3+1] += norm[1]
            normal_arr[v3*3+2] += norm[2]
            
    file.close()
    return vertex_arr, faces_arr, normal_arr
```

## Subtopics

### [OBJ Mesh Loader & Triangulator](12664-obj-mesh-loader-triangulator.md)
Reads an OBJ file, extracts vertices and faces, and ensures all polygons are triangulated. It differs by parsing the Wavefront OBJ format and explicitly handling triangulation, which this method does not[G].

## Operating characteristics
- **Time Complexity:** $O(N_v + N_f)$ for parsing and normalization [G].
- **Memory Complexity:** $O(N_v + N_f)$ to store vertices, faces, and normals [G].
- **Strengths:** Simple, robust for ASCII PLY files; provides normalized coordinates ready for voxelization.
- **Limitations:** Does not handle binary PLY files (only ASCII as per source [S1, S2, unofficial]); does not triangulate quads or higher-order polygons [S2, unofficial]; assumes 0-based indexing [S2, unofficial].
- **When to use:** When the input asset is an ASCII PLY file and the mesh is already triangular [G].
- **When not to use:** For binary PLY files, non-triangular meshes, or when OBJ format is the source [G].

## Background
It is used in voxelization pipelines to convert mesh data into a format suitable for sparse voxel grid construction [S2, unofficial].

## Sources
[S1] sp4cerat/Sparse-Voxel-Octree-Raycasting, https://github.com/sp4cerat/Sparse-Voxel-Octree-Raycasting, fetched 2026-10-24 (unofficial)
[S2] skyfex/svo-workbench, https://github.com/skyfex/svo-workbench, fetched 2026-10-26 (unofficial)

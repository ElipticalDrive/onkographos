# CPU Immediate Mode Marching Cubes

Also called: CPU Immediate Sim, Immediate Mode Marching Cubes, Legacy Marching Cubes

## Overview
CPU Immediate Mode Marching Cubes is a classic surface extraction method that computes the 3D scalar field and generates mesh geometry on the CPU, rendering it directly to the GPU via immediate mode draw calls without storing a persistent mesh buffer in application memory [S1, unofficial]. It differs from its siblings, which typically rely on GPU-based parallel pipelines or capacity-safe buffering, by performing all field accumulation and topology extraction sequentially on the host processor [S1, unofficial]. This approach serves as a reference implementation for correctness and simplicity, though it is limited by CPU bottlenecks at high resolutions or large blob counts [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D grid of resolution $N \times N \times N$, a set of metaball sources (position, radius, intensity), and an isovalue $I$ [S1, unofficial].
*   **Output:** A stream of triangle vertices and normals rendered to the screen [S1, unofficial].

**Data Structures:**
The implementation uses fixed-size typed arrays to manage vertex data in immediate mode [S1, unofficial].
*   `posArray`: A `Float32Array` of size `maxCount * 3`, storing vertex coordinates $(x, y, z)$ [S1, unofficial].
*   `normalArray`: A `Float32Array` of size `maxCount * 3`, storing vertex normals $(nx, ny, nz)$ [S1, unofficial].
*   `maxCount`: The maximum number of vertices per batch, fixed at 4096 [S1, unofficial].
*   `count`: An integer tracking the number of vertices currently in the buffer [S1, unofficial].
*   `hasPos`, `hasNormal`, `hasUV`, `hasColor`: Boolean flags indicating which attributes are populated for the current batch [S1, unofficial].

**Precomputed Tables:**
The algorithm relies on the standard Marching Cubes lookup tables derived from the 256 possible binary configurations of a voxel's eight corner signs relative to an isovalue [G].
1.  **Edge Intersection Table (`edgeTable`)**: An array of 256 integers. Each entry is a 12-bit bitmask where bit $k$ ($0 \le k \le 11$) is set if the isosurface intersects the $k$-th edge [G].
2.  **Triangle Connection Table (`triangleTable`)**: A $256 \times 16$ array. Rows are indexed by case index $C$. Columns store edge indices grouped in triplets $(a, b, c)$ to form triangles, terminated by `-1` [G].

**Numbered Steps:**

1.  **Field Generation:** For each voxel in the $N \times N \times N$ grid, compute the scalar field value $V$ at its 8 vertices. The value is the sum of contributions from all metaballs and a floor term [S1, unofficial].
2.  **Case Index Calculation:** For each voxel, determine the 8-bit case index $C$. For each vertex $v_i$ ($i=0..7$), if $V(v_i) < I$, set bit $i$ of $C$ to 1; otherwise 0 [G].
3.  **Edge Intersection Lookup:** Use $C$ to index into `edgeTable`. Identify which of the 12 edges are intersected [G].
4.  **Vertex Interpolation:** For each intersected edge, calculate the intersection point by linearly interpolating the scalar field values at the edge's endpoints [G].
5.  **Triangle Assembly:** Use $C$ to index into `triangleTable`. Read the triplets of edge indices. For each triplet, retrieve the precomputed intersection points and normals [G].
6.  **Immediate Mode Batching:** Initialize batch: set primitive type, `primsize` (3), reset `count` to 0, and reset `hasPos`/`hasNormal`/`hasUV`/`hasColor` flags to false [S1, unofficial]. Add vertex: store position and normal into `posArray` and `normalArray` at indices `count*3` to `count*3+2`, and set `hasPos` and `hasNormal` to true [S1, unofficial]. Increment `count`. Check Overflow: if `count >= maxCount - 3`, flush the buffer (see step 7) [S1, unofficial].
7.  **Flush and Render:** If `count == 0`, return [S1, unofficial]. Zero out remaining `posArray` entries from `count*3` to length to prevent garbage data [S1, unofficial]. Bind buffers for any enabled attributes using `gl.bufferData` with `DYNAMIC_DRAW` [S1, unofficial]. Enable vertex attribute arrays and set pointers [S1, unofficial]. Call `gl.drawArrays` with the primitive type, offset 0, and count [S1, unofficial]. Reset `count` to 0 [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_field_value(point, metaballs, floor_term):
    """Compute scalar field value at a point by accumulating metaball contributions."""
    value = floor_term
    for ball in metaballs:
        dx = point[0] - ball.center[0]
        dy = point[1] - ball.center[1]
        dz = point[2] - ball.center[2]
        dist_sq = dx*dx + dy*dy + dz*dz
        if dist_sq > 0:
            value += ball.intensity * (ball.radius**2 / dist_sq)
    return value

def interpolate_edge(p1, v1, p2, v2, isovalue):
    """Linearly interpolate intersection point and normal on an edge."""
    if abs(v2 - v1) < 1e-6:
        t = 0.5
    else:
        t = (isovalue - v1) / (v2 - v1)
        t = max(0.0, min(1.0, t))
    pos = (p1[0] + t*(p2[0]-p1[0]), p1[1] + t*(p2[1]-p1[1]), p1[2] + t*(p2[2]-p1[2]))
    normal = (p1[0]+p2[0], p1[1]+p2[1], p1[2]+p2[2]) # Simplified gradient approximation [G]
    return pos, normal

def flush_batch(pos_array, normal_array, count, prim_type):
    """Flush the current batch to the GPU and reset counters."""
    if count == 0:
        return 0
    # Zero out remaining buffer space
    for i in range(count * 3, len(pos_array)):
        pos_array[i] = 0.0
    # gl.bufferData(gl.ARRAY_BUFFER, pos_array, gl.DYNAMIC_DRAW)
    # gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, False, 0, 0)
    # gl.drawArrays(prim_type, 0, count)
    return 0

def marching_cubes_cpu(grid_res, metaballs, isovalue, max_count):
    """Main CPU Immediate Mode Marching Cubes loop."""
    pos_array = [0.0] * (max_count * 3)
    normal_array = [0.0] * (max_count * 3)
    count = 0
    prim_type = 0 # TRIANGLES
    hasPos = False
    hasNormal = False

    # Precompute grid vertex positions
    grid_vertices = []
    for x in range(grid_res):
        for y in range(grid_res):
            for z in range(grid_res):
                grid_vertices.append((x, y, z))

    # Standard edge endpoint mappings for a unit cube [G]
    edge_endpoints = [
        (0,1), (1,2), (2,3), (3,0), # Bottom face
        (4,5), (5,6), (6,7), (7,4), # Top face
        (0,4), (1,5), (2,6), (3,7)  # Vertical edges
    ]

    for x in range(grid_res - 1):
        for y in range(grid_res - 1):
            for z in range(grid_res - 1):
                vertex_values = []
                vertex_positions = []
                for i in range(8):
                    vx = x + (i & 1)
                    vy = y + ((i >> 1) & 1)
                    vz = z + ((i >> 2) & 1)
                    pos = grid_vertices[vx * grid_res * grid_res + vy * grid_res + vz]
                    vertex_positions.append(pos)
                    vertex_values.append(compute_field_value(pos, metaballs, 0.0))

                case_index = 0
                for i in range(8):
                    if vertex_values[i] < isovalue:
                        case_index |= (1 << i)

                edge_mask = edge_table[case_index]
                edge_intersections = {}
                for e in range(12):
                    if (edge_mask >> e) & 1:
                        v1_idx, v2_idx = edge_endpoints[e]
                        p1 = vertex_positions[v1_idx]
                        p2 = vertex_positions[v2_idx]
                        v1 = vertex_values[v1_idx]
                        v2 = vertex_values[v2_idx]
                        pos, norm = interpolate_edge(p1, v1, p2, v2, isovalue)
                        edge_intersections[e] = (pos, norm)

                tri_indices = triangle_table[case_index]
                for i in range(0, 15, 3):
                    e1 = tri_indices[i]
                    e2 = tri_indices[i+1]
                    e3 = tri_indices[i+2]
                    if e1 == -1:
                        break
                    p1, n1 = edge_intersections[e1]
                    p2, n2 = edge_intersections[e2]
                    p3, n3 = edge_intersections[e3]
                    for p, n in [(p1, n1), (p2, n2), (p3, n3)]:
                        idx = count * 3
                        pos_array[idx] = p[0]
                        pos_array[idx+1] = p[1]
                        pos_array[idx+2] = p[2]
                        normal_array[idx] = n[0]
                        normal_array[idx+1] = n[1]
                        normal_array[idx+2] = n[2]
                        hasPos = True
                        hasNormal = True
                        count += 1
                    if count >= max_count - 3:
                        count = flush_batch(pos_array, normal_array, count, prim_type)
                        hasPos = False
                        hasNormal = False

    flush_batch(pos_array, normal_array, count, prim_type)
```

**Edge Cases and Pitfalls:**
*   **Buffer Overflow:** The code must check `count >= maxCount - 3` before adding a triangle to ensure space for 3 vertices. If exceeded, it flushes immediately [S1, unofficial].
*   **Ambiguity:** Cases 46, 47, 98, 99, 210, 213, 214, 215 contain saddle points where the topology is ambiguous. The standard LUT uses a fixed triangulation, which can cause cracks if adjacent voxels resolve the ambiguity differently [G].
*   **Precision:** Linear interpolation assumes the field is smooth. Discontinuities in the field can lead to incorrect intersections [G].

## Operating characteristics
*   **Performance:** Limited by CPU throughput. At high resolutions or large blob counts, the CPU becomes a bottleneck, resulting in low frame rates compared to GPU-based methods [S1, unofficial].
*   **Strengths:** Simple implementation, easy to debug, no complex GPU memory management, serves as a correct reference for topology [S1, unofficial].
*   **Limitations:** Not suitable for real-time applications with complex scenes or high resolution due to sequential CPU processing [S1, unofficial].
*   **When to use:** Reference implementations, educational purposes, or simple scenes with few blobs and low resolution [S1, unofficial].
*   **When not to use:** Real-time rendering of complex scenes, high-resolution volumes, or large numbers of metaballs [S1, unofficial].
*   **Time and Memory Complexity:** Not given in the sources.

## Background
The CPU Immediate Mode Marching Cubes method is inspired by Gregg Tavares' (Greggman) "Metaballs in JavaScript" demo, which demonstrated real-time metaball rendering using WebGL immediate mode [S1, unofficial]. It builds on the classic Marching Cubes algorithm by Paul Bourke, which provides the lookup tables for topology extraction [S1, unofficial]. This approach was used in the `WebGL2-GPU-Marching-Cubes` project as a CPU-based alternative to GPU-accelerated pipelines, allowing for comparison of performance and correctness [S1, unofficial].

## Sources
[S1] 3merillon/WebGL2-GPU-Marching-Cubes, https://github.com/3merillon/WebGL2-GPU-Marching-Cubes, fetched 2026-10-28 (unofficial)

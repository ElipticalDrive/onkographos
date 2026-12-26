# WebGL Voxelization via Triangle Splitting and Instancing

Also called: Triangle Splitting Voxelization, WebGL Voxelizer

## Overview
A method to calculate the distance field of a mesh in real-time on WebGL by converting mesh triangles into small points (particles) that fit within voxels, using instancing to handle adjacent voxels and depth testing to simulate atomic minimum-distance updates [S1, unofficial]. It sets itself apart from GPU-native voxelization methods by avoiding compute shaders and atomic operations, which are unavailable in WebGL, by instead leveraging the rasterization pipeline, instancing, and depth buffering [S1, unofficial]. It builds on [Voxel Rasterization](3204-voxel-rasterization.md).

## How it works
**Inputs and Outputs:**
*   **Input:** A triangle mesh [S1, unofficial].
*   **Output:** A 3D distance field stored in a 2D texture that simulates 3D data [S1, unofficial].

**Data Structures:**
*   **Small Triangles Buffer:** Contains triangles split until they meet a size threshold [S1, unofficial].
*   **Big Triangles Buffer:** Contains triangles that exceed the small threshold but are below a secondary threshold [S1, unofficial].
*   **Distance Texture:** A 2D texture where each texel stores the minimum distance to the mesh [S1, unofficial].

**Steps:**

1.  **Triangle Splitting (CPU):**
    *   Split the original mesh triangles on the CPU until they meet a size threshold [S1, unofficial].
    *   Separate triangles that are still too large ("big triangles") into a different buffer [S1, unofficial].
    *   CPU splitting is preferred over GPU splitting to avoid excessive memory usage and triangle generation for meshes with varying triangle sizes [S1, unofficial].

2.  **Small Triangle Voxelization (Vertex Shader + Instancing):**
    *   Launch a draw call with points, where the number of points equals the number of split triangles [S1, unofficial].
    *   In the vertex shader, use `gl_VertexID` to read the three vertices of the triangle from a texture [S1, unofficial].
    *   Calculate the average position of the three vertices to define the center voxel [S1, unofficial].
    *   Use instancing (`gl_InstanceID`) to iterate over 27 instances representing the center voxel and its 26 adjacent neighbors in 3D [S1, unofficial].
    *   For each instance, calculate the offset from the center voxel and compute the distance from the triangle to that specific voxel [S1, unofficial].
    *   Map the 3D voxel position to a 2D texture coordinate and write the distance, using the depth test to ensure only the minimum distance is saved [S1, unofficial].

3.  **Big Triangle Voxelization (Fragment Shader):**
    *   For big triangles, execute a fragment shader pass that evaluates the distance field for all voxels in the texture for up to 64 big triangles [S1, unofficial].
    *   Update the texture with the minimum distance via depth testing [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Triangle:
    def __init__(self, v0, v1, v2):
        self.v0, self.v1, self.v2 = v0, v1, v2

def compute_triangle_area(v0, v1, v2):
    e1 = (v1[0]-v0[0], v1[1]-v0[1], v1[2]-v0[2])
    e2 = (v2[0]-v0[0], v2[1]-v0[1], v2[2]-v0[2])
    cross = (e1[1]*e2[2]-e1[2]*e2[1], e1[2]*e2[0]-e1[0]*e2[2], e1[0]*e2[1]-e1[1]*e2[0])
    return math.sqrt(cross[0]**2 + cross[1]**2 + cross[2]**2) * 0.5

def split_mesh(triangles, small_threshold, big_threshold):
    small_triangles = []
    big_triangles = []
    for tri in triangles:
        area = compute_triangle_area(tri.v0, tri.v1, tri.v2)
        if area > big_threshold:
            big_triangles.append(tri)
        elif area > small_threshold:
            split_recursive(tri, small_threshold, small_triangles)
        else:
            small_triangles.append(tri)
    return small_triangles, big_triangles

def split_recursive(tri, threshold, result):
    area = compute_triangle_area(tri.v0, tri.v1, tri.v2)
    if area <= threshold:
        result.append(tri)
        return
    mid0 = ((tri.v0[0]+tri.v1[0])/2, (tri.v0[1]+tri.v1[1])/2, (tri.v0[2]+tri.v1[2])/2)
    mid1 = ((tri.v1[0]+tri.v2[0])/2, (tri.v1[1]+tri.v2[1])/2, (tri.v1[2]+tri.v2[2])/2)
    mid2 = ((tri.v2[0]+tri.v0[0])/2, (tri.v2[1]+tri.v0[1])/2, (tri.v2[2]+tri.v0[2])/2)
    split_recursive(Triangle(tri.v0, mid0, mid2), threshold, result)
    split_recursive(Triangle(tri.v1, mid1, mid0), threshold, result)
    split_recursive(Triangle(tri.v2, mid2, mid1), threshold, result)
    split_recursive(Triangle(mid0, mid1, mid2), threshold, result)

def get_neighbor_offset(instance_id):
    # Maps 0-26 to a 3x3x3 grid offset centered at (0,0,0)
    dx = (instance_id % 3) - 1
    dy = ((instance_id // 3) % 3) - 1
    dz = (instance_id // 9) - 1
    return (dx, dy, dz)

def point_to_triangle_distance(p, v0, v1, v2):
    # Standard point-to-triangle Euclidean distance calculation [G]
    e1 = (v1[0]-v0[0], v1[1]-v0[1], v1[2]-v0[2])
    e2 = (v2[0]-v0[0], v2[1]-v0[1], v2[2]-v0[2])
    n = (e1[1]*e2[2]-e1[2]*e2[1], e1[2]*e2[0]-e1[0]*e2[2], e1[0]*e2[1]-e1[1]*e2[0])
    n_len_sq = n[0]**2 + n[1]**2 + n[2]**2
    if n_len_sq == 0: return math.dist(p, v0)
    d = ((p[0]-v0[0])*n[0] + (p[1]-v0[1])*n[1] + (p[2]-v0[2])*n[2]) / n_len_sq
    proj = (v0[0]+d*n[0], v0[1]+d*n[1], v0[2]+d*n[2])
    return math.dist(p, proj)

def map_3d_to_2d(pos, width, depth):
    # Standard layer-by-layer 3D to 2D texture coordinate packing [G]
    x, y, z = pos
    return (x + y * width + z * width * depth, 0.0)

def write_min_distance(texture, coord, dist):
    # Simulates depth test for atomic minimum update [G]
    current = texture.read(coord)
    if current is None or dist < current:
        texture.write(coord, dist)

def voxelize_small_triangles(small_triangles, distance_texture, voxel_size):
    # Draw call: points count equals number of small triangles
    for i, tri in enumerate(small_triangles):
        # Vertex shader: read vertices using gl_VertexID
        v0, v1, v2 = tri.v0, tri.v1, tri.v2
        center = ((v0[0]+v1[0]+v2[0])/3, (v0[1]+v1[1]+v2[1])/3, (v0[2]+v1[2]+v2[2])/3)
        # Instancing loop: 27 instances (1 center + 26 neighbors)
        for inst_id in range(27):
            offset = get_neighbor_offset(inst_id)
            target_voxel = (center[0]+offset[0]*voxel_size, center[1]+offset[1]*voxel_size, center[2]+offset[2]*voxel_size)
            dist = point_to_triangle_distance(target_voxel, v0, v1, v2)
            tex_coord = map_3d_to_2d(target_voxel, distance_texture.width, distance_texture.depth)
            write_min_distance(distance_texture, tex_coord, dist)

def voxelize_big_triangles(big_triangles, distance_texture):
    # Fragment shader pass over all voxels in the texture
    for voxel_pos in distance_texture.all_voxels():
        min_dist = float('inf')
        # Evaluate up to 64 big triangles
        for tri in big_triangles[:64]:
            dist = point_to_triangle_distance(voxel_pos, tri.v0, tri.v1, tri.v2)
            if dist < min_dist:
                min_dist = dist
        tex_coord = map_3d_to_2d(voxel_pos, distance_texture.width, distance_texture.depth)
        write_min_distance(distance_texture, tex_coord, min_dist)
```

**Parameters:**
*   **Max big triangles per shader pass:** 64 [S1, unofficial].
*   **Number of instances for 3D voxel neighborhood:** 27 (1 center + 26 adjacent) [S1, unofficial].

**Edge Cases and Pitfalls:**
*   WebGL lacks compute shaders, storage buffers, and atomic operations, requiring the use of the rasterization pipeline, 2D texture simulation for 3D data, and depth testing for min-distance updates [S1, unofficial].
*   Large triangles cause performance bottlenecks in naive voxelization because the bounding box contains too many voxels to evaluate in a loop [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Measured Performance:** Not given in the sources [S1, unofficial].
*   **Scaling:** Not given in the sources [S1, unofficial].
*   **Strengths:** Works within WebGL constraints (no compute shaders/atomics); handles dense meshes well with small triangles; separates big triangles to avoid excessive voxel evaluation loops [S1, unofficial].
*   **Limitations:** Requires CPU-side triangle splitting; limited to 64 big triangles per pass; 2D texture simulation for 3D data adds complexity [S1, unofficial].
*   **When to use:** Real-time distance field calculation in WebGL environments [S1, unofficial].

## Background
Origin: The method was developed to implement real-time distance field voxelization in WebGL, adapting concepts from the TressFX shader to work around WebGL's lack of compute shaders, storage buffers, and atomic operations [S1, unofficial]. The author notes a discussion with Vicente Lucendo about GPU-based triangle splitting, but ultimately selected CPU splitting to prevent excessive memory consumption and triangle proliferation in meshes with heterogeneous triangle sizes [S1, unofficial].

## Sources
[S1] Voxelization & Distance Fields from Meshes in WebGL, https://www.miaumiau.cat/?p=1457, fetched 2026-10-30 (unofficial)

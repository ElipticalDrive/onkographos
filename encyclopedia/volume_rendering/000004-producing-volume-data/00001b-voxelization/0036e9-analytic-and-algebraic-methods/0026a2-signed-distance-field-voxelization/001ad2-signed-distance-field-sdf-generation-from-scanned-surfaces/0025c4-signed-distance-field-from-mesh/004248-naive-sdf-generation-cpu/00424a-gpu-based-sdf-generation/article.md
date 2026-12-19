# GPU-based SDF Generation

Also called: Compute shader SDF generation, GPU-based Signed Distance Field Generation, SDF generation on GPU

## Overview
GPU-based SDF Generation is a technique to compute Signed Distance Fields (SDFs) for a mesh by uploading triangle vertex data to a texture and calculating distances in a pixel or compute shader, offering significant speedup over CPU-based methods [S1, unofficial]. It solves the performance bottleneck of CPU voxelization by leveraging massive parallelism, enabling real-time or near-real-time SDF updates for animated characters [S1, unofficial]. Unlike [Naive SDF Generation (CPU)](10688-naive-sdf-generation-cpu.md), which processes voxels sequentially or with limited threading, this method maps the distance calculation workload directly to the GPU's parallel cores, reducing generation time from seconds to milliseconds [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A mesh defined by $N$ triangles, where each triangle has 3 vertices. Each vertex has a 3D position $(x, y, z)$ [S1, unofficial].
- Output: A 3D texture (volume) of resolution $R_x \times R_y \times R_z$, where each voxel stores the signed distance to the mesh surface [S1, unofficial].

**Data Structures:**
1. **Triangle Texture:** A 2D texture storing vertex positions [S1, unofficial].
   - Size: The texture width $W$ and height $H$ must accommodate $3N$ vertices [S1, unofficial].
   - Layout: Vertices are stored sequentially. For triangle $i$, vertices $3i, 3i+1, 3i+2$ are stored in consecutive texture elements [S1, unofficial].
   - Format: Typically `RGBA32F` or `RGB32F` to store 3D coordinates [G].
   - Constraint: The texture width $W$ is limited by the GPU's maximum texture dimension (e.g., 16384 for D3D11) [S1, unofficial]. If $3N > W \times H_{max}$, the data must be wrapped across multiple textures or a larger height is used, limited by $W \times H \ge 3N$ [S1, unofficial].
2. **Output Render Target:** A 3D texture or a series of 2D slices representing the SDF volume [S1, unofficial].

**Numbered Steps:**
1. **Prepare Triangle Data:** Collect all vertex positions from the mesh [S1, unofficial].
2. **Upload to Texture:** Create a 2D texture with sufficient capacity to hold $3N$ vertices. Upload the vertex positions into this texture [S1, unofficial]. Precomputing edge vectors or normals is not recommended because GPUs take longer to read texture data than to compute simple formulas [S1, unofficial].
3. **Setup Render Target:** Create a render target with the appropriate output size for the SDF volume [S1, unofficial].
4. **Dispatch Shader:** Execute a pixel shader or compute shader for each voxel in the output volume [S1, unofficial].
5. **Calculate Distance:** For each voxel at position $\mathbf{p}$:
   - Read the triangle data from the texture and find the smallest distance to the triangles [S1, unofficial].
   - For each triangle with vertices $\mathbf{v}_0, \mathbf{v}_1, \mathbf{v}_2$, calculate the distance from $\mathbf{p}$ to the triangle [S1, unofficial].
   - Keep track of the minimum distance found so far [S1, unofficial].
6. **Determine Sign:** Determine the sign of the distance (inside/outside) [S1, unofficial].
   - *Initial Approach:* The author initially attempted to determine the sign by comparing the distance to neighbors, but this failed because faulty areas could cover more than one pixel's width [S1, unofficial].
   - *Robust Approach:* Cast a ray from the sample point $\mathbf{p}$ in a fixed direction (e.g., upwards) and count intersections with all triangles [S1, unofficial]. If the number of intersections is even, the point is outside (positive distance); if odd, it is inside (negative distance) [S1, unofficial]. The Müller-Trombose algorithm is used for intersection testing [S1, unofficial].
7. **Store Result:** Write the computed distance to the render target [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_sdf(p, num_triangles, triangle_data):
    min_dist = float('inf')
    num_intersections = 0
    ray_direction = (0.0, 1.0, 0.0)  # Upwards direction [S1, unofficial]

    for i in range(num_triangles):
        v0 = triangle_data[i * 3]
        v1 = triangle_data[i * 3 + 1]
        v2 = triangle_data[i * 3 + 2]

        dist = distance_point_to_triangle(p, v0, v1, v2)
        if dist < min_dist:
            min_dist = dist

        if ray_intersects_triangle(p, ray_direction, v0, v1, v2):
            num_intersections += 1

    sign = 1.0 if num_intersections % 2 == 0 else -1.0
    return sign * min_dist

def distance_point_to_triangle(p, v0, v1, v2):
    # Standard point-to-triangle distance algorithm [G]
    e1 = (v1[0]-v0[0], v1[1]-v0[1], v1[2]-v0[2])
    e2 = (v2[0]-v0[0], v2[1]-v0[1], v2[2]-v0[2])
    d = (p[0]-v0[0], p[1]-v0[1], p[2]-v0[2])
    a = e1[0]*e1[0] + e1[1]*e1[1] + e1[2]*e1[2]
    b = e1[0]*e2[0] + e1[1]*e2[1] + e1[2]*e2[2]
    c = e2[0]*e2[0] + e2[1]*e2[1] + e2[2]*e2[2]
    d1 = e1[0]*d[0] + e1[1]*d[1] + e1[2]*d[2]
    d2 = e2[0]*d[0] + e2[1]*d[1] + e2[2]*d[2]
    denom = a*c - b*b
    if denom == 0.0:
        return float('inf')
    u = (b*c - d2*b) / denom
    v = (a*d2 - b*d1) / denom
    if u < 0.0 or v < 0.0 or u + v > 1.0:
        dist_v0 = (p[0]-v0[0])**2 + (p[1]-v0[1])**2 + (p[2]-v0[2])**2
        dist_v1 = (p[0]-v1[0])**2 + (p[1]-v1[1])**2 + (p[2]-v1[2])**2
        dist_v2 = (p[0]-v2[0])**2 + (p[1]-v2[1])**2 + (p[2]-v2[2])**2
        return min(dist_v0, dist_v1, dist_v2) ** 0.5
    closest = (v0[0]+u*e1[0]+v*e2[0], v0[1]+u*e1[1]+v*e2[1], v0[2]+u*e1[2]+v*e2[2])
    return ((p[0]-closest[0])**2 + (p[1]-closest[1])**2 + (p[2]-closest[2])**2) ** 0.5

def ray_intersects_triangle(ray_origin, ray_direction, v0, v1, v2):
    # Möller-Trumbore intersection algorithm [G]
    eps = 1e-8
    e1 = (v1[0]-v0[0], v1[1]-v0[1], v1[2]-v0[2])
    e2 = (v2[0]-v0[0], v2[1]-v0[1], v2[2]-v0[2])
    h = (ray_direction[1]*e2[2]-ray_direction[2]*e2[1], ray_direction[2]*e2[0]-ray_direction[0]*e2[2], ray_direction[0]*e2[1]-ray_direction[1]*e2[0])
    a = e1[0]*h[0] + e1[1]*h[1] + e1[2]*h[2]
    if -eps < a < eps:
        return False
    f = 1.0 / a
    s = (ray_origin[0]-v0[0], ray_origin[1]-v0[1], ray_origin[2]-v0[2])
    u = f * (s[0]*h[0] + s[1]*h[1] + s[2]*h[2])
    if u < 0.0 or u > 1.0:
        return False
    q = (s[1]*e2[2]-s[2]*e2[1], s[2]*e2[0]-s[0]*e2[2], s[0]*e2[1]-s[1]*e2[0])
    v = f * (ray_direction[0]*q[0] + ray_direction[1]*q[1] + ray_direction[2]*q[2])
    if v < 0.0 or u + v > 1.0:
        return False
    t = f * (e1[0]*q[0] + e1[1]*q[1] + e1[2]*q[2])
    return t > eps
```

**Parameters:**
- **Max Triangles:** Limited by the texture size. For a maximum texture width of 16384 (D3D11 limit), the maximum number of triangles is approximately $16384 \times 16384 / 3 \approx 89.5$ million [S1, unofficial].
- **Texture Width Limit:** 16384 pixels (D3D11) [S1, unofficial]. If the required width exceeds this, the data must be wrapped to a new line (increasing height) [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Sign Flipping Artifacts:** Pixels may have incorrect signs if the closest vertex is shared by triangles with different normal directions, leading to an incorrect sign choice based on local proximity [S1, unofficial].
- **Neighbor Comparison Failure:** Comparing SDF values to neighbors to fix signs is unreliable because faulty areas can span multiple pixels [S1, unofficial].
- **Performance Bottleneck:** The limiting factor may be copying the texture and setting up render targets rather than the computation itself, especially for smaller resolutions [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources. [G]
- **Memory Complexity:** Not given in the sources. [G]
- **Measured Performance:**
  - For a 50x50x50 SDF of a tiger model: GPU generation took 2ms, while CPU generation with 4 threads took 60610ms [S1, unofficial].
  - For a 100x100x100 SDF: GPU generation took 5ms [S1, unofficial].
- **Strengths:** Extremely fast generation times compared to CPU methods, enabling real-time updates for animated characters [S1, unofficial].
- **Limitations:** Limited by GPU texture size constraints (max ~89.5 million triangles for D3D11) [S1, unofficial]. Sign determination can be complex and may require ray casting, adding computational overhead. Artifacts may occur if sign determination is not robust [S1, unofficial].
- **When to Use:** When real-time or near-real-time SDF generation is required, or when the mesh is too large for efficient CPU processing [S1, unofficial].
- **When Not to Use:** Not given in the sources. [G]

## Background
This method was described in a blog post by kosmonaut [S1, unofficial]. The author initially attempted CPU-based SDF generation but found it too slow. After realizing that computing the texture on the GPU is trivial, they implemented this method, achieving significant speedups [S1, unofficial]. The approach was developed as part of a journey to render SDFs, with the goal of enabling real-time updates for animated characters [S1, unofficial].

## Sources
[S1] Signed Distance Field Rendering Journey pt.1 – kosmonaut's blog, https://kosmonautblog.wordpress.com/2017/05/01/signed-distance-field-rendering-journey-pt-1/, fetched 2026-10-29 (unofficial)

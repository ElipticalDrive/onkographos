# GPU Voxelization via Projection and Bitmasking

Also called: hpsoar/voxelizer

## Overview
This method converts a triangle mesh into a 3D voxel grid on the GPU by rasterizing triangles into a bitmask representation [S1, unofficial]. It projects triangles onto 2D planes, tests voxel occupancy against triangle edges using plane equations, and updates a 32-bit integer bitmask per voxel to represent occupancy along the depth axis (Z) [S1, unofficial]. It is distinguished from its sibling [GPU Mesh Voxelization via Plane/Projection Tests](6744-gpu-mesh-voxelization-via-plane-projection-tests.md) by using a compact bitmask per voxel to store depth occupancy, reducing memory usage compared to storing a boolean or float per voxel, which is efficient for sparse or thin geometry [S1, unofficial].

## How it works
**Inputs:**
- Triangle mesh vertices (`vertices`): array of floats [S1, unofficial].
- Triangle mesh indices (`triangles`): array of integers [S1, unofficial].
- Voxel grid parameters:
  - `bbox0`: minimum bounds of the voxel grid (float[3]) [S1, unofficial].
  - `delta`: voxel size (float[3]) [S1, unofficial].
  - `inv_delta`: inverse voxel size (float[3]) [S1, unofficial].
  - `stride`: stride for accessing voxels in memory (int[3]) [S1, unofficial].
  - `vols`: pointer to the voxel grid array (int*) [S1, unofficial].

**Outputs:**
- `vols`: array of integers representing the voxel grid. Each voxel is a 32-bit integer. The bitmask represents occupancy along the Z-axis [S1, unofficial].

**Data Structures:**
- `vols`: `int*` array. The layout is linearized 3D. Access to a voxel is calculated using the `VolPtr` helper: `vols + int_begin * stride[Z] + start[Y] * stride[Y] + start[X] * stride[X]` [S1, unofficial].
- `tri_bbox0`, `tri_bbox1`: bounding box of the current triangle in world space (float[3]) [S1, unofficial].

**Steps:**

1.  **Compute Triangle Bounding Box:** For each triangle, determine its axis-aligned bounding box in world space, `tri_bbox0` and `tri_bbox1` [S1, unofficial].

2.  **Map to Voxel Indices:** Calculate the voxel grid range $[start, end]$ for the triangle using the inverse voxel size [S1, unofficial].
    $$ start[i] = (tri\_bbox0[i] - bbox0[i]) \times inv\_delta[i] $$
    $$ end[i] = (tri\_bbox1[i] - bbox0[i]) \times inv\_delta[i] $$
    where $i \in \{X, Y, Z\}$ [S1, unofficial].

3.  **Calculate Integer and Bit Indices:** Determine the range of 32-bit integer blocks along the Z-axis [S1, unofficial].
    $$ int\_begin = \lfloor start[Z] \rfloor \gg 5 $$
    $$ bit\_begin = \lfloor start[Z] \rfloor \ \& \ 31 $$
    $$ int\_end = \lfloor end[Z] \rfloor \gg 5 $$
    $$ bit\_end = \lfloor end[Z] \rfloor \ \& \ 31 $$
    The source code casts the float indices to integers before applying bitwise shifts [S1, unofficial].

4.  **Preprocess for Optimization:** Determine the primary axis (X, Y, or Z) for optimization based on the bounding box dimensions [S1, unofficial].
    - If $start[X] == end[X]$, the triangle is degenerate in X [S1, unofficial].
    - If $start[Y] == end[Y]$, the triangle is degenerate in Y [S1, unofficial].
    - If $start[Z] == end[Z]$, the triangle is degenerate in Z [S1, unofficial].
    The preprocessing logic sets an `axis` flag and handles degenerate cases by setting bits directly or returning early [S1, unofficial].

5.  **Iterate 2D Range:** If not degenerate, iterate over the 2D range perpendicular to the primary axis [S1, unofficial]. For a standard case, this involves iterating over $x$ and $y$ within $[start[X], end[X]]$ and $[start[Y], end[Y]]$ [S1, unofficial].

6.  **Projection Test:** For each voxel $(x, y)$ in the 2D range, perform a projection test to determine if the voxel's column intersects the triangle's projection on the XY plane [S1, unofficial].
    - Compute edge vectors: $e_0 = v_1 - v_0$, $e_1 = v_2 - v_1$, $e_2 = v_0 - v_2$ [S1, unofficial].
    - Compute plane distances for the triangle normal $n$ and edges [S1, unofficial].
    - The projection test checks if the point $(x, y)$ is inside the triangle's 2D projection [S1, unofficial]. This is done by evaluating the plane equation for each edge [S1, unofficial].
    - Specifically, the code computes `n_d_xy` for each edge, which represents the plane equation parameters for the projection [S1, unofficial].
    - If the projection test fails, skip this voxel [S1, unofficial].

7.  **Compute Bitmask:** If the voxel is inside the triangle's projection, compute the bitmask of occupied voxels along the depth axis (Z) [S1, unofficial].
    - Iterate $z$ from $start[Z]$ to $end[Z]$ [S1, unofficial].
    - For each $z$, check if the point $p = (x, y, z)$ is inside the triangle in 3D [S1, unofficial].
    - The condition is: $(n \cdot p + d_1) \times (n \cdot p + d_2) \le 0$, where $d_1$ and $d_2$ are distances computed from the triangle vertices and normal [S1, unofficial].
    - Additionally, perform projection tests on the YZ and ZX planes to ensure the point is within the triangle's extent in all dimensions [S1, unofficial].
    - If the point is inside, set the $z$-th bit in the bitmask [S1, unofficial].

8.  **Atomic Update:** Atomically OR the computed bitmask into the voxel's integer in the `vols` array [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
X, Y, Z = 0, 1, 2

def dot3(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def compute_plane_d(v, delta, x, y, z, n_d_xy):
    n_d_xy[z] = -(n_d_xy[x]*v[x] + n_d_xy[y]*v[y])
    tmp = delta[x] * n_d_xy[x]
    if tmp > 0: n_d_xy[z] += tmp
    tmp = delta[y] * n_d_xy[y]
    if tmp > 0: n_d_xy[z] += tmp

def compute_plane_n_d(v, e, x, y, z, n_z, delta, n_d_xy):
    if n_z < 0:
        n_d_xy[x] = e[y]
        n_d_xy[y] = -e[x]
    else:
        n_d_xy[x] = -e[y]
        n_d_xy[y] = e[x]
    compute_plane_d(v, delta, x, y, z, n_d_xy)

def projection_test(p, x, y, z, n_d_xy):
    return n_d_xy[x]*p[x] + n_d_xy[y]*p[y] + n_d_xy[z] >= 0

def VolPtr(vols, start, stride, int_begin):
    return vols + int_begin * stride[Z] + start[Y] * stride[Y] + start[X] * stride[X]

def process_range(begin, end, p, x, y, z, delta_z, n, d1, d2, n_d_xy, n_d_yz, n_d_zx):
    bits = 0
    for i in range(begin, end):
        p[z] += delta_z
        n_dot_p = dot3(n, p)
        if (n_dot_p + d1) * (n_dot_p + d2) > 0:
            continue
        if projection_test(p, Y, Z, X, n_d_yz) and projection_test(p, Z, X, Y, n_d_zx):
            bits |= (1 << i)
    return bits

def voxelize_kernel(tri_idx, vertices, triangles, N, tri_bbox0, tri_bbox1, bbox0, delta, inv_delta, stride, vols):
    # Extract vertices
    v0 = vertices[3*triangles[tri_idx]:3*triangles[tri_idx]+3]
    v1 = vertices[3*triangles[tri_idx+N]:3*triangles[tri_idx+N]+3]
    v2 = vertices[3*triangles[tri_idx+2*N]:3*triangles[tri_idx+2*N]+3]

    # Edges
    e0 = [v1[i]-v0[i] for i in range(3)]
    e1 = [v2[i]-v1[i] for i in range(3)]
    e2 = [v0[i]-v2[i] for i in range(3)]
    edges = [e0, e1, e2]

    # Normal
    n = [e0[1]*e1[2]-e0[2]*e1[1], e0[2]*e1[0]-e0[0]*e1[2], e0[0]*e1[1]-e0[1]*e1[0]]

    # Bounds
    start = [(tri_bbox0[i] - bbox0[i]) * inv_delta[i] for i in range(3)]
    end = [(tri_bbox1[i] - bbox0[i]) * inv_delta[i] for i in range(3)]

    int_begin = int(start[Z]) >> 5
    bit_begin = int(start[Z]) & 31
    int_end = int(end[Z]) >> 5
    bit_end = int(end[Z]) & 31

    # Preprocess degenerate cases
    axis = -1
    flag = 0
    if start[X] == end[X]:
        flag += 1; axis = X
    if start[Y] == end[Y]:
        if flag > 0:
            vol_ptr = VolPtr(vols, start, stride, int_begin)
            bits = 0xffffffff if bit_end == 31 else (1 << (bit_end + 1)) - 1
            bits <<= bit_begin
            vol_ptr[0] |= bits
            return
        flag += 1; axis = Y
    if start[Z] == end[Z]:
        if flag > 0:
            bits = 1 << bit_begin
            vol = VolPtr(vols, start, stride, int_begin)
            other_axis = 1 - axis
            for i in range(int(start[other_axis]), int(end[other_axis]) + 1):
                vol[0] |= bits
                vol += stride[other_axis]
            return
        flag += 1; axis = Z

    # Plane distances
    c = [delta[i] if n[i] > 0 else 0 for i in range(3)]
    d1 = dot3(n, [c[i] - v0[i] for i in range(3)])
    d2 = dot3(n, [delta[i] - c[i] - v0[i] for i in range(3)])

    # Precompute plane equations for XY, YZ, ZX projections
    n_d_xy = [[0.0]*3 for _ in range(3)]
    n_d_yz = [[0.0]*3 for _ in range(3)]
    n_d_zx = [[0.0]*3 for _ in range(3)]
    for i in range(3):
        compute_plane_n_d(v0, edges[i], X, Y, Z, n[Z], delta, n_d_xy[i])
        compute_plane_n_d(v0, edges[i], Y, Z, X, n[X], delta, n_d_yz[i])
        compute_plane_n_d(v0, edges[i], Z, X, Y, n[Y], delta, n_d_zx[i])

    # Iterate 2D range
    for x in range(int(start[X]), int(end[X]) + 1):
        for y in range(int(start[Y]), int(end[Y]) + 1):
            p = [x * delta[X] + bbox0[X], y * delta[Y] + bbox0[Y], 0.0]
            inside = True
            for i in range(3):
                if not projection_test(p, X, Y, Z, n_d_xy[i]):
                    inside = False; break
            if not inside: continue

            p_start = [x * delta[X] + bbox0[X], y * delta[Y] + bbox0[Y], start[Z] * delta[Z] + bbox0[Z]]
            vol_ptr = VolPtr(vols, start, stride, int_begin)

            if int_begin == int_end:
                bits = process_range(bit_begin, bit_end + 1, p_start, X, Y, Z, delta[Z], n, d1, d2, n_d_xy, n_d_yz, n_d_zx)
                vol_ptr[0] |= bits
            else:
                # First block
                bits = process_range(bit_begin, 32, p_start, X, Y, Z, delta[Z], n, d1, d2, n_d_xy, n_d_yz, n_d_zx)
                vol_ptr[0] |= bits
                # Middle blocks
                for i in range(int_begin + 1, int_end):
                    vol_ptr += stride[Z]
                    vol_ptr[0] |= 0xffffffff
                # Last block
                vol_ptr += stride[Z]
                bits = process_range(0, bit_end + 1, p_start, X, Y, Z, delta[Z], n, d1, d2, n_d_xy, n_d_yz, n_d_zx)
                vol_ptr[0] |= bits
```

**Edge Cases and Pitfalls:**
- When `int_begin == int_end`, the triangle spans only one integer block along Z. The bit range is restricted to `[bit_begin, bit_end]` [S1, unofficial].
- When `int_begin != int_end`, the first block uses `[bit_begin, 31]`, middle blocks use `[0, 31]`, and the last block uses `[0, bit_end]` [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** Not given in the sources.
- **Scaling:** Not given in the sources.
- **Strengths:** Efficient for sparse or thin geometry due to bitmask representation. Reduces memory usage compared to storing a boolean or float per voxel [S1, unofficial].
- **Limitations:** Limited to 32 voxels per column due to 32-bit integer bitmask [S1, unofficial].
- **When to use:** Sparse meshes, thin geometry, real-time voxelization on GPU [S1, unofficial].
- **When not to use:** Not given in the sources.

## Background
This method is implemented in the `hpsoar/voxelizer` repository [S1, unofficial]. It is a GPU-based technique that rasterizes triangles into a 3D voxel grid. The method is designed for efficiency on modern GPUs, leveraging atomic operations and bitmasking to reduce memory bandwidth and storage requirements [S1, unofficial].

## Sources
[S1] hpsoar/voxelizer, https://github.com/hpsoar/voxelizer, fetched 2026-10-26 (unofficial)

# R3D Polytope Splitting and Moment Reduction

Also called: SPLITPOLYTOPE, voxel moment accumulation [S2, unofficial]

## Overview
R3D Polytope Splitting and Moment Reduction is a voxelization technique that computes exact coordinate moments of the intersection between a 3D polytope and a Cartesian grid by recursively splitting the polytope along grid axes until it fits within a single voxel, then reducing the polytope's moments to that voxel [S2, unofficial]. It builds on [Analytic Moment Voxelization](3307-analytic-moment-voxelization.md) by providing the specific geometric splitting and moment accumulation logic required to handle arbitrary convex polyhedra [S2, unofficial]. It differs from [Polynomial Field Integration via Coordinate Moments](3791-polynomial-field-integration-via-coordinate-moments.md) by focusing on the spatial decomposition of the domain (voxels) rather than the integration of a field over a fixed domain [G].

## How it works
### Inputs and Outputs
**Inputs:**
- `poly`: A convex 3D polytope defined by a list of vertices and their connectivity [S2, unofficial].
- `moments`: An array to store the computed coordinate moments [S2, unofficial].
- `polyorder`: The highest order of moments to compute [S2, unofficial].
- `dest_grid`: The output grid storing accumulated moments [S2, unofficial].
- `d`: Grid spacing vector $(dx, dy, dz)$ [S2, unofficial].
- `ibox`: The bounding box of the current polytope in voxel coordinates [S2, unofficial].
- `dmax`: The maximum dimension of the bounding box in voxels [S2, unofficial].

**Outputs:**
- `moments`: Filled with the moments of the polytope's intersection with the current voxel [S2, unofficial].
- `dest_grid`: Updated with the moments from the current voxel [S2, unofficial].

### Data Structures
The implementation relies on the following structures [S2, unofficial]:
- `r3d_rvec3`: Contains `x`, `y`, `z` (real coordinates).
- `r3d_dvec3`: Contains `i`, `j`, `k` (integer voxel indices).
- `r3d_plane`: Contains `d` (real plane constant) and `n.xyz` (real normal vector).
- `r3d_vertex`: Contains `pos` (`r3d_rvec3`) and `pnbrs` (array of 3 `r3d_int` neighbor indices).
- `r3d_poly`: Contains `nverts` (`r3d_int`) and `verts` (array of `r3d_vertex`).
`r3d_real` is `double` by default, or `float` if compiled with `-DSINGLE_PRECISION` [S2, unofficial]. `R3D_MAX_VERTS` limits the vertex buffer size (default 512) [S2, unofficial].

### Algorithm Steps
1. **Bounding Box Computation (`r3d_get_ibox`)**:
   Compute the integer bounding box `ibox[2]` for a polytope [S2, unofficial]. Initialize `rbox[0]` to $1.0 \times 10^{30}$ and `rbox[1]` to $-1.0 \times 10^{30}$ for all 3 dimensions [S2, unofficial]. Iterate over all vertices to find min/max coordinates [S2, unofficial]. Compute:
   $$ \text{ibox}[0].\text{ijk}[i] = \lfloor \text{rbox}[0].\text{xyz}[i] / d.\text{xyz}[i] \rfloor $$
   $$ \text{ibox}[1].\text{ijk}[i] = \lceil \text{rbox}[1].\text{xyz}[i] / d.\text{xyz}[i] \rceil $$
   [S2, unofficial]

2. **Clamping (`r3d_clamp_ibox`)**:
   Clamp the polytope's `ibox` to a `clampbox` [S2, unofficial]. If `ibox` is completely outside `clampbox` (i.e., $\text{ibox}[1].\text{ijk}[i] \le \text{clampbox}[0].\text{ijk}[i]$ or $\text{ibox}[0].\text{ijk}[i] \ge \text{clampbox}[1].\text{ijk}[i]$), clear `ibox` and set `poly->nverts = 0` [S2, unofficial]. If $\text{ibox}[0].\text{ijk}[i] < \text{clampbox}[0].\text{ijk}[i]$, add a clipping plane with $d = -\text{clampbox}[0].\text{ijk}[i] \cdot d.\text{xyz}[i]$ and $n.\text{xyz}[i] = 1.0$ [S2, unofficial]. If $\text{ibox}[1].\text{ijk}[i] > \text{clampbox}[1].\text{ijk}[i]$, add a plane with $d = \text{clampbox}[1].\text{ijk}[i] \cdot d.\text{xyz}[i]$ and $n.\text{xyz}[i] = -1.0$ [S2, unofficial]. If planes were added, call `r3d_clip(poly, boxfaces, nboxclip)` [S2, unofficial].

3. **Main Loop (Splitting)**:
   Maintain a stack of polytopes to process [S2, unofficial]. For each polytope on the stack:
   - If `dmax == 1` (single voxel):
     Call `r3d_reduce(&stack[nstack].poly, moments, polyorder)` to compute moments [S2, unofficial].
     Accumulate moments into `dest_grid` using the index macro:
     $$ \text{gind}(ii, jj, kk, mm) = \text{nmom} \cdot ((ii - \text{ibox}[0].i) \cdot \text{gridsz}.j \cdot \text{gridsz}.k + (jj - \text{ibox}[0].j) \cdot \text{gridsz}.k + (kk - \text{ibox}[0].k)) + mm $$
     [S2, unofficial]
   - If `dmax > 1`:
     Split the polytope along the axis `spax` at coordinate $c = d.\text{xyz}[\text{spax}] \cdot (\text{stack}[nstack].\text{ibox}[0].\text{ijk}[\text{spax}] + \text{dmax}/2)$ using `r3d_split_coord` [S2, unofficial]. This produces two child polytopes `children[0]` and `children[1]` [S2, unofficial].
     Update the bounding box indices for the children [S2, unofficial]. Copy the parent `ibox` to both.
     For `children[0]`: subtract $(\text{dmax} - \text{dmax}/2)$ from $\text{children}[0].\text{ibox}[1].\text{ijk}[\text{spax}]$ [S2, unofficial].
     For `children[1]`: add $\text{dmax}/2$ to $\text{children}[1].\text{ibox}[0].\text{ijk}[\text{spax}]$ [S2, unofficial].
     Increment `nstack` by 2 to push children to the stack [S2, unofficial].

4. **Coordinate Splitting (`r3d_split_coord`)**:
   - Calculate signed distances: $\text{sdists}[v] = \text{vertbuffer}[v].\text{pos}.\text{xyz}[\text{ax}] - \text{coord}$ for all vertices [S2, unofficial].
   - Mark $\text{side}[v] = 1$ if $\text{sdists}[v] > 0.0$ [S2, unofficial]. Count `nright`.
   - **Edge Cases**: If `nright == 0`, copy `inpoly` to `outpolys[0]` and set `outpolys[1]->nverts = 0`. If `nright == *nverts`, copy `inpoly` to `outpolys[1]` and set `outpolys[0]->nverts = 0` [S2, unofficial].
   - **Bisecting Edges**: Iterate over all vertices `vcur`. If `side[vcur]` is false, iterate over its 3 neighbors `np`. If neighbor `vnext` has `side[vnext]` true, bisect the edge using linear interpolation to find the intersection point [G]. Add new vertex to buffer, link it to `vcur` and `vnext`, increment `*nverts`. Set `side[*nverts] = 1`. Update neighbor pointers for `vcur` and `vnext` to include the new vertex [S2, unofficial].
   - **Face Traversal**: For each new vertex (`vstart` from `onv` to `*nverts-1`), traverse the face to find new neighbor links. Start at `vcur = vstart`, `vnext = vertbuffer[vcur].pnbrs[0]`. Loop: find `np` such that `vertbuffer[vnext].pnbrs[np] == vcur`. Move `vcur = vnext`. Set `pnext = (np+1)%3`. Set `vnext = vertbuffer[vcur].pnbrs[pnext]`. Continue while `vcur < onv`. Finally, link `vertbuffer[vstart].pnbrs[2] = vcur` and `vertbuffer[vcur].pnbrs[1] = vstart` [S2, unofficial].
   - **Compression**: Iterate `v` from 0 to `onv-1`. Get `cside = side[v]`. Copy `vertbuffer[v]` to `outpolys[cside]->verts[outpolys[cside]->nverts]`. Update `side[v]` to the new index (`outpolys[cside]->nverts`++). Increment `outpolys[cside]->nverts` [S2, unofficial].
   - **Reindexing**: For each vertex `v` in `outpolys[0]`, update its 3 `pnbrs` entries using the `side[]` array: `outpolys[0]->verts[v].pnbrs[np] = side[outpolys[0]->verts[v].pnbrs[np]]`. Do the same for `outpolys[1]` [S2, unofficial].

5. **Moment Reduction (`r3d_reduce`)**:
   Compute the moments of the polytope. This involves decomposing the polytope into tetrahedra and computing the moments for each tetrahedron [S2, unofficial]. The moments for a tetrahedron with vertices $v_0, v_1, v_2, v_3$ are computed using the local volume `locvol` and specific polynomial combinations of vertex coordinates [S2, unofficial]. For example, moments 8, 9, and 10 are computed as [S2, unofficial]:
   $$ \text{moments}[8] += \text{locvol} \cdot 0.05 \cdot (v_2.y \cdot v_0.z + v_2.y \cdot v_1.z + 2 \cdot v_2.y \cdot v_2.z + v_0.y \cdot (2 \cdot v_0.z + v_1.z + v_2.z) + v_1.y \cdot (v_0.z + 2 \cdot v_1.z + v_2.z)) $$
   $$ \text{moments}[9] += \text{locvol} \cdot 0.05 \cdot (v_2.x \cdot v_0.z + v_2.x \cdot v_1.z + 2 \cdot v_2.x \cdot v_2.z + v_0.x \cdot (2 \cdot v_0.z + v_1.z + v_2.z) + v_1.x \cdot (v_0.z + 2 \cdot v_1.z + v_2.z)) $$
   (Other moments follow similar patterns based on the polynomial order) [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class r3d_rvec3:
    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z
    def __getitem__(self, idx):
        return [self.x, self.y, self.z][idx]
    def __sub__(self, other):
        return r3d_rvec3(self.x - other.x, self.y - other.y, self.z - other.z)
    def __add__(self, other):
        return r3d_rvec3(self.x + other.x, self.y + other.y, self.z + other.z)
    def __mul__(self, s):
        return r3d_rvec3(self.x * s, self.y * s, self.z * s)

class r3d_vertex:
    def __init__(self, pos, pnbrs):
        self.pos = pos
        self.pnbrs = pnbrs

def wav(p1, d1, p2, d2):
    # Linear interpolation to find intersection point on the clipping plane [G]
    t = d1 / (d1 - d2)
    return r3d_rvec3(p1.x + t * (p2.x - p1.x), p1.y + t * (p2.y - p1.y), p1.z + t * (p2.z - p1.z))

def r3d_split_coord(inpoly, ax, coord, outpolys):
    nverts = inpoly.nverts
    vertbuffer = inpoly.verts
    side = [0] * nverts
    sdists = [0.0] * nverts

    for v in range(nverts):
        sdists[v] = vertbuffer[v].pos.xyz[ax] - coord
        if sdists[v] > 0.0:
            side[v] = 1

    nright = sum(side)

    if nright == 0:
        outpolys[0].verts = inpoly.verts[:]
        outpolys[0].nverts = inpoly.nverts
        outpolys[1].nverts = 0
        return

    if nright == nverts:
        outpolys[1].verts = inpoly.verts[:]
        outpolys[1].nverts = inpoly.nverts
        outpolys[0].nverts = 0
        return

    onv = nverts
    for vcur in range(nverts):
        if side[vcur] == 0:
            for np in range(3):
                vnext = vertbuffer[vcur].pnbrs[np]
                if side[vnext] == 1:
                    newpos = wav(vertbuffer[vcur].pos, -sdists[vnext], vertbuffer[vnext].pos, sdists[vcur])
                    new_idx = len(vertbuffer)
                    vertbuffer.append(r3d_vertex(pos=newpos, pnbrs=[0, 0, 0]))
                    side.append(1)
                    onv += 1
                    # Link new vertex to vcur and vnext [G]
                    vertbuffer[vcur].pnbrs[np] = new_idx
                    vertbuffer[vnext].pnbrs[0] = new_idx

    for vstart in range(nverts, onv):
        vcur = vstart
        vnext = vertbuffer[vcur].pnbrs[0]
        while vcur < onv:
            for np in range(3):
                if vertbuffer[vnext].pnbrs[np] == vcur:
                    break
            vcur = vnext
            pnext = (np + 1) % 3
            vnext = vertbuffer[vcur].pnbrs[pnext]
        vertbuffer[vstart].pnbrs[2] = vcur
        vertbuffer[vcur].pnbrs[1] = vstart

    outpolys[0].nverts = 0
    outpolys[1].nverts = 0
    for v in range(onv):
        cside = side[v]
        outpolys[cside].verts[outpolys[cside].nverts] = vertbuffer[v]
        side[v] = outpolys[cside].nverts
        outpolys[cside].nverts += 1

    for poly in outpolys:
        for v in range(poly.nverts):
            for np in range(3):
                poly.verts[v].pnbrs[np] = side[poly.verts[v].pnbrs[np]]
```

### Parameters
- `R3D_MAX_VERTS`: Static size array limit for storing vertices of 3D polyhedra. Default value is 512. Configurable via CMake command line: `cmake -DR3D_MAX_VERTS=N ..` [S2, unofficial].
- `SHIFT_POLY`: Boolean CMake option (`-DSHIFT_POLY=True`). Shifts polytopes to the origin to improve accuracy of moment calculations for small polytopes far from the origin. Computationally costly for high-order moments [S2, unofficial].

### Edge Cases and Pitfalls
- If `nright == 0` (polytope entirely on negative side), copy `inpoly` to `outpolys[0]` and set `outpolys[1]->nverts = 0`. If `nright == *nverts` (entirely on positive side), copy `inpoly` to `outpolys[1]` and set `outpolys[0]->nverts = 0` [S2, unofficial].
- Precision issues may arise for small polytopes far from the origin; use `SHIFT_POLY` to mitigate [S2, unofficial].
- The vertex buffer size is limited by `R3D_MAX_VERTS`; ensure this is sufficient for the complexity of the polytopes being processed [S2, unofficial].

## Operating characteristics
- **Time Complexity**: Not given in the sources.
- **Memory Complexity**: Not given in the sources.
- **Measured Performance**: Not given in the sources.
- **Scaling**: Scales with the number of voxels and the complexity of the polytopes [G].
- **Strengths**: Exact computation of moments, geometric robustness [G].
- **Limitations**: High computational cost for high-order moments, especially with `SHIFT_POLY`. Limited by `R3D_MAX_VERTS` [S2, unofficial].
- **When to use**: When exact moment computation is required for volume rendering, particularly for high-quality anti-aliasing [G].
- **When not to use**: When performance is critical and approximate methods are acceptable [G].

## Background
The R3D library was developed by Devon Powell at Stanford University in 2014-2015 [S2, unofficial]. It provides routines for fast, geometrically robust clipping operations and analytic volume/moment computations over convex polyhedra in 3D [S2, unofficial]. It includes a wrapper function for physically conservative voxelization (volume sampling) of tetrahedra to a Cartesian grid [S2, unofficial]. The underlying differentiable voxelization framework was formally published in 2024 [S1].

## Sources
[S1] Differentiable Voxelization of Surface Representations, https://doi.org/10.1145/3799902.3811203, fetched 2026-10-27
[S2] devonmpowell/r3d, https://github.com/devonmpowell/r3d, fetched 2026-10-27 (unofficial)

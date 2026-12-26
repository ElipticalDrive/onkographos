# Analytic Moment Voxelization

Also called: GPU Polyhedral Voxelization with Analytic Moments

## Overview
Analytic Moment Voxelization is a GPU-based technique for converting 3D polyhedra into digital volume representations by computing analytic moments of a polynomial density field over the polyhedron's volume [S1, unofficial]. It uses geometric clipping and simplicial decomposition to derive exact moment integrals, rather than relying on sampling or rasterization [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D polyhedron (`r3d_poly* poly`), a bounding box defined by integer grid indices `ibox[0]` and `ibox[1]`, a voxel size vector `d`, and a polynomial order `polyorder` [S1, unofficial].
*   **Output:** A flattened array `dest_grid` storing the computed moments for each voxel in the bounding box [S1, unofficial].

**Data Structures:**
The implementation uses specific C-style structures defined in the source [S1, unofficial]:
1.  `r3d_poly`: `struct { r3d_vertex verts[R3D_MAX_VERTS]; r3d_int nverts; }` where `R3D_MAX_VERTS = 64`.
2.  `r3d_vertex`: `struct { r3d_int pnbrs[3]; r3d_rvec3 pos; r3d_orientation orient; }`. `pnbrs` stores neighbor indices.
3.  `r3d_rvec3`: `union { struct { r3d_real x, y, z; }; r3d_real xyz[3]; }`. Type is `float` if compiled with `-DSINGLE_PRECISION`, else `double` [S1, unofficial].
4.  `r3d_dvec3`: `union { struct { r3d_int i, j, k; }; r3d_int ijk[3]; }`. Type is `int32_t`.
5.  `r3d_plane`: `struct { r3d_rvec3 n; r3d_real d; }`. `n` is a unit-length normal vector, `d` is signed perpendicular distance to the origin [S1, unofficial].
6.  `r3d_orientation`: `struct { r3d_real fdist[4]; unsigned char fflags; }`. `fdist` stores signed distances to clip planes, `fflags` stores bit flags for inside (1) or outside (0) [S1, unofficial].

**Moment Ordering and Count:**
The moments are stored in row-major order corresponding to monomials $x^a y^b z^c$ where $a+b+c \le polyorder$ [S1, unofficial]. The total number of moments $M$ is:
$$ M = \frac{(polyorder+1)(polyorder+2)(polyorder+3)}{6} $$
The ordering sequence begins: $1, x, y, z, x^2, xy, xz, y^2, yz, z^2, x^3, x^2y, \dots$ [S1, unofficial].

**Algorithm Steps:**
1.  **Validation:** Check if the polyhedron is valid using `r3d_is_good`. This requires the vertex graph to be 3-vertex-connected (Steinitz' theorem) [S1, unofficial]. This check runs in $O(n_{verts}^2)$ time [S1, unofficial].
2.  **Initialization:** Initialize the `r3d_poly` structure with the input vertices [S1, unofficial].
3.  **Bounding Box Traversal:** Iterate over every voxel grid index $(i, j, k)$ within `ibox[0]` to `ibox[1]` [S1, unofficial].
4.  **Vertex Flagging:** For the current voxel, compute signed distances from each polyhedron vertex to the voxel's six faces and set orientation flags (`fflags`) based on whether vertices lie inside or outside each face [S1, unofficial].
5.  **Geometric Clipping:** Iteratively clip the polyhedron against the active faces of the voxel [S1, unofficial]. Identify the first face `f` where all vertices are outside (`andcmp & (1 << f)` is true) [S1, unofficial]. Traverse the vertex ring. For each edge `(vprev, vcur)`: If one vertex is outside the current face and the other is inside, compute the intersection point [S1, unofficial]. The intersection point `P` is calculated using a weighted average of the perpendicular distances to the plane:
    $$ P = \frac{-dist_{prev} \cdot pos_{cur} + dist_{cur} \cdot pos_{prev}}{dist_{cur} - dist_{prev}} $$
    where $dist_{prev}$ and $dist_{cur}$ are the signed distances of the previous and current vertices to the clipping plane [S1, unofficial]. Insert the new vertex into the vertex buffer, updating neighbor links (`pnbrs`) to maintain the doubly-linked ring structure [S1, unofficial]. Update the orientation flags (`fflags`) and distances (`fdist`) for the new vertex against remaining clip planes [S1, unofficial]. Advance to the next active face [S1, unofficial].
6.  **Simplicial Decomposition:** Decompose the clipped polyhedron into tetrahedra [S1, unofficial].
7.  **Moment Integration:** For each tetrahedron, compute the analytic moments of the polynomial density field over its volume [S1, unofficial].
8.  **Reduction:** Aggregate the moments from the tetrahedral contributions into the final voxel grid using `cur3d_reduce` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def r3d_voxelize(poly, ibox, dest_grid, d, polyorder):
    M = (polyorder + 1) * (polyorder + 2) * (polyorder + 3) // 6
    if not r3d_is_good(poly):
        raise ValueError("Polyhedron is not 3-vertex-connected")

    for i in range(ibox[0].i, ibox[1].i):
        for j in range(ibox[0].j, ibox[1].j):
            for k in range(ibox[0].k, ibox[1].k):
                voxel_moments = [0.0] * M
                temp_poly = copy_poly(poly)
                
                # Compute signed distances and flags for vertices against voxel planes
                compute_vertex_flags(temp_poly, i, j, k, d)
                
                # Clip against active faces
                clip_poly(temp_poly)
                
                if temp_poly.nverts > 0:
                    # The sources do not provide the explicit simplicial decomposition logic.
                    tetrahedra = decompose_into_tetrahedra(temp_poly)
                    for tet in tetrahedra:
                        # The sources do not provide the explicit analytic integration formulas for monomials over a tetrahedron.
                        tet_moments = compute_tet_moments(tet, polyorder)
                        for m in range(M):
                            voxel_moments[m] += tet_moments[m]
                
                voxel_idx = get_voxel_index(i, j, k, ibox[0], ibox[1])
                dest_grid[voxel_idx * M : (voxel_idx + 1) * M] = voxel_moments

def compute_vertex_flags(poly, i, j, k, d):
    # Computes distances to voxel faces and sets fflags
    for v in range(poly.nverts):
        pos = poly.verts[v].pos
        # Voxel faces at (i,j,k) with size d
        faces = [
            (1, 0, 0, -(i)*d.x), (0, 1, 0, -(j)*d.y), (0, 0, 1, -(k)*d.z),
            (-1, 0, 0, (i+1)*d.x), (0, -1, 0, (j+1)*d.y), (0, 0, -1, (k+1)*d.z)
        ]
        poly.verts[v].orient.fflags = 0
        for f_idx, (nx, ny, nz, dist_offset) in enumerate(faces):
            dist = nx*pos.x + ny*pos.y + nz*pos.z + dist_offset
            poly.verts[v].orient.fdist[f_idx] = dist
            if dist > 0.0:
                poly.verts[v].orient.fflags |= (1 << f_idx)

def clip_poly(poly):
    # Determine active faces: a face is active if all vertices are outside it
    active_faces = [0, 1, 2, 3, 4, 5]
    andcmp = 0x3F
    f = 0
    while f < len(active_faces):
        fmask = 1 << active_faces[f]
        all_outside = all(poly.verts[v].orient.fflags & fmask for v in range(poly.nverts))
        if all_outside:
            andcmp &= ~fmask
        f += 1

    f = 0
    while (andcmp & (1 << f)) and f < len(active_faces):
        f += 1
    if f >= len(active_faces):
        return

    fmask = 1 << f
    new_verts = []
    prevnewvert = -1
    vprev = poly.verts[poly.nverts - 1]
    
    for vcur_idx in range(poly.nverts):
        vcur = poly.verts[vcur_idx]
        vcur_out = bool(vcur.orient.fflags & fmask)
        vprev_out = bool(vprev.orient.fflags & fmask)
        
        if not vcur_out:
            new_verts.append(vcur)
            
        if vcur_out != vprev_out:
            dist_prev = vprev.orient.fdist[f]
            dist_cur = vcur.orient.fdist[f]
            new_pos = (dist_cur * vprev.pos - dist_prev * vcur.pos) / (dist_cur - dist_prev)
            new_vert = R3DVertex(pos=new_pos, pnbrs=[0,0,0], orient=[0.0]*6, fflags=0)
            
            # Update neighbor links
            for np in range(3):
                if vcur.pnbrs[np] == vprev:
                    break
            vcur.pnbrs[np] = len(new_verts)
            new_vert.pnbrs[0] = vcur_idx
            if prevnewvert != -1:
                new_vert.pnbrs[2] = prevnewvert
                new_verts[prevnewvert].pnbrs[1] = len(new_verts)
            new_verts.append(new_vert)
            prevnewvert = len(new_verts) - 1
        vprev = vcur

    poly.verts = new_verts
    poly.nverts = len(new_verts)

def get_voxel_index(i, j, k, ibox_min, ibox_max):
    dx = ibox_max.i - ibox_min.i
    dy = ibox_max.j - ibox_min.j
    return (i - ibox_min.i) + (j - ibox_min.j) * dx + (k - ibox_min.k) * dx * dy

def decompose_into_tetrahedra(poly):
    # The sources do not provide the explicit simplicial decomposition logic.
    return []

def compute_tet_moments(tet, polyorder):
    # The sources do not provide the explicit analytic integration formulas for monomials over a tetrahedron.
    return [0.0] * ((polyorder + 1) * (polyorder + 2) * (polyorder + 3) // 6)
```

**Parameters:**
*   `polyorder`: Order of the polynomial density field. 0 for constant (1 moment), 1 for linear (4 moments), 2 for quadratic (10 moments) [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Buffer Size:** The `dest_grid` buffer must be at least `(ibox[1].i-ibox[0].i)*(ibox[1].j-ibox[0].j)*(ibox[1].k-ibox[0].k)*R3D_NUM_MOMENTS(polyorder)` in size [S1, unofficial].
*   **Validity:** Polyhedron vertices must form a 3-vertex-connected graph for `r3d_is_good` to pass [S1, unofficial].
*   **Precision:** The type of `r3d_real` depends on compilation flags (`-DSINGLE_PRECISION` for float, else double) [S1, unofficial].

## Subtopics

### [Polynomial Field Integration via Coordinate Moments](3791-polynomial-field-integration-via-coordinate-moments.md)
Computes integrals of scalar or vector fields over voxels by precomputing geometric coordinate moments and combining them with field polynomial coefficients. It decouples geometric complexity from field definition, allowing multiple fields to be integrated over the same clipped geometry without re-traversing clipping logic. Choose this when integrating many different fields over identical voxelized domains.

### [R3D Polytope Splitting and Moment Reduction](3809-r3d-polytope-splitting-and-moment-reduction.md)
Recursively splits 3D polytopes along grid axes until they fit within a single voxel, then reduces the polytope's moments to that voxel. It builds on Analytic Moment Voxelization by providing the specific geometric splitting and moment accumulation logic for arbitrary convex polyhedra. Choose this when handling complex spatial decomposition rather than fixed-domain field integration.

## Operating characteristics
*   **Time Complexity:** The validation step `r3d_is_good` runs in $O(n_{verts}^2)$ time [S1, unofficial].
*   **Memory Complexity:** Requires storage for the polyhedron vertices (up to 64) and the output grid [S1, unofficial]. The output grid size scales with the bounding box volume and the number of moments $M$ [S1, unofficial].
*   **Performance:** Implemented on GPU using CUDA, leveraging parallel processing for voxel-wise clipping and integration [S1, unofficial].
*   **Strengths:** Provides exact analytic moments for polynomial fields; handles arbitrary convex polyhedra; deterministic results [S1, unofficial].
*   **Limitations:** Requires 3-vertex-connected polyhedra; complexity increases with polynomial order; clipping logic can be intricate for complex geometries [S1, unofficial].
*   **Usage:** Used in `mainVoxel.py` to process Gadget files (SPH simulation data) [S1, unofficial].

## Background
The method is part of the R3D (Real-time Ray Tracing for Volumetric Data) library, developed by Los Alamos National Laboratory (LANL) [S1, unofficial]. The code was prepared by Devon Powell on 31 August 2015 [S1, unofficial]. It is designed for high-performance voxelization of volumetric data, particularly for scientific simulations like SPH (Smoothed Particle Hydrodynamics) [S1, unofficial].

## Sources
[S1] PabloRS89/Voxelization_GPU, https://github.com/PabloRS89/Voxelization_GPU, fetched 2026-10-26 (unofficial)

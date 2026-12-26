# Platonic Solid Voxelization

Also called: Analytic Platonic Solid Voxelization, Inside-Outside Test for Regular Polyhedra, Polyhedron Voxelization

## Overview
Platonic Solid Voxelization generates a 3D binary voxel array representing the interior of regular platonic solids (tetrahedron, cube, octahedron, dodecahedron, and icosahedron) [S1, unofficial]. It outputs a 3D array where the voxel value is 1 if inside the polyhedron and 0 otherwise [S1, unofficial]. Unlike [Analytic Tetrahedron Voxelization](3724-analytic-tetrahedron-voxelization.md), which computes conservative moments for arbitrary tetrahedra, this method outputs a simple binary mask for specific regular polyhedra [S1, unofficial].

## How it works
**Inputs:**
- `poly`: Symbol or integer identifying the solid (`:tetra`, `:cubic`, `:octa`, `:dodeca`, `:icosa` or 4, 6, 8, 12, 20) [S1, unofficial].
- `voxel`: A 3D array of size $N \times N \times N$. Must be cubic [S1, unofficial].
- `radius`: Float in $[0, 1]$. The radius of the circumscribed sphere relative to the array size $N$ [S1, unofficial].
- `translation`: 3D vector in $[-0.5, 0.5]^3$ [S1, unofficial].
- `axis`: 3×3 matrix where each row is a 3D rotation axis vector [S1, unofficial].
- `angle`: Vector of rotation angles in radians [S1, unofficial].

**Outputs:**
- `voxel`: 3D array where `voxel[x,y,z] = 1` if the voxel center is inside the polyhedron, `0` otherwise [S1, unofficial].

**Data Structures:**
- **Vertices**: Matrix of size $3 \times V$. Columns are vertices $(x,y,z)$. $V$ is 4, 8, 6, 20, or 12 [S1, unofficial].
- **Faces**: Matrix of size $F \times FV$. Columns are faces. Rows are 1-based vertex indices. $FV$ is 3, 4, or 5 [S1, unofficial].

**Steps:**
1. **Initialize Rotation Matrix**: Set `rmtx` to the $3 \times 3$ identity matrix [S1, unofficial]. For each index `idx` in `angle`, multiply `rmtx` by the rotation matrix for `axis[idx, :]` and `angle[idx]` [S1, unofficial].
2. **Assert Constraints**: Verify `radius` $\in [0, 1]$, `translation` $\in [-0.5, 0.5]^3$, and `voxel` dimensions are equal ($N \times N \times N$) [S1, unofficial].
3. **Scale Parameters**: Calculate `radius_N = radius * N` and `translation_N = translation * N` [S1, unofficial].
4. **Retrieve Geometry**: Call the shape function for `poly` with `radius_N` [S1, unofficial]. This returns `vertices` ($3 \times V$) and `faces` ($F \times FV$) [S1, unofficial].
5. **Rotate Vertices**: Compute `vertices_rot = rmtx @ vertices` [S1, unofficial].
6. **Initialize Voxel Array**: Fill `voxel` with `1` [S1, unofficial].
7. **Voxel Loop**: Iterate $x_1, x_2, x_3$ from 1 to $N$ [S1, unofficial].
    - Calculate real-world coordinates:
      $$x_{1r} = x_1 - 1 - \lfloor N/2 \rfloor + translation_{N,1}$$
      $$x_{2r} = x_2 - 1 - \lfloor N/2 \rfloor + translation_{N,2}$$
      $$x_{3r} = x_3 - 1 - \lfloor N/2 \rfloor + translation_{N,3}$$
    - Let $P = [x_{1r}, x_{2r}, x_{3r}]^T$.
8. **Inside Test**: For each face $f$ in `faces`:
    - Get the vertices of the face from `vertices_rot` [S1, unofficial].
    - Compute normal $n = (v_1 - v_2) \times (v_1 - v_3)$ using the first three vertices [S1, unofficial].
    - Compute $D = n \cdot v_1$ [S1, unofficial].
    - Check condition: $(-D) \cdot (n \cdot P - D) \ge 0$ [S1, unofficial].
    - If false for any face, set `voxel[x1,x2,x3] = 0` and break [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def rotation_matrix(axis, angle):
    """Rodrigues' rotation formula."""
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    c = np.cos(angle)
    s = np.sin(angle)
    t = 1 - c
    x, y, z = axis
    return np.array([
        [t*x*x + c,     t*x*y - s*z, t*x*z + s*y],
        [t*x*y + s*z,   t*y*y + c,   t*y*z - s*x],
        [t*x*z - s*y,   t*y*z + s*x, t*z*z + c    ]
    ])

def get_platonic_geometry(poly, radius):
    """Returns vertices (3xV) and faces (Fxk) for a given polyhedron scaled by radius."""
    if poly in ('tetra', 4):
        phi = -19.471220333 * np.pi / 180
        theta = 0.0
        vertices = np.zeros((3, 4))
        vertices[:, 0] = [0, 0, radius]
        for i in range(1, 4):
            theta += 2 * np.pi / 3
            vertices[:, i] = [radius * np.cos(theta) * np.cos(phi),
                              radius * np.sin(theta) * np.cos(phi),
                              radius * np.sin(phi)]
        faces = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 2, 3]], dtype=np.int64)
    elif poly in ('cubic', 6):
        r = radius / np.sqrt(3)
        verts = np.array([[-r, -r, -r], [r, -r, -r], [r, r, -r], [-r, r, -r],
                          [-r, -r, r], [r, -r, r], [r, r, r], [-r, r, r]])
        vertices = verts.T
        faces = np.array([[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4],
                          [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]], dtype=np.int64)
    elif poly in ('octa', 8):
        vertices = np.array([[0, 0, radius], [0, 0, -radius],
                             [radius, 0, 0], [-radius, 0, 0],
                             [0, radius, 0], [0, -radius, 0]]).T
        faces = np.array([[0, 2, 4], [0, 4, 3], [0, 3, 5], [0, 5, 2],
                          [1, 4, 2], [1, 3, 4], [1, 5, 3], [1, 2, 5]], dtype=np.int64)
    elif poly in ('icosa', 20):
        phi = 26.56505 * np.pi / 180
        theta = 0.0
        vertices = np.zeros((3, 12))
        vertices[:, 0] = [0, 0, radius]
        vertices[:, 11] = [0, 0, -radius]
        for i in range(1, 6):
            theta += 72 * np.pi / 180
            vertices[:, i] = [radius * np.cos(theta) * np.cos(phi),
                              radius * np.sin(theta) * np.cos(phi),
                              radius * np.sin(phi)]
        theta = 36 * np.pi / 180
        for i in range(6, 11):
            theta += 72 * np.pi / 180
            vertices[:, i] = [radius * np.cos(theta) * np.cos(-phi),
                              radius * np.sin(theta) * np.cos(-phi),
                              radius * np.sin(-phi)]
        faces = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5], [0, 5, 1],
                          [11, 6, 7], [11, 7, 8], [11, 8, 9], [11, 9, 10], [11, 10, 6],
                          [1, 2, 6], [2, 3, 7], [3, 4, 8], [4, 5, 9], [5, 1, 10],
                          [6, 7, 2], [7, 8, 3], [8, 9, 4], [9, 10, 5], [10, 6, 1]], dtype=np.int64)
    elif poly in ('dodeca', 12):
        # Source provides vertex generation via golden ratio and face indices, omitted for brevity [S1, unofficial]
        raise NotImplementedError("Dodecahedron geometry generation omitted per source constraints.")
    return vertices, faces

def platonic_voxelization(poly, voxel, radius, translation, axis, angle):
    N = voxel.shape[0]
    assert voxel.shape == (N, N, N), "Voxel array must be cubic"
    assert 0.0 <= radius <= 1.0, "Radius must be in [0, 1]"
    assert np.all((-0.5 <= translation) & (translation <= 0.5)), "Translation must be in [-0.5, 0.5]^3"

    rmtx = np.eye(3)
    for idx in range(len(angle)):
        rmtx = rmtx @ rotation_matrix(axis[idx, :], angle[idx])

    radius_N = radius * N
    translation_N = translation * N

    vertices, faces = get_platonic_geometry(poly, radius_N)
    vertices_rot = rmtx @ vertices

    voxel[:] = 1.0
    _zero = 0.0

    for x3 in range(1, N + 1):
        x3r = x3 - 1 - N // 2 + translation_N[2]
        for x2 in range(1, N + 1):
            x2r = x2 - 1 - N // 2 + translation_N[1]
            for x1 in range(1, N + 1):
                x1r = x1 - 1 - N // 2 + translation_N[0]
                P = np.array([x1r, x2r, x3r])
                for f in range(faces.shape[1]):
                    face_verts = vertices_rot[:, faces[:, f]]
                    v1, v2, v3 = face_verts[:, 0], face_verts[:, 1], face_verts[:, 2]
                    n = np.cross(v1 - v2, v1 - v3)
                    D = np.dot(n, v1)
                    if (-D) * (np.dot(n, P) - D) < 0:
                        voxel[x1-1, x2-1, x3-1] = _zero
                        break
    return voxel
```

## Subtopics

### Analytic Ellipsoid Voxelization
A CPU-side algorithm to generate a 3D volume array representing an ellipsoid by iterating over all voxels and checking if they lie inside the ellipsoid equation [S2, unofficial]. It allocates a volume array of size `x*y*z` bytes initialized to 0, then loops over z, y, and x indices to calculate a linear offset [S2, unofficial]. Normalized coordinates `fi`, `fj`, `fk` in $[0,1]$ are computed by dividing the loop indices by the respective dimensions `m_x`, `m_y`, `m_z` [S2, unofficial].

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] subinbg/PlatonicSolid.jl, https://github.com/subinbg/PlatonicSolid.jl, fetched 2026-10-27 (unofficial)
[S2] jacobstern/volume-viz, https://github.com/jacobstern/volume-viz, fetched 2026-10-27 (unofficial)

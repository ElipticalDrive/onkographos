# Mesh Transformation
## Overview
Applies a 4x4 transformation matrix to mesh vertices and normals to update geometry in place or return a new list of transformed meshes [S1, S2, unofficial]. It differs from generic matrix multiplication by explicitly handling position vectors (w=1) versus normal vectors (w=0) and managing bounding volume invalidation [G].
## How it works
**Inputs:**
- `mesh`: A mesh object containing arrays `vertices` (size $N \times 3$), `normals` (size $N \times 3$, optional), and `indices` (optional) [S1, unofficial].
- `xf`: A $4 \times 4$ transformation matrix [S1, unofficial].

**Outputs:**
- Modified `mesh` in place [S1, unofficial], or a list of new mesh objects [S2, unofficial].

**Data Structures:**
- `vertices`: Array of 3D vectors.
- `normals`: Array of 3D vectors.
- `xf`: $4 \times 4$ matrix.

**Steps:**
1. **Transform Vertices:** Iterate over all vertices $i$ from $0$ to $N-1$ [S1, unofficial]. Treat the vertex $v_i$ as a homogeneous position vector $(x, y, z, 1)$ [G]. Compute the new position:
   $$ v'_i = xf \cdot \begin{bmatrix} v_i.x \\ v_i.y \\ v_i.z \\ 1 \end{bmatrix} $$
   Update `mesh->vertices[i]` with the resulting $(x, y, z)$ components [S1, unofficial].

2. **Transform Normals (if present):**
   a. Compute the normal transformation matrix $nxf$ using `norm_xf(xf)` [S1, unofficial].
   b. Iterate over all normals $i$ from $0$ to $N-1$ [S1, unofficial]. Treat the normal $n_i$ as a homogeneous vector $(x, y, z, 0)$ [G]. Compute:
      $$ n'_i = nxf \cdot \begin{bmatrix} n_i.x \\ n_i.y \\ n_i.z \\ 0 \end{bmatrix} $$
   c. Renormalize the result:
      $$ n'_i = \frac{n'_i}{\|n'_i\|} $$
   d. Update `mesh->normals[i]` [S1, unofficial].

3. **Update Bounding Volumes:** If the mesh maintains valid bounding boxes or spheres, invalidate and recompute them [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def apply_xform(mesh, xf):
    # Step 1: Transform vertices
    for i in range(len(mesh.vertices)):
        v = mesh.vertices[i]
        # Treat as homogeneous position (w=1) [G]
        new_v = xf @ [v.x, v.y, v.z, 1.0]
        mesh.vertices[i] = [new_v[0], new_v[1], new_v[2]]

    # Step 2: Transform normals if present
    if mesh.normals is not None:
        # Compute normal transformation matrix (inverse-transpose of upper-left 3x3) [G]
        upper3x3 = [[xf[0][0], xf[0][1], xf[0][2]],
                    [xf[1][0], xf[1][1], xf[1][2]],
                    [xf[2][0], xf[2][1], xf[2][2]]]
        nxf = inverse_3x3(upper3x3)
        nxf = transpose_3x3(nxf)
        for i in range(len(mesh.normals)):
            n = mesh.normals[i]
            new_n = nxf @ [n.x, n.y, n.z]
            mesh.normals[i] = normalize_3d(new_n)

    # Step 3: Invalidate bounding volumes [S1, unofficial]
    mesh.bounding_box_valid = False
    mesh.bounding_sphere_valid = False
    # Recompute bounding volumes if required by the pipeline [G]

def inverse_3x3(M):
    # Standard 3x3 matrix inverse [G]
    inv_det = 1.0 / (M[0][0]*(M[1][1]*M[2][2]-M[1][2]*M[2][1]) -
                     M[0][1]*(M[1][0]*M[2][2]-M[1][2]*M[2][0]) +
                     M[0][2]*(M[1][0]*M[2][1]-M[1][1]*M[2][0]))
    return [[(M[1][1]*M[2][2]-M[1][2]*M[2][1])*inv_det, (M[0][2]*M[2][1]-M[0][1]*M[2][2])*inv_det, (M[0][1]*M[1][2]-M[0][2]*M[1][1])*inv_det],
            [(M[1][2]*M[2][0]-M[1][0]*M[2][2])*inv_det, (M[0][0]*M[2][2]-M[0][2]*M[2][0])*inv_det, (M[0][2]*M[1][0]-M[0][0]*M[1][2])*inv_det],
            [(M[1][0]*M[2][1]-M[1][1]*M[2][0])*inv_det, (M[0][1]*M[2][0]-M[0][0]*M[2][1])*inv_det, (M[0][0]*M[1][1]-M[0][1]*M[1][0])*inv_det]]

def transpose_3x3(M):
    return [[M[0][0], M[1][0], M[2][0]], [M[0][1], M[1][1], M[2][1]], [M[0][2], M[1][2], M[2][2]]]

def normalize_3d(v):
    length = (v[0]**2 + v[1]**2 + v[2]**2)**0.5
    if length == 0: return [0, 0, 0] # Guard against degenerate normals [G]
    return [v[0]/length, v[1]/length, v[2]/length]
```

**Parameters:**
- `xf`: $4 \times 4$ transformation matrix [S1, unofficial].

**Edge Cases:**
- **Normals:** If the transformation includes non-uniform scaling, the inverse-transpose is required to preserve orthogonality with the surface [G]. If $xf$ is a pure rotation/translation, the upper-left $3 \times 3$ is orthogonal, and its inverse is its transpose [G].
- **Degenerate Normals:** If a normal becomes zero-length during transformation (e.g., due to singular matrices), normalization fails. Guard against division by zero [G].
- **Bounding Volumes:** Failing to invalidate bounding volumes leads to incorrect culling in ray marching [G].

## Subtopics

### [Mesh Transformation for Printable Volume](6858-mesh-transformation-for-printable-volume.md)
Computes a 4x4 transformation matrix to scale, rotate, and translate a mesh so it fits within a specified printable volume, typically aligning the largest dimension with the z-axis. It differs from generic mesh transformations by incorporating volume constraints and automatic axis alignment. Choose it when preparing geometry for additive manufacturing within constrained build volumes.

### NIfTI S-Form Coordinate Transformation
Applies the NIfTI S-form transformation matrix to mesh vertices and triangle indices to convert voxel indices to world coordinates [S3, unofficial]. It differs by using specific row vectors from the NIfTI header rather than a generic 4x4 matrix [S3, unofficial]. Choose it when converting medical imaging voxel data to world-space meshes [S3, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources. [G]
- **Memory Complexity:** Not given in the sources. [G]
- **Measured Performance:** Not given in the sources. [G]
- **Scaling:** Not given in the sources. [G]
- **Strengths:** Not given in the sources. [G]
- **Limitations:** Not given in the sources. [G]
- **When to use:** When moving static or rigid body meshes from local to world space [S2, unofficial].
- **When not to use:** Not given in the sources. [G]

## Background
Used in robotics for visualizing robot links in world space [S2, unofficial] and in medical imaging for converting voxel-based meshes to world coordinates [S3, unofficial].

## Sources
[S1] prateekchandan/Advanced-CG-High-Resolution-Sparse-Voxel-DAGs, https://github.com/prateekchandan/Advanced-CG-High-Resolution-Sparse-Voxel-DAGs, fetched 2026-10-26 (unofficial)
[S2] GitHub - UM-ARM-Lab/pytorch_volumetric: Volumetric structures such as ..., https://github.com/UM-ARM-Lab/pytorch_volumetric, fetched 2026-10-30 (unofficial)
[S3] neurolabusc/nii2mesh, https://github.com/neurolabusc/nii2mesh, fetched 2026-10-26 (unofficial)

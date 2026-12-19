# Marching Cubes Iso-surface Extraction

Also called: Image Marching Cubes, MC Isosurface, Marching Cubes Isocontouring, Marching Cubes Isosurface Generation, Marching Cubes Surface Extraction

## Overview
Marching Cubes extracts a polygonal mesh (triangle surface) from a 3D scalar field (voxel grid) at a specified isovalue threshold [S3, S5, S7, S12, S13, S16, unofficial]. It builds on [Lookup Table and Ambiguity Handling](10327-lookup-table-and-ambiguity-handling.md) by applying the precomputed lookup tables to every voxel in the volume to determine intersection points and connectivity [G]. Unlike direct volume rendering which projects opacity, this method produces an explicit geometric representation suitable for lighting, collision detection, or further mesh processing [S1, S8, unofficial].

## How it works

### Inputs and Outputs
**Inputs:**
*   **Scalar Field:** A 3D array of values $V$ with dimensions $D_x \times D_y \times D_z$ [S7, unofficial].
*   **Geometry:** Origin $(O_x, O_y, O_z)$ and spacing $(S_x, S_y, S_z)$ [S7, unofficial].
*   **Isovalue:** The scalar threshold $I$ at which to extract the surface [S7, unofficial].
*   **Lookup Tables:** `edgeTable` (256 entries, 12-bit masks) and `triangleTable` (256 entries, 16 integers each) as defined in [Lookup Table and Ambiguity Handling](10327-lookup-table-and-ambiguity-handling.md) [G].

**Outputs:**
*   **Points:** A list of 3D coordinates $(x, y, z)$ representing the vertices of the extracted mesh [S7, unofficial].
*   **Polys:** A `Uint32Array` storing triangle indices [S7, unofficial].
*   **Normals (Optional):** A list of 3D vectors for each vertex, computed via gradient interpolation [S7, unofficial].

### Data Structures

**Voxel Corner Indices:**
For a voxel at grid indices $(i, j, k)$, the 8 corner scalar values are accessed using a linear index into the flattened scalar array. The stride is $S = D_x \cdot D_y$. The indices are:
$$
\begin{aligned}
ids[0] &= k \cdot S + j \cdot D_x + i \\
ids[1] &= ids[0] + 1 \\
ids[2] &= ids[0] + D_x \\
ids[3] &= ids[2] + 1 \\
ids[4] &= ids[0] + S \\
ids[5] &= ids[4] + 1 \\
ids[6] &= ids[4] + D_x \\
ids[7] &= ids[6] + 1
\end{aligned}
$$
Note: The specific bit mapping of these corners to the case index bits must match the convention used to generate the lookup tables [G]. A common mapping (used in VTK) is `VERT_MAP = [0, 1, 3, 2, 4, 5, 7, 6]` [S7, unofficial].

**Edge Intersections:**
For each of the 12 edges of the cube, if the corresponding bit in `edgeTable[case_index]` is set, the intersection point is calculated by linear interpolation between the two corner values $V_0, V_1$ and positions $P_0, P_1$:
$$ t = \frac{I - V_0}{V_1 - V_0} $$
$$ P_{intersect} = P_0 + t \cdot (P_1 - P_0) $$

**Gradient Calculation (for Normals):**
If normals are requested, gradients $\nabla V$ at each voxel corner are computed [S7, unofficial]. For interior points, central differences are used:
$$ \frac{\partial V}{\partial x} \approx \frac{V(i+1, j, k) - V(i-1, j, k)}{2 S_x} $$
For boundary points, forward or backward differences are used [S7, unofficial]:
*   If $i=0$: $\frac{V(i+1, j, k) - V(i, j, k)}{S_x}$
*   If $i=D_x-1$: $\frac{V(i, j, k) - V(i-1, j, k)}{S_x}$
The gradient vector $\mathbf{g}$ is interpolated along the edge similarly to the position:
$$ \mathbf{n}_{intersect} = \mathbf{n}_0 + t \cdot (\mathbf{n}_1 - \mathbf{n}_0) $$
The resulting normal is normalized [S7, unofficial].

### Algorithm Steps

1.  **Initialize Output Buffers:** Create empty lists/arrays for points, normals, and triangle indices. If `mergePoints` is true, initialize a hash map `edgeMap` to store unique edges and their assigned point IDs [S7, unofficial].
2.  **Iterate Voxels:** Loop through all voxels $(i, j, k)$ in the volume [S7, unofficial].
3.  **Compute Case Index:** Retrieve the 8 scalar values at the voxel corners. Compare each against the isovalue $I$. Construct the 8-bit case index $C$ based on the bit mapping convention [S7, unofficial].
4.  **Check Intersection:** Look up `edgeTable[C]`. If the result is 0, the isosurface does not intersect this voxel; continue to the next voxel [G].
5.  **Determine Triangles:** Look up `triangleTable[C]`. Read triplets of edge indices $(e_a, e_b, e_c)$ until a terminator value (e.g., -1) is encountered. Each triplet defines a triangle [G].
6.  **Resolve Vertices:** For each edge index in the triplet:
    *   Identify the two corner indices of that edge.
    *   Calculate the interpolation parameter $t$ and the intersection point $P$ (and normal $\mathbf{n}$ if enabled).
    *   **If `mergePoints` is true:** Create a unique key for the edge (e.g., sorted corner indices). Check `edgeMap`. If the key exists, reuse the stored point ID. If not, add the point to the output buffer, assign a new ID, store it in `edgeMap`, and add the corresponding normal if enabled [S7, unofficial].
    *   **If `mergePoints` is false:** Add the point to the output buffer and assign a new ID [G].
7.  **Record Triangle:** Add the three resolved point IDs to the triangle index buffer [S7, unofficial].
8.  **Post-Processing (Optional):**
    *   **Transform:** Apply spacing, rotation, and origin to convert indices to world coordinates [S3, unofficial].
    *   **Normals:** If not computed during extraction, compute vertex normals by averaging the normals of all adjacent triangles sharing that vertex [S15, unofficial].
    *   **Stripper:** Optimize the triangle list into triangle strips for rendering efficiency [S4, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# edgeTable and triangleTable are provided by the parent article [Lookup Table and Ambiguity Handling](10327-lookup-table-and-ambiguity-handling.md).

def marching_cubes_extract(scalars, dims, spacing, origin, isovalue, 
                           compute_normals=False, merge_points=True):
    """
    Extracts an isosurface from a 3D scalar field using the Marching Cubes algorithm.
    
    Args:
        scalars: 1D array of scalar values, length dims[0]*dims[1]*dims[2].
        dims: Tuple (Dx, Dy, Dz) of volume dimensions.
        spacing: Tuple (Sx, Sy, Sz) of voxel sizes.
        origin: Tuple (Ox, Oy, Oz) of the volume's world origin.
        isovalue: The threshold scalar value for extraction.
        compute_normals: Boolean to enable gradient-based normal calculation.
        merge_points: Boolean to merge coincident vertices across voxel boundaries.
        
    Returns:
        points: List of [x, y, z] coordinates.
        normals: List of [nx, ny, nz] coordinates (empty if compute_normals=False).
        triangles: List of [i, j, k] vertex indices.
    """
    Dx, Dy, Dz = dims
    Sx, Sy, Sz = spacing
    Ox, Oy, Oz = origin
    S = Dx * Dy  # Slice stride
    
    points = []
    normals = []
    triangles = []
    
    # Edge map for merging points: key=(sorted_corner_indices), value=point_index
    edge_map = {} if merge_points else None
    
    # Helper to get linear index of a voxel corner based on the standard bit-to-corner mapping
    def get_voxel_corner_idx(i, j, k, corner_bit):
        # Mapping consistent with the index formulas in the Data Structures section:
        # 0:(0,0,0), 1:(1,0,0), 2:(0,1,0), 3:(1,1,0)
        # 4:(0,0,1), 5:(1,0,1), 6:(0,1,1), 7:(1,1,1)
        if corner_bit == 0: return k * S + j * Dx + i
        if corner_bit == 1: return k * S + j * Dx + i + 1
        if corner_bit == 2: return k * S + (j + 1) * Dx + i
        if corner_bit == 3: return k * S + (j + 1) * Dx + i + 1
        if corner_bit == 4: return (k + 1) * S + j * Dx + i
        if corner_bit == 5: return (k + 1) * S + j * Dx + i + 1
        if corner_bit == 6: return (k + 1) * S + (j + 1) * Dx + i
        if corner_bit == 7: return (k + 1) * S + (j + 1) * Dx + i + 1

    # Helper to compute gradient at a corner
    def get_gradient(i, j, k):
        # x-direction
        if i == 0:
            gx = (scalars[get_voxel_corner_idx(i+1, j, k, 0)] - scalars[get_voxel_corner_idx(i, j, k, 0)]) / Sx
        elif i == Dx - 1:
            gx = (scalars[get_voxel_corner_idx(i, j, k, 0)] - scalars[get_voxel_corner_idx(i-1, j, k, 0)]) / Sx
        else:
            gx = 0.5 * (scalars[get_voxel_corner_idx(i+1, j, k, 0)] - scalars[get_voxel_corner_idx(i-1, j, k, 0)]) / Sx
            
        # y-direction
        if j == 0:
            gy = (scalars[get_voxel_corner_idx(i, j+1, k, 0)] - scalars[get_voxel_corner_idx(i, j, k, 0)]) / Sy
        elif j == Dy - 1:
            gy = (scalars[get_voxel_corner_idx(i, j, k, 0)] - scalars[get_voxel_corner_idx(i, j-1, k, 0)]) / Sy
        else:
            gy = 0.5 * (scalars[get_voxel_corner_idx(i, j+1, k, 0)] - scalars[get_voxel_corner_idx(i, j-1, k, 0)]) / Sy
            
        # z-direction
        if k == 0:
            gz = (scalars[get_voxel_corner_idx(i, j, k+1, 0)] - scalars[get_voxel_corner_idx(i, j, k, 0)]) / Sz
        elif k == Dz - 1:
            gz = (scalars[get_voxel_corner_idx(i, j, k, 0)] - scalars[get_voxel_corner_idx(i, j, k-1, 0)]) / Sz
        else:
            gz = 0.5 * (scalars[get_voxel_corner_idx(i, j, k+1, 0)] - scalars[get_voxel_corner_idx(i, j, k-1, 0)]) / Sz
            
        return [gx, gy, gz]

    # Iterate over all voxels
    for k in range(Dz):
        for j in range(Dy):
            for i in range(Dx):
                # 1. Compute Case Index
                case_index = 0
                for bit in range(8):
                    idx = get_voxel_corner_idx(i, j, k, bit)
                    if scalars[idx] >= isovalue:
                        case_index |= (1 << bit)
                
                # 2. Check if intersection exists
                if edgeTable[case_index] == 0:
                    continue
                
                # 3. Get Triangle Definitions
                tri_defs = triangleTable[case_index]
                
                # 4. Process each triangle
                for t in range(0, 16, 3):
                    e1 = tri_defs[t]
                    if e1 == -1:
                        break
                    e2 = tri_defs[t+1]
                    e3 = tri_defs[t+2]
                    
                    # Helper to get point ID for an edge
                    def get_edge_point_id(edge_idx, corner0_bit, corner1_bit):
                        c0_idx = get_voxel_corner_idx(i, j, k, corner0_bit)
                        c1_idx = get_voxel_corner_idx(i, j, k, corner1_bit)
                        
                        v0 = scalars[c0_idx]
                        v1 = scalars[c1_idx]
                        
                        # Map bits to (di, dj, dk) offsets for world coordinates
                        def bit_to_offset(bit):
                            return (bit & 1, (bit >> 1) & 1, (bit >> 2) & 1)
                        
                        o0 = bit_to_offset(corner0_bit)
                        o1 = bit_to_offset(corner1_bit)
                        
                        p0 = [Ox + (i+o0[0])*Sx, Oy + (j+o0[1])*Sy, Oz + (k+o0[2])*Sz]
                        p1 = [Ox + (i+o1[0])*Sx, Oy + (j+o1[1])*Sy, Oz + (k+o1[2])*Sz]
                        
                        denom = v1 - v0
                        t_param = 0.5 if denom == 0 else (isovalue - v0) / denom
                        
                        px = p0[0] + t_param * (p1[0] - p0[0])
                        py = p0[1] + t_param * (p1[1] - p0[1])
                        pz = p0[2] + t_param * (p1[2] - p0[2])
                        
                        if compute_normals:
                            g0 = get_gradient(i + o0[0], j + o0[1], k + o0[2])
                            g1 = get_gradient(i + o1[0], j + o1[1], k + o1[2])
                            nx = g0[0] + t_param * (g1[0] - g0[0])
                            ny = g0[1] + t_param * (g1[1] - g0[1])
                            nz = g0[2] + t_param * (g1[2] - g0[2])
                            len_sq = nx*nx + ny*ny + nz*nz
                            if len_sq > 0:
                                inv_len = 1.0 / (len_sq ** 0.5)
                                nx, ny, nz = nx*inv_len, ny*inv_len, nz*inv_len
                            else:
                                nx, ny, nz = 0.0, 0.0, 1.0
                        else:
                            nx, ny, nz = 0.0, 0.0, 0.0

                        if merge_points:
                            edge_key = tuple(sorted([c0_idx, c1_idx]))
                            if edge_key in edge_map:
                                p_id = edge_map[edge_key]
                                return p_id, (nx, ny, nz)
                            else:
                                p_id = len(points)
                                points.append([px, py, pz])
                                if compute_normals:
                                    normals.append([nx, ny, nz])
                                edge_map[edge_key] = p_id
                                return p_id, (nx, ny, nz)
                        else:
                            p_id = len(points)
                            points.append([px, py, pz])
                            if compute_normals:
                                normals.append([nx, ny, nz])
                            return p_id, (nx, ny, nz)

                    # Edge to corner bit mapping from parent article
                    edge_corners = {
                        0: (0, 1), 1: (1, 2), 2: (2, 3), 3: (3, 0),
                        4: (4, 5), 5: (5, 6), 6: (6, 7), 7: (7, 4),
                        8: (0, 4), 9: (1, 5), 10: (2, 6), 11: (3, 7)
                    }
                    
                    c0_1, c1_1 = edge_corners[e1]
                    c0_2, c1_2 = edge_corners[e2]
                    c0_3, c1_3 = edge_corners[e3]
                    
                    id1, _ = get_edge_point_id(e1, c0_1, c1_1)
                    id2, _ = get_edge_point_id(e2, c0_2, c1_2)
                    id3, _ = get_edge_point_id(e3, c0_3, c1_3)
                    
                    triangles.append([id1, id2, id3])

    return points, normals, triangles
```

### Parameters
*   **Isovalue ($I$):** The scalar threshold. Typical values depend on the data range. For CT data, bone is typically ~1150–1250, skin ~760, and soft tissue ~500 [S4, S8, S16, unofficial]. A common default initialization is one-third of the data range: $(min + max) / 3$ [S6, S11, unofficial].
*   **Compute Normals:** Boolean. If true, gradients are computed at voxel corners and interpolated [S7, unofficial].
*   **Merge Points:** Boolean. If true, vertices shared by adjacent voxels are merged to reduce polygon count [S7, unofficial].

### Edge Cases and Pitfalls
*   **Ambiguity:** Cases 46, 47, 98, 99, 210, 213, 214, 215 contain saddle points where the topology is ambiguous. The standard LUT uses a fixed triangulation, which can cause cracks or holes if adjacent voxels resolve the ambiguity differently [G].
*   **Boundary Gradients:** Gradient calculation at volume boundaries must use forward or backward differences to avoid accessing out-of-bounds memory [S7, unofficial].
*   **Vertex Count Limit:** The total vertex count must not exceed the maximum indexable value (e.g., $2^{31}-1$ for signed 32-bit integers). If exceeded, the Y-dimension may need clamping or the mesh split [S12, unofficial].
*   **Precision:** Linear interpolation assumes the field is linear within the voxel. For highly non-linear fields, this may introduce artifacts [G].

## Operating characteristics

*   **Time Complexity:** $O(N)$, where $N$ is the number of voxels. Each voxel is processed in constant time (lookup table access and interpolation) [S12, unofficial].
*   **Memory Complexity:** $O(M)$, where $M$ is the number of triangles in the output mesh. The output buffers scale linearly with the surface area extracted [S12, unofficial].
*   **Performance:** On low-performance OpenGL cards, models with ~15,000 triangular facets can be rotated interactively at ~20 FPS [S15, unofficial]. Performance scales with the complexity of the isosurface (number of intersected voxels).
*   **Strengths:** Produces a clean, manifold triangle mesh suitable for rendering, physics, and analysis. Fast and simple to implement.
*   **Limitations:** Sensitive to the isovalue choice. Prone to topological errors (holes, cracks) in ambiguous cases without additional handling (e.g., [Marching Cubes 3](1394-marching-cubes-3.md) or [Topology and Ambiguity Handling](6547-topology-and-ambiguity-handling.md)). Resolution is limited by voxel size.

## Background

*   **Origin:** The algorithm was introduced by William E. Lorensen and Harvey E. Cline in 1987 [G].
*   **Development:** It became a standard technique in medical imaging and scientific visualization. It is widely implemented in libraries such as VTK (`vtkMarchingCubes`, `vtkContourFilter`) [S1, S5, S7, S8, unofficial] and ITK.
*   **Usage:** Commonly used for extracting surfaces from CT and MRI scans (e.g., bone, skin, organs) [S4, S8, S16, unofficial].

## Sources

[S1] gauravichavan89/Volume_Rendering_Interaction_and_Histogram_Computation, https://github.com/gauravichavan89/Volume_Rendering_Interaction_and_Histogram_Computation, fetched 2026-10-26 (unofficial)
[S3] yuyouxixi/x2-gaussian, https://github.com/yuyouxixi/x2-gaussian, fetched 2026-10-26 (unofficial)
[S4] researchxr/3DMR, https://github.com/researchxr/3DMR, fetched 2026-10-27 (unofficial)
[S5] MarwaAbdelAal/Medical-Visualization, https://github.com/MarwaAbdelAal/Medical-Visualization, fetched 2026-10-27 (unofficial)
[S6] saied-salem/3d-Medical_volume_rendering-, https://github.com/saied-salem/3d-Medical_volume_rendering-, fetched 2026-10-27 (unofficial)
[S7] tarksalah1/Medical-Visualization-Using-VTK, https://github.com/tarksalah1/Medical-Visualization-Using-VTK, fetched 2026-10-27 (unofficial)
[S8] mariamashraf731/DICOM-Volume-Renderer-VTK, https://github.com/mariamashraf731/DICOM-Volume-Renderer-VTK, fetched 2026-10-27 (unofficial)
[S12] sachPico/lineBasedCave_Simplex, https://github.com/sachPico/lineBasedCave_Simplex, fetched 2026-10-27 (unofficial)
[S13] abbas695/DICOM-image-viewer, https://github.com/abbas695/DICOM-image-viewer, fetched 2026-10-27 (unofficial)
[S15] Hardware accelerated volume rendering, https://paulbourke.net/miscellaneous/glvol/index.html, fetched 2026-10-30 (unofficial)
[S16] Isosurface Generation using VTK: Trying Different Volumes of Interest, https://www.evl.uic.edu/aspale/cs526/final/3-5-4-0.htm, fetched 2026-10-30 (unofficial)

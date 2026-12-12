# Marching Lines

Also called: Crest Curve Extraction, Crest Lines, variant of Marching Cubes

## Overview
Marching Lines extracts the 1D intersection curves formed by two implicit scalar fields within a 3D volume, generalizing the Marching Cubes algorithm from surface extraction to curve extraction [S2]. It identifies feature curves, such as crest lines (curves of extremum curvature on an isosurface) or view-dependent silhouettes, by locating zero-crossings of both fields and connecting intersection points on voxel faces [S1, unofficial][S2]. Unlike surface tessellation methods that produce 2D meshes, this method produces sparse 1D loops, making it output-sensitive and efficient for sparse features [S2].

## How it works
**Inputs and Outputs**
- **Input**: A 3D scalar field $\phi(\mathbf{x})$ defined on a regular grid, an isosurface threshold $\tau$, and a second implicit function $c(\mathbf{x})$ defining the target feature [S2].
- **Output**: A set of 1D closed loops (sequences of connected line segments) representing the intersection curve $f(\mathbf{x}) = 0 \land c(\mathbf{x}) = 0$, where $f(\mathbf{x}) = \phi(\mathbf{x}) - \tau$ [S2].

**Data Structures**
- **Grid**: A 3D array of scalar values $\phi_{ijk}$ at voxel corners.
- **Implicit Fields**: $f(\mathbf{x}) = \phi(\mathbf{x}) - \tau$ and $c(\mathbf{x})$ [S2]. For silhouettes, $c(\mathbf{x}) = -\nabla\phi(\mathbf{x}) \cdot \mathbf{v}$, where $\mathbf{v}$ is the view vector [S2]. For crest lines, $c(\mathbf{x})$ satisfies $\nabla k_i \cdot \mathbf{t}_i = 0$ [S1, unofficial].
- **Voxel State**: Each voxel is classified by the signs of $f$ and $c$ at its 8 corners to determine if it contains an intersection segment [G].

**Algorithm Steps**
1. **Voxel Traversal**: Iterate through all voxels to locate cubes containing zeros of both $f$ and $c$ [S2].
2. **Face Intersection Calculation**: For each relevant voxel, compute the intersection points of the zero-contours of $f$ and $c$ on the 12 faces using linear interpolation based on the eight corner values [S2].
3. **Segment Extraction**: On each face, find the intersection between the $f=0$ line and the $c=0$ line [S2]. The resulting point on the face is connected to adjacent face points to yield contour segments [S2].
4. **Loop Traversal**: Start at a seed voxel and one of its extracted segments [S2]. Move to the adjacent voxel sharing the face containing the segment's endpoint [S2]. In the new voxel, identify the corresponding segment that connects to the previous endpoint [S2]. Repeat until the path returns to the seed cell, forming a closed loop [S2]. Voxels containing multiple segments are traversed in an arbitrary but consistent manner to ensure complete loops are formed [S2].
5. **Seed Discovery**: To locate valid seed cells, use a walking strategy that alternates gradients [S2]. From a point $\mathbf{p}$, compute $\mathbf{g} = \nabla\phi(\mathbf{p})$ and walk $\mathbf{v}_{\text{walk}} = \frac{\tau - \phi(\mathbf{p})}{|\mathbf{g}|^2} \mathbf{g}$ to $\mathbf{q} = \mathbf{p} + \mathbf{v}_{\text{walk}}$ [S2]. Repeat alternating between $f$ and $c$ gradients until a valid seed cell is found [S2].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def marching_lines(volume, threshold, compute_c_field, view_vector=None):
    loops = []
    visited_voxels = set()
    dims = volume.shape

    def has_zero_crossings(vals):
        return any(v > 0 for v in vals) and any(v < 0 for v in vals)

    def zero_crossing_points(vals):
        # vals: 4 floats at face corners (0,1,2,3)
        # Corners on unit square: 0:(0,0), 1:(1,0), 2:(1,1), 3:(0,1)
        corners = [(0,0), (1,0), (1,1), (0,1)]
        pts = []
        edges = [(0,1), (1,2), (2,3), (3,0)]
        for a, b in edges:
            va, vb = vals[a], vals[b]
            denom = vb - va
            if abs(denom) < 1e-9: continue
            t = -va / denom
            if 0.0 <= t <= 1.0:
                pts.append(((1-t)*corners[a][0] + t*corners[b][0],
                            (1-t)*corners[a][1] + t*corners[b][1]))
        return pts

    def intersect_face_contours(f_vals, c_vals):
        pf_pts = zero_crossing_points(f_vals)
        pc_pts = zero_crossing_points(c_vals)
        if len(pf_pts) == 2 and len(pc_pts) == 2:
            x1, y1 = pf_pts[0]; x2, y2 = pf_pts[1]
            x3, y3 = pc_pts[0]; x4, y4 = pc_pts[1]
            denom = (x1-x2)*(y3-y4) - (y1-y2)*(x3-x4)
            if abs(denom) < 1e-9: return None
            t = ((x1-x3)*(y3-y4) - (y1-y3)*(x3-x4)) / denom
            return (x1 + t*(x2-x1), y1 + t*(y2-y1))
        return None

    voxel_segments = {}
    # Map local corner coordinates (dx,dy,dz) to flat index 0..7
    def corner_idx(dx, dy, dz):
        return dx * 4 + dy * 2 + dz

    # Step 1 & 2: Locate seed voxels and compute face intersections
    for i in range(dims[0]-1):
        for j in range(dims[1]-1):
            for k in range(dims[2]-1):
                voxel = (i, j, k)
                if voxel in visited_voxels: continue

                # Gather corner values
                f_vals = [volume[i+dx, j+dy, k+dz] - threshold for dx in (0,1) for dy in (0,1) for dz in (0,1)]
                c_vals = [compute_c_field(volume, i+dx, j+dy, k+dz, view_vector) for dx in (0,1) for dy in (0,1) for dz in (0,1)]

                if not (has_zero_crossings(f_vals) and has_zero_crossings(c_vals)):
                    continue

                segments = []
                # 6 faces: 0=bottom(k), 1=top(k+1), 2=front(j), 3=back(j+1), 4=left(i), 5=right(i+1)
                face_corners = [
                    [(i,j,k), (i+1,j,k), (i+1,j+1,k), (i,j+1,k)],
                    [(i,j,k+1), (i+1,j,k+1), (i+1,j+1,k+1), (i,j+1,k+1)],
                    [(i,j,k), (i+1,j,k), (i+1,j,k+1), (i,j,k+1)],
                    [(i,j+1,k), (i+1,j+1,k), (i+1,j+1,k+1), (i,j+1,k+1)],
                    [(i,j,k), (i,j+1,k), (i,j+1,k+1), (i,j,k+1)],
                    [(i+1,j,k), (i+1,j+1,k), (i+1,j+1,k+1), (i+1,j,k+1)]
                ]
                for face_idx, face_c in enumerate(face_corners):
                    f_face = [f_vals[corner_idx(cx[0]-i, cx[1]-j, cx[2]-k)] for cx in face_c]
                    c_face = [c_vals[corner_idx(cx[0]-i, cx[1]-j, cx[2]-k)] for cx in face_c]
                    pt = intersect_face_contours(f_face, c_face)
                    if pt is not None:
                        segments.append((pt, face_idx))

                if segments:
                    voxel_segments[voxel] = segments

    # Step 4: Traverse loops
    for voxel, segments in voxel_segments.items():
        if voxel in visited_voxels: continue
        loop = []
        current_voxel = voxel
        current_seg = segments[0]

        while True:
            loop.append(current_voxel)
            visited_voxels.add(current_voxel)

            i, j, k = current_voxel
            face = current_seg[1]
            # Determine adjacent voxel
            if face == 0: next_v = (i, j, k-1)
            elif face == 1: next_v = (i, j, k+1)
            elif face == 2: next_v = (i, j-1, k)
            elif face == 3: next_v = (i, j+1, k)
            elif face == 4: next_v = (i-1, j, k)
            else: next_v = (i+1, j, k)

            if next_v not in voxel_segments: break
            next_segs = voxel_segments[next_v]

            # Find connecting segment in next voxel
            next_seg = None
            for seg in next_segs:
                if abs(seg[0][0] - current_seg[0][0]) < 1e-6 and abs(seg[0][1] - current_seg[0][1]) < 1e-6:
                    next_seg = seg
                    break

            if next_v == voxel and next_seg == segments[0]:
                break
            current_voxel = next_v
            current_seg = next_seg

        loops.append(loop)

    return loops
```

**Parameters**
- $\tau$: Isosurface threshold. Typical values depend on the data range (e.g., mean $\pm$ 2$\sigma$) [S2].
- $\mathbf{v}$: View vector for silhouette extraction. Must be normalized [S2].
- Grid Resolution: $N^3$. Higher resolution yields smoother curves but increases memory [S2].

**Edge Cases and Pitfalls**
- **Degenerate Intersections**: If $f$ or $c$ is tangent to a face, linear interpolation may fail or produce ambiguous results. A small epsilon guard is required during interpolation [G].
- **Precision**: Floating-point errors can prevent loops from closing. Use a tolerance when checking for loop closure [G].
- **Seed Discovery**: The walking strategy is the primary mechanism for locating seed cells rather than a fallback for sparse initial traversal [S2].

## Subtopics

### Cutting Plane Intersection
A variant that renders lines for the intersection of the isosurface with six axis-aligned cutting planes (two per axis representing positive and negative bounds) [S2]. It uses the same Marching Lines method for finding loops at the intersection of two surfaces [S2].

## Operating characteristics
- **Time Complexity**: Output-sensitive $O(m)$, where $m$ is the total length of all extracted loops. In typical non-pathological cases, $m$ is $O(n)$ for an $n^3$ volume, making it significantly faster than full surface extraction [S2].
- **Memory Complexity**: $O(n^3)$ to store the input volume [G]. The output size is proportional to $m$.
- **Strengths**: Efficient for sparse features; generalizable to any two implicit functions; output-sensitive performance [S2].
- **Limitations**: Requires accurate gradient computation for $c(\mathbf{x})$ (e.g., for silhouettes); sensitive to noise in the scalar field; may produce fragmented loops if the grid resolution is too low relative to feature curvature [S1, unofficial][S2][G].
- **When to Use**: Extracting feature curves (ridges, valleys, silhouettes) from volumetric data where the feature is sparse [S2].
- **When Not to Use**: When a dense surface mesh is required; when the scalar field is too noisy for reliable gradient estimation [G].

## Background
Marching Lines was introduced as an adaptation of the Marching Cubes algorithm by Lorensen and Cline (1987) to extract crest lines on surfaces [S2]. It was originally presented by Thirion and Gourdon (1996) for extracting curves of extremum curvature [S1, unofficial][S2]. The method generalizes to the intersection of any two implicit functions, enabling applications in view-dependent line drawings and volumetric contour extraction [S2]. Crest curves themselves have been used in image matching and segmentation, particularly when iso-value selection is reliable [S1, unofficial].

## Sources
[S1] Iso-surface Extraction in n-D applied to Tracking Feature Curves across Scale, https://inria.hal.science/inria-00615083v1, fetched 2026-10-27 (unofficial)
[S2] Line drawings from volume data, https://doi.org/10.1145/1073204.1073222, fetched 2026-10-28
